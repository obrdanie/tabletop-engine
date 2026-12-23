//! [`GameSession`]: one game in progress, with a [`PlayerController`] per seat.
//!
//! The session owns the [`GameRecord`], the current state and the seats. It knows nothing of
//! any UI, so it runs the same way in a window, headless and in tests.
//!
//! - Every move, whoever makes it, goes through [`GameRecord::push`], which validates it with
//!   [`Game::try_apply`]. An illegal move is rejected and logged; the state is untouched.
//! - [`GameSession::update`] polls the seat to move once and never blocks. Call it every
//!   frame (or in a loop, headless).
//! - What happened is reported as [`SessionEvent`]s, collected with
//!   [`GameSession::take_events`].
//!
//! A local human is just another controller: the UI hands the human's move to the seat's
//! [`HumanController`] and the session collects it with the same `poll` as every other seat.

use std::sync::Arc;

use crate::{
    ControllerError, ControllerPoll, DrawReason, Game, GameRecord, Outcome, PlayerController,
    PlayerId, RecordError,
};

/// How many messages the session log keeps.
const LOG_LIMIT: usize = 100;

/// A seat driven by a person at this computer. The UI submits moves; the session polls them.
#[derive(Clone, Debug)]
pub struct HumanController<M> {
    pending: Option<M>,
}

impl<M> Default for HumanController<M> {
    fn default() -> Self {
        HumanController { pending: None }
    }
}

impl<M> HumanController<M> {
    /// Queues the move the person chose; the next poll returns it.
    pub fn submit(&mut self, mv: M) {
        self.pending = Some(mv);
    }
}

impl<G: Game> PlayerController<G> for HumanController<G::Move> {
    fn poll(&mut self, _game: &G, _state: &G::State) -> ControllerPoll<G::Move> {
        self.pending
            .take()
            .map_or(ControllerPoll::Pending, ControllerPoll::Ready)
    }

    fn cancel(&mut self) {
        self.pending = None;
    }
}

/// A computer seat: a [`PlayerController`] that can also say whether it is thinking and
/// answer draw offers. Both answers are non-blocking, like `poll`.
pub trait AiSeat<G: Game>: PlayerController<G> {
    /// Whether a search (for a move or for a draw decision) is running.
    fn is_thinking(&self) -> bool;

    /// Starts deciding whether `me` accepts a draw in `state`. The answer is collected with
    /// [`draw_decision`](AiSeat::draw_decision).
    fn consider_draw(&mut self, game: &G, state: &G::State, me: PlayerId);

    /// The answer to the last [`consider_draw`](AiSeat::consider_draw): `Some(true)` to
    /// accept, `Some(false)` to decline, `None` while still deciding. Never blocks.
    fn draw_decision(&mut self) -> Option<bool>;
}

/// Who sits in a seat.
pub enum Seat<G: Game> {
    /// A person using this computer's mouse and keyboard.
    Human(HumanController<G::Move>),
    /// The computer.
    Ai(Box<dyn AiSeat<G>>),
    /// Anything else, such as a remote peer. Local undo and redo are disabled while a remote
    /// seat plays; online undo goes through [`GameSession::undo_for`] after both agree.
    Remote(Box<dyn PlayerController<G>>),
}

impl<G: Game> Seat<G> {
    /// A local human seat.
    #[must_use]
    pub fn human() -> Self {
        Seat::Human(HumanController::default())
    }

    /// Whether a local human plays this seat.
    #[must_use]
    pub fn is_local_human(&self) -> bool {
        matches!(self, Seat::Human(_))
    }

    /// Whether the computer plays this seat.
    #[must_use]
    pub fn is_ai(&self) -> bool {
        matches!(self, Seat::Ai(_))
    }

    /// Whether a remote peer plays this seat.
    #[must_use]
    pub fn is_remote(&self) -> bool {
        matches!(self, Seat::Remote(_))
    }

    fn controller(&mut self) -> &mut dyn PlayerController<G> {
        match self {
            Seat::Human(human) => human,
            Seat::Ai(ai) => ai.as_mut(),
            Seat::Remote(remote) => remote.as_mut(),
        }
    }
}

/// How a finished game ended, beyond the [`Outcome`] itself.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Ending {
    /// The rules ended the game.
    Rules,
    /// The given player resigned.
    Resigned(PlayerId),
    /// The players agreed to a draw.
    DrawAgreed,
    /// The given (remote) player left and did not come back; the other side claimed the win.
    Abandoned(PlayerId),
    /// The given player ran out of time on its turn (an online turn timer).
    TimedOut(PlayerId),
}

/// The result of a finished game.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GameResult {
    /// Who won, or why it was drawn.
    pub outcome: Outcome,
    /// How the game came to an end.
    pub ending: Ending,
}

/// A draw offer waiting for an answer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DrawOffer {
    /// The player who offered.
    pub by: PlayerId,
    /// The player who must answer.
    pub to: PlayerId,
}

/// Something that happened in the session, for the UI (or a headless driver) to react to.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum SessionEvent<M> {
    /// A validated move was played; it is move `index` (0-based) of the record.
    MoveApplied {
        /// Its index in the record.
        index: usize,
        /// Who played it.
        by: PlayerId,
        /// The move.
        mv: M,
    },
    /// A controller offered a move the rules reject. Nothing changed.
    MoveRejected {
        /// The seat that offered it.
        by: PlayerId,
        /// The rejected move.
        mv: M,
        /// Why it was rejected.
        error: RecordError,
    },
    /// A controller gave up. The session stops polling that seat until the position changes.
    ControllerFailed {
        /// The failing seat.
        by: PlayerId,
        /// What went wrong.
        error: ControllerError,
    },
    /// The position jumped without a move being played (undo, redo, restart).
    PositionReset,
    /// A draw was offered.
    DrawOffered(DrawOffer),
    /// A draw offer was declined by `by`.
    DrawDeclined {
        /// The player who declined.
        by: PlayerId,
    },
    /// The game ended.
    GameOver(GameResult),
}

/// One game in progress.
///
/// Call [`update`](GameSession::update) again and again, once per frame or in a loop, and react to
/// what [`take_events`](GameSession::take_events) returns.
///
/// # Example
///
/// `Nim` is the small game of the [front page](crate#example). Computer players for the seats are in
/// the `tabletop-ai` crate.
///
/// ```
/// # mod nim { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/doc/nim.rs")); }
/// # use nim::{Nim, NimRules};
/// use std::sync::Arc;
///
/// use tabletop_core::{Ending, Game, GameRecord, GameSession, PlayerId, Seat, SessionEvent};
///
/// let nim = Arc::new(Nim::new(NimRules { sticks: 9 })?);
/// let mut session = GameSession::new(Arc::clone(&nim), vec![Seat::human(), Seat::human()]);
///
/// session.submit_human_move(3);
/// session.update();
/// assert_eq!(
///     session.take_events(),
///     [SessionEvent::MoveApplied { index: 0, by: PlayerId::FIRST, mv: 3 }],
/// );
///
/// session.undo();
/// assert_eq!(session.state().sticks, 9);
///
/// // To go on with a saved game, start a new one and put the record in.
/// let mut saved = GameRecord::new(nim.as_ref());
/// saved.push(&nim, 2)?;
/// session.replace_record(saved)?;
/// assert_eq!(session.state().sticks, 7);
/// assert_eq!(session.to_move(), PlayerId::SECOND);
///
/// session.resign();
/// let result = session.result().expect("the game is over");
/// assert_eq!(result.ending, Ending::Resigned(PlayerId::SECOND));
/// assert!(result.outcome.is_winner(PlayerId::FIRST));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct GameSession<G: Game> {
    game: Arc<G>,
    record: GameRecord<G>,
    state: G::State,
    seats: Vec<Seat<G>>,
    /// The player who made each recorded move (redo tail included), aligned with the record.
    movers: Vec<PlayerId>,
    /// A resignation or agreed draw; rules outcomes come from the state.
    ending: Option<Ending>,
    draw_offer: Option<DrawOffer>,
    /// The cursor at which a draw was last declined: no new offer until a move is played.
    declined_at: Option<usize>,
    /// A seat whose controller failed: it is not polled again until the position changes.
    halted: Option<PlayerId>,
    events: Vec<SessionEvent<G::Move>>,
    log: Vec<String>,
}

impl<G: Game> GameSession<G> {
    /// Starts a new game from the standard position. Missing seats are filled with local
    /// humans and extra seats are ignored.
    #[must_use]
    pub fn new(game: Arc<G>, mut seats: Vec<Seat<G>>) -> Self {
        let count = usize::from(game.player_count());
        seats.truncate(count);
        while seats.len() < count {
            seats.push(Seat::human());
        }
        let record = GameRecord::new(game.as_ref());
        let state = record.initial_state().clone();
        GameSession {
            game,
            record,
            state,
            seats,
            movers: Vec::new(),
            ending: None,
            draw_offer: None,
            declined_at: None,
            halted: None,
            events: Vec::new(),
            log: Vec::new(),
        }
    }

    /// The game being played.
    #[must_use]
    pub fn game(&self) -> &G {
        &self.game
    }

    /// The game being played, shared (to build a new controller for a seat).
    #[must_use]
    pub fn shared_game(&self) -> &Arc<G> {
        &self.game
    }

    /// The current position.
    #[must_use]
    pub fn state(&self) -> &G::State {
        &self.state
    }

    /// The moves played so far, with redo history.
    #[must_use]
    pub fn record(&self) -> &GameRecord<G> {
        &self.record
    }

    /// The player to move.
    #[must_use]
    pub fn to_move(&self) -> PlayerId {
        self.game.current_player(&self.state)
    }

    /// The player who made each recorded move, redo tail included.
    #[must_use]
    pub fn movers(&self) -> &[PlayerId] {
        &self.movers
    }

    fn seat(&self, player: PlayerId) -> Option<&Seat<G>> {
        self.seats.get(usize::from(player.index()))
    }

    fn seat_mut(&mut self, player: PlayerId) -> Option<&mut Seat<G>> {
        self.seats.get_mut(usize::from(player.index()))
    }

    /// Whether a local human plays `player`.
    #[must_use]
    pub fn is_local_human(&self, player: PlayerId) -> bool {
        self.seat(player).is_some_and(Seat::is_local_human)
    }

    /// Whether the computer plays `player`.
    #[must_use]
    pub fn is_ai(&self, player: PlayerId) -> bool {
        self.seat(player).is_some_and(Seat::is_ai)
    }

    /// Every player a local human plays.
    #[must_use]
    pub fn local_humans(&self) -> Vec<PlayerId> {
        self.players().filter(|&p| self.is_local_human(p)).collect()
    }

    fn players(&self) -> impl Iterator<Item = PlayerId> + use<G> {
        (0..self.game.player_count()).map(PlayerId::new)
    }

    /// Whether a remote peer plays `player`.
    #[must_use]
    pub fn is_remote(&self, player: PlayerId) -> bool {
        self.seat(player).is_some_and(Seat::is_remote)
    }

    fn has_remote(&self) -> bool {
        self.seats.iter().any(|s| matches!(s, Seat::Remote(_)))
    }

    /// Whether a computer seat is searching (for a move or a draw decision).
    #[must_use]
    pub fn is_thinking(&self) -> bool {
        self.seats.iter().any(|seat| match seat {
            Seat::Ai(ai) => ai.is_thinking(),
            _ => false,
        })
    }

    /// Whether the board should accept input now: the game is running and a local human is
    /// to move.
    #[must_use]
    pub fn accepts_human_input(&self) -> bool {
        !self.is_over() && self.is_local_human(self.to_move())
    }

    /// The result, or `None` while the game runs.
    #[must_use]
    pub fn result(&self) -> Option<GameResult> {
        match self.ending {
            Some(Ending::Resigned(loser)) => Some(GameResult {
                outcome: Outcome::Win(loser.next(self.game.player_count())),
                ending: Ending::Resigned(loser),
            }),
            Some(Ending::Abandoned(gone)) => Some(GameResult {
                outcome: self.all_but(gone),
                ending: Ending::Abandoned(gone),
            }),
            Some(Ending::TimedOut(late)) => Some(GameResult {
                outcome: self.all_but(late),
                ending: Ending::TimedOut(late),
            }),
            Some(Ending::DrawAgreed) => Some(GameResult {
                outcome: Outcome::Draw(DrawReason::Agreement),
                ending: Ending::DrawAgreed,
            }),
            Some(Ending::Rules) | None => {
                self.game.outcome(&self.state).map(|outcome| GameResult {
                    outcome,
                    ending: Ending::Rules,
                })
            }
        }
    }

    /// Every seat but `loser` sharing the win: with two players, the other
    /// one wins.
    fn all_but(&self, loser: PlayerId) -> Outcome {
        let players = self.game.player_count();
        Outcome::shared((0..players).map(PlayerId::new).filter(|&p| p != loser))
            .unwrap_or(Outcome::Win(loser.next(players)))
    }

    /// How the game ended, or `None` while it runs.
    #[must_use]
    pub fn outcome(&self) -> Option<Outcome> {
        self.result().map(|r| r.outcome)
    }

    /// Whether the game has ended.
    #[must_use]
    pub fn is_over(&self) -> bool {
        self.ending.is_some() || self.game.outcome(&self.state).is_some()
    }

    /// The draw offer waiting for an answer, if any.
    #[must_use]
    pub fn draw_offer(&self) -> Option<DrawOffer> {
        self.draw_offer
    }

    /// Rejected moves and failed controllers, oldest first (the last 100).
    #[must_use]
    pub fn log(&self) -> &[String] {
        &self.log
    }

    /// Takes the events that happened since the last call.
    pub fn take_events(&mut self) -> Vec<SessionEvent<G::Move>> {
        std::mem::take(&mut self.events)
    }

    fn log_message(&mut self, message: String) {
        if self.log.len() >= LOG_LIMIT {
            self.log.remove(0);
        }
        self.log.push(message);
    }

    /// Hands a local human's move to the seat to move. Returns `false` if that seat is not a
    /// local human or the game is over. The move is validated when the session applies it.
    pub fn submit_human_move(&mut self, mv: G::Move) -> bool {
        if self.is_over() {
            return false;
        }
        match self.seat_mut(self.to_move()) {
            Some(Seat::Human(human)) => {
                human.submit(mv);
                true
            }
            _ => false,
        }
    }

    /// Polls the seat to move once and applies its move if it has one; also collects a
    /// computer's answer to a draw offer. Never blocks. Call it every frame.
    pub fn update(&mut self) {
        self.poll_draw_offer();
        if self.is_over() {
            return;
        }
        let by = self.to_move();
        if self.halted == Some(by) {
            return;
        }
        let Some(seat) = self.seats.get_mut(usize::from(by.index())) else {
            return;
        };
        match seat.controller().poll(&self.game, &self.state) {
            ControllerPoll::Pending => {}
            ControllerPoll::Ready(mv) => self.apply(by, mv),
            ControllerPoll::Resign => self.end(Ending::Resigned(by)),
            ControllerPoll::Failed(error) => {
                self.log_message(format!("{by}: {error}"));
                self.halted = Some(by);
                self.events
                    .push(SessionEvent::ControllerFailed { by, error });
            }
        }
    }

    /// Validates and applies `mv` for `by`.
    fn apply(&mut self, by: PlayerId, mv: G::Move) {
        let before = self.state.clone();
        match self.record.push(&self.game, mv.clone()) {
            Ok(next) => {
                self.state = next;
                self.movers.truncate(self.record.cursor() - 1);
                self.movers.push(by);
                self.draw_offer = None;
                for seat in &mut self.seats {
                    seat.controller().observe(&self.game, &before, &mv, by);
                }
                self.events.push(SessionEvent::MoveApplied {
                    index: self.record.cursor() - 1,
                    by,
                    mv,
                });
                if let Some(outcome) = self.game.outcome(&self.state) {
                    self.events.push(SessionEvent::GameOver(GameResult {
                        outcome,
                        ending: Ending::Rules,
                    }));
                }
            }
            Err(error) => {
                self.log_message(format!("{by} offered an invalid move {mv:?}: {error}"));
                if let Some(seat) = self.seat_mut(by) {
                    seat.controller().cancel();
                }
                self.events
                    .push(SessionEvent::MoveRejected { by, mv, error });
            }
        }
    }

    /// Ends the game by resignation or agreement.
    fn end(&mut self, ending: Ending) {
        self.ending = Some(ending);
        self.draw_offer = None;
        self.cancel_all();
        if let Some(result) = self.result() {
            self.events.push(SessionEvent::GameOver(result));
        }
    }

    /// The player a local "Resign" button resigns for: the only local human, or in hot-seat
    /// the local human to move. `None` when nobody may resign now.
    #[must_use]
    pub fn local_resigner(&self) -> Option<PlayerId> {
        if self.is_over() {
            return None;
        }
        match self.local_humans().as_slice() {
            [only] => Some(*only),
            [] => None,
            _ => Some(self.to_move()).filter(|&p| self.is_local_human(p)),
        }
    }

    /// Puts `seat` in `player`'s chair during the game and returns the seat that was
    /// there: online, a computer stands in for a person who dropped or left the table, and a
    /// person who comes back takes the chair again. The old controller is
    /// cancelled (a search it ran is dropped); the position, the record and the result do
    /// not change. A seat that had failed is polled again. A computer that now sits where a
    /// draw offer waits starts considering it. Returns `Err(seat)`, changing nothing, for a
    /// player the game does not have.
    ///
    /// # Errors
    ///
    /// Gives `seat` back when `player` is not a seat of this game.
    pub fn replace_seat(&mut self, player: PlayerId, seat: Seat<G>) -> Result<Seat<G>, Seat<G>> {
        let Some(slot) = self.seats.get_mut(usize::from(player.index())) else {
            return Err(seat);
        };
        let mut old = std::mem::replace(slot, seat);
        old.controller().cancel();
        if self.halted == Some(player) {
            self.halted = None;
        }
        if let Some(offer) = self.draw_offer.filter(|o| o.to == player) {
            let game = Arc::clone(&self.game);
            let state = self.state.clone();
            if let Some(Seat::Ai(ai)) = self.seat_mut(player) {
                ai.consider_draw(&game, &state, offer.to);
            }
        }
        Ok(old)
    }

    /// Asks the computer in `player`'s seat whether it accepts a draw now, for an online
    /// table where everyone must agree. Collect the answer with
    /// [`ai_draw_decision`](Self::ai_draw_decision). Returns `false` if the game is over or
    /// the computer does not play `player`.
    pub fn ask_ai_draw(&mut self, player: PlayerId) -> bool {
        if self.is_over() {
            return false;
        }
        let game = Arc::clone(&self.game);
        let state = self.state.clone();
        match self.seat_mut(player) {
            Some(Seat::Ai(ai)) => {
                ai.consider_draw(&game, &state, player);
                true
            }
            _ => false,
        }
    }

    /// The answer of the computer in `player`'s seat to [`ask_ai_draw`](Self::ask_ai_draw):
    /// `None` while it is still deciding or if no computer plays there. Never blocks.
    pub fn ai_draw_decision(&mut self, player: PlayerId) -> Option<bool> {
        match self.seat_mut(player) {
            Some(Seat::Ai(ai)) => ai.draw_decision(),
            _ => None,
        }
    }

    /// Ends the game as a draw everyone agreed to, collected outside the session (an
    /// online table). Returns `false` if the game is already over.
    pub fn agree_draw(&mut self) -> bool {
        if self.is_over() {
            return false;
        }
        self.end(Ending::DrawAgreed);
        true
    }

    /// Resigns for [`local_resigner`](Self::local_resigner). Returns `false` if nobody may.
    pub fn resign(&mut self) -> bool {
        match self.local_resigner() {
            Some(player) => {
                self.end(Ending::Resigned(player));
                true
            }
            None => false,
        }
    }

    /// Resigns for `player`, whoever plays it (a remote peer's resignation arrives this
    /// way). Returns `false` if the game is already over.
    pub fn resign_player(&mut self, player: PlayerId) -> bool {
        if self.is_over() || self.seat(player).is_none() {
            return false;
        }
        self.end(Ending::Resigned(player));
        true
    }

    /// Ends the game because the remote `player` left and did not come back; the other side
    /// wins. Returns `false` if the game is over or `player` is not a remote seat.
    pub fn claim_abandoned(&mut self, player: PlayerId) -> bool {
        if self.is_over() || !self.is_remote(player) {
            return false;
        }
        self.end(Ending::Abandoned(player));
        true
    }

    /// Ends the game because `player`, whose turn it is, ran out of time; the next player
    /// wins. Returns `false` if the game is over or it is not `player`'s turn.
    pub fn time_out(&mut self, player: PlayerId) -> bool {
        if self.is_over() || self.seat(player).is_none() || self.to_move() != player {
            return false;
        }
        self.end(Ending::TimedOut(player));
        true
    }

    /// Whether the local human to move may offer a draw now: the game runs, no offer is
    /// waiting, the last offer was not declined in this same position, and the opponent can
    /// answer (a local human, the computer, or a remote peer).
    #[must_use]
    pub fn can_offer_draw(&self) -> bool {
        let by = self.to_move();
        let to = by.next(self.game.player_count());
        !self.is_over()
            && self.draw_offer.is_none()
            && self.declined_at != Some(self.record.cursor())
            && self.is_local_human(by)
            && to != by
            && self
                .seat(to)
                .is_some_and(|s| s.is_local_human() || s.is_ai() || s.is_remote())
    }

    /// The local human to move offers a draw to the next player. A computer answers through
    /// a later [`update`](Self::update); a local human answers with
    /// [`answer_draw`](Self::answer_draw). Making a move withdraws the offer.
    pub fn offer_draw(&mut self) -> bool {
        if !self.can_offer_draw() {
            return false;
        }
        let by = self.to_move();
        let offer = DrawOffer {
            by,
            to: by.next(self.game.player_count()),
        };
        let game = Arc::clone(&self.game);
        let state = self.state.clone();
        if let Some(Seat::Ai(ai)) = self.seat_mut(offer.to) {
            ai.consider_draw(&game, &state, offer.to);
        }
        self.draw_offer = Some(offer);
        self.events.push(SessionEvent::DrawOffered(offer));
        true
    }

    /// Answers the waiting draw offer on behalf of a local human. Returns `false` if there is
    /// no offer to a local human.
    pub fn answer_draw(&mut self, accept: bool) -> bool {
        match self.draw_offer {
            Some(offer) if self.is_local_human(offer.to) => {
                self.resolve_draw(offer, accept);
                true
            }
            _ => false,
        }
    }

    /// Records a draw offer made by the remote `by` to the next player. Returns `false` if the
    /// game is over, an offer is already waiting, or `by` is not a remote seat.
    pub fn receive_draw_offer(&mut self, by: PlayerId) -> bool {
        if self.is_over() || self.draw_offer.is_some() || !self.is_remote(by) {
            return false;
        }
        let offer = DrawOffer {
            by,
            to: by.next(self.game.player_count()),
        };
        self.draw_offer = Some(offer);
        self.events.push(SessionEvent::DrawOffered(offer));
        true
    }

    /// Applies a remote peer's answer to the waiting draw offer. Returns `false` if there is
    /// no offer to a remote seat.
    pub fn answer_remote_draw(&mut self, accept: bool) -> bool {
        match self.draw_offer {
            Some(offer) if self.is_remote(offer.to) => {
                self.resolve_draw(offer, accept);
                true
            }
            _ => false,
        }
    }

    fn resolve_draw(&mut self, offer: DrawOffer, accept: bool) {
        self.draw_offer = None;
        if accept {
            self.end(Ending::DrawAgreed);
        } else {
            self.declined_at = Some(self.record.cursor());
            self.events
                .push(SessionEvent::DrawDeclined { by: offer.to });
        }
    }

    fn poll_draw_offer(&mut self) {
        let Some(offer) = self.draw_offer else {
            return;
        };
        let decision = match self.seat_mut(offer.to) {
            Some(Seat::Ai(ai)) => ai.draw_decision(),
            _ => None,
        };
        if let Some(accept) = decision {
            self.resolve_draw(offer, accept);
        }
    }

    /// The cursor [`undo`](Self::undo) goes back to: one move back in hot-seat; with a
    /// computer opponent, back to the human's previous turn.
    fn undo_target(&self) -> Option<usize> {
        let any_human = self.seats.iter().any(Seat::is_local_human);
        (0..self.record.cursor())
            .rev()
            .find(|&i| !any_human || self.movers.get(i).is_some_and(|&p| self.is_local_human(p)))
    }

    /// The cursor [`redo`](Self::redo) goes forward to: the next position where a local human
    /// is to move, or the end of the record.
    fn redo_target(&self) -> Option<usize> {
        let any_human = self.seats.iter().any(Seat::is_local_human);
        let len = self.record.len();
        (self.record.cursor() + 1..=len).find(|&i| {
            i == len || !any_human || self.movers.get(i).is_some_and(|&p| self.is_local_human(p))
        })
    }

    /// Whether [`undo`](Self::undo) would do something. Never with a remote seat.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.has_remote() && (self.ending.is_some() || self.undo_target().is_some())
    }

    /// Whether [`redo`](Self::redo) would do something. Never with a remote seat.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.has_remote() && self.ending.is_none() && self.redo_target().is_some()
    }

    /// Takes back moves: one in hot-seat, or back to the human's previous turn against the
    /// computer. Undoing a resignation or agreed draw only reopens the game. Any search is
    /// cancelled. Returns `false` if there is nothing to undo.
    pub fn undo(&mut self) -> bool {
        if !self.can_undo() {
            return false;
        }
        if self.ending.take().is_none() {
            let Some(target) = self.undo_target() else {
                return false;
            };
            if self.record.seek(target).is_err() {
                return false;
            }
        }
        self.reload();
        true
    }

    /// The cursor an agreed online undo for `player` goes back to: the position before
    /// `player`'s last move.
    fn undo_target_for(&self, player: PlayerId) -> Option<usize> {
        (0..self.record.cursor())
            .rev()
            .find(|&i| self.movers.get(i) == Some(&player))
    }

    /// Whether [`undo_for`](Self::undo_for) would do something: the game runs and `player`
    /// has moved.
    #[must_use]
    pub fn can_undo_for(&self, player: PlayerId) -> bool {
        !self.is_over() && self.undo_target_for(player).is_some()
    }

    /// Takes back moves to `player`'s previous turn, whoever plays the other seats. Online
    /// play calls it on both sides once the opponent has agreed, so both reach the same
    /// position. Returns `false` if there is nothing to undo.
    pub fn undo_for(&mut self, player: PlayerId) -> bool {
        let Some(target) = self.undo_target_for(player).filter(|_| !self.is_over()) else {
            return false;
        };
        if self.record.seek(target).is_err() {
            return false;
        }
        self.reload();
        true
    }

    /// Replaces the record with `record` (an online resync), keeping the seats and any
    /// resignation. The movers are derived from the positions. Returns `Ok(false)` if the
    /// record already has the same played moves, which leaves everything untouched.
    ///
    /// # Errors
    ///
    /// Returns a [`RecordError`] if `record` does not replay under this game's rules; the
    /// session is then unchanged.
    pub fn replace_record(&mut self, record: GameRecord<G>) -> Result<bool, RecordError> {
        let states = record.replay(&self.game)?;
        if record.rules() == self.record.rules()
            && record.initial_state() == self.record.initial_state()
            && record.played() == self.record.played()
        {
            return Ok(false);
        }
        self.movers = states
            .iter()
            .zip(record.moves())
            .map(|(state, _)| self.game.current_player(state))
            .collect();
        self.record = record;
        self.reload();
        Ok(true)
    }

    /// Replays undone moves, up to the next turn of a local human. Returns `false` if there is
    /// nothing to redo.
    pub fn redo(&mut self) -> bool {
        let Some(target) = self.redo_target().filter(|_| self.can_redo()) else {
            return false;
        };
        if self.record.seek(target).is_err() {
            return false;
        }
        self.reload();
        true
    }

    /// Starts again from the initial position with the same seats.
    pub fn restart(&mut self) {
        self.record = GameRecord::new(self.game.as_ref());
        self.movers.clear();
        self.ending = None;
        self.reload();
    }

    /// Rebuilds the state from the record after undo, redo or restart, and cancels every
    /// controller so nothing computed for the old position is played.
    fn reload(&mut self) {
        self.cancel_all();
        self.draw_offer = None;
        self.declined_at = None;
        self.halted = None;
        match self.record.current_state(&self.game) {
            Ok(state) => self.state = state,
            Err(err) => self.log_message(format!("could not rebuild the position: {err}")),
        }
        self.events.push(SessionEvent::PositionReset);
    }

    fn cancel_all(&mut self) {
        for seat in &mut self.seats {
            seat.controller().cancel();
        }
    }
}

impl<G: Game> Drop for GameSession<G> {
    /// Leaving a game (new game, back to the menu, quitting) stops every search.
    fn drop(&mut self) {
        self.cancel_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tictactoe_tests::{Cell, TicTacToe, TicTacToeRules, game, sq};

    type Session = GameSession<TicTacToe>;

    /// Gives the answers it was built with, in order, then stays silent.
    struct Scripted(Vec<ControllerPoll<Cell>>);

    impl PlayerController<TicTacToe> for Scripted {
        fn poll(
            &mut self,
            _game: &TicTacToe,
            _state: &<TicTacToe as Game>::State,
        ) -> ControllerPoll<Cell> {
            if self.0.is_empty() {
                ControllerPoll::Pending
            } else {
                self.0.remove(0)
            }
        }

        fn cancel(&mut self) {}
    }

    fn scripted(answers: Vec<ControllerPoll<Cell>>) -> Seat<TicTacToe> {
        Seat::Remote(Box::new(Scripted(answers)))
    }

    /// A computer that plays the first legal move at once and always gives the same answer
    /// to a draw offer.
    struct FirstMove {
        accept: bool,
        asked: bool,
    }

    impl PlayerController<TicTacToe> for FirstMove {
        fn poll(
            &mut self,
            game: &TicTacToe,
            state: &<TicTacToe as Game>::State,
        ) -> ControllerPoll<Cell> {
            game.legal_moves(state)
                .first()
                .map_or(ControllerPoll::Pending, |&mv| ControllerPoll::Ready(mv))
        }

        fn cancel(&mut self) {
            self.asked = false;
        }
    }

    impl AiSeat<TicTacToe> for FirstMove {
        fn is_thinking(&self) -> bool {
            self.asked
        }

        fn consider_draw(
            &mut self,
            _game: &TicTacToe,
            _state: &<TicTacToe as Game>::State,
            _me: PlayerId,
        ) {
            self.asked = true;
        }

        fn draw_decision(&mut self) -> Option<bool> {
            std::mem::take(&mut self.asked).then_some(self.accept)
        }
    }

    fn computer(accept: bool) -> Seat<TicTacToe> {
        Seat::Ai(Box::new(FirstMove {
            accept,
            asked: false,
        }))
    }

    fn session(seats: Vec<Seat<TicTacToe>>) -> Session {
        GameSession::new(Arc::new(game()), seats)
    }

    fn play(session: &mut Session, mv: Cell) {
        assert!(session.submit_human_move(mv));
        session.update();
    }

    #[test]
    fn a_game_is_played_to_its_end_and_reported() {
        let mut session = session(vec![]);
        assert_eq!(session.local_humans().len(), 2);
        for mv in [sq(0, 0), sq(0, 1), sq(1, 0), sq(1, 1), sq(2, 0)] {
            play(&mut session, mv);
        }
        let result = GameResult {
            outcome: Outcome::Win(PlayerId::FIRST),
            ending: Ending::Rules,
        };
        assert_eq!(session.result(), Some(result.clone()));
        let events = session.take_events();
        assert_eq!(
            events.first(),
            Some(&SessionEvent::MoveApplied {
                index: 0,
                by: PlayerId::FIRST,
                mv: sq(0, 0)
            })
        );
        assert_eq!(events.last(), Some(&SessionEvent::GameOver(result)));
        assert!(!session.submit_human_move(sq(2, 2)));
        assert!(!session.accepts_human_input());
    }

    #[test]
    fn an_illegal_move_is_rejected_and_changes_nothing() {
        // The second player answers on the square that was just taken.
        let taken = scripted(vec![ControllerPoll::Ready(sq(1, 1))]);
        let mut session = session(vec![Seat::human(), taken]);
        play(&mut session, sq(1, 1));
        session.take_events();
        let before = (session.state().clone(), session.record().clone());
        session.update();
        assert!(matches!(
            session.take_events().as_slice(),
            [SessionEvent::MoveRejected { by, mv, .. }]
                if *by == PlayerId::SECOND && *mv == sq(1, 1)
        ));
        assert_eq!((session.state().clone(), session.record().clone()), before);
        assert_eq!(session.log().len(), 1);
        assert!(!session.is_over());
    }

    #[test]
    fn undo_and_redo_go_one_move_at_a_time_between_two_people() {
        let mut session = session(vec![]);
        assert!(!session.can_undo());
        play(&mut session, sq(0, 0));
        let after_one = session.state().clone();
        play(&mut session, sq(1, 1));
        let after_two = session.state().clone();
        session.take_events();

        assert!(session.undo());
        assert_eq!(session.state(), &after_one);
        assert_eq!(session.take_events(), vec![SessionEvent::PositionReset]);
        assert!(session.redo());
        assert_eq!(session.state(), &after_two);
        assert!(!session.can_redo());

        // A new move after an undo drops the moves that could be redone.
        assert!(session.undo());
        play(&mut session, sq(2, 2));
        assert!(!session.can_redo());
        assert_eq!(session.movers(), &[PlayerId::FIRST, PlayerId::SECOND]);
    }

    #[test]
    fn undo_against_the_computer_goes_back_to_the_persons_turn() {
        let mut session = session(vec![Seat::human(), computer(false)]);
        play(&mut session, sq(1, 1));
        session.update();
        assert_eq!(session.record().cursor(), 2);
        assert!(session.undo());
        assert_eq!(session.record().cursor(), 0);
        assert!(session.redo());
        assert_eq!(session.record().cursor(), 2);
        assert!(session.accepts_human_input());
    }

    #[test]
    fn resigning_ends_the_game_and_undo_reopens_it() {
        let mut session = session(vec![]);
        play(&mut session, sq(0, 0));
        assert!(session.resign());
        assert!(!session.resign());
        assert_eq!(
            session.result(),
            Some(GameResult {
                outcome: Outcome::Win(PlayerId::FIRST),
                ending: Ending::Resigned(PlayerId::SECOND),
            })
        );
        assert!(session.undo());
        assert!(!session.is_over());
        assert_eq!(session.record().cursor(), 1);
    }

    #[test]
    fn a_controller_can_resign() {
        let mut session = session(vec![scripted(vec![ControllerPoll::Resign])]);
        session.update();
        assert_eq!(session.outcome(), Some(Outcome::Win(PlayerId::SECOND)));
    }

    #[test]
    fn a_draw_is_offered_once_per_position_and_ends_the_game_when_accepted() {
        let mut session = session(vec![]);
        assert!(session.offer_draw());
        assert!(!session.offer_draw());
        assert!(session.answer_draw(false));
        assert!(!session.can_offer_draw());
        play(&mut session, sq(0, 0));
        assert!(session.offer_draw());
        // Playing on withdraws the offer.
        play(&mut session, sq(1, 1));
        assert_eq!(session.draw_offer(), None);
        assert!(session.offer_draw());
        assert!(session.answer_draw(true));
        assert_eq!(
            session.result(),
            Some(GameResult {
                outcome: Outcome::Draw(DrawReason::Agreement),
                ending: Ending::DrawAgreed,
            })
        );
    }

    #[test]
    fn the_computer_answers_a_draw_offer_in_an_update() {
        for accept in [true, false] {
            let mut session = session(vec![Seat::human(), computer(accept)]);
            assert!(session.offer_draw());
            assert!(session.is_thinking());
            assert!(!session.answer_draw(true));
            session.update();
            assert_eq!(session.draw_offer(), None);
            assert_eq!(session.is_over(), accept);
        }
    }

    #[test]
    fn a_failed_controller_is_not_polled_again_until_its_seat_is_replaced() {
        let failure = ControllerError::Internal("boom".into());
        let failing = scripted(vec![
            ControllerPoll::Failed(failure.clone()),
            ControllerPoll::Ready(sq(0, 0)),
        ]);
        let mut session = session(vec![failing]);
        session.update();
        session.update();
        assert_eq!(
            session.take_events(),
            vec![SessionEvent::ControllerFailed {
                by: PlayerId::FIRST,
                error: failure
            }]
        );
        assert!(session.record().is_empty());

        let old = session.replace_seat(PlayerId::FIRST, computer(false));
        assert!(old.is_ok_and(|seat| seat.is_remote()));
        assert!(session.is_ai(PlayerId::FIRST));
        session.update();
        assert_eq!(session.record().cursor(), 1);

        let refused = session.replace_seat(PlayerId::new(2), Seat::human());
        assert!(refused.is_err_and(|seat| seat.is_local_human()));
    }

    #[test]
    fn a_record_can_be_loaded_if_it_replays_under_the_same_rules() {
        let mut session = session(vec![]);
        let mut record = GameRecord::new(session.game());
        for mv in [sq(0, 0), sq(1, 1), sq(2, 2)] {
            record.push(session.game(), mv).unwrap();
        }
        assert_eq!(session.replace_record(record.clone()), Ok(true));
        assert_eq!(session.replace_record(record.clone()), Ok(false));
        assert_eq!(session.record(), &record);
        assert_eq!(session.to_move(), PlayerId::SECOND);
        assert_eq!(session.movers().len(), 3);

        let other = TicTacToe::new(TicTacToeRules { size: 4 }).unwrap();
        assert_eq!(
            session.replace_record(GameRecord::new(&other)),
            Err(RecordError::RulesMismatch)
        );
        assert_eq!(session.record(), &record);
    }
}
