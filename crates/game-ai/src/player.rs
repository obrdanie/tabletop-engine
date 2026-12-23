//! [`AiPlayer`] and [`HiddenAiPlayer`]: the controllers as finished computer seats
//! ([`AiSeat`]) for a [`GameSession`](tabletop_core::GameSession), with draw decisions.

use std::sync::Arc;
use std::time::Duration;

use tabletop_core::{AiSeat, ControllerPoll, Game, HiddenInfo, PlayerController, PlayerId};

use crate::{
    AiController, AiProfile, DeterminizedController, Evaluator, HiddenInfoEvaluator, Score,
    SearchConfig, SearchLimits, SearchTask, Searcher, TaskPoll, is_mate_score,
};

/// The computer accepts a draw only when its evaluation is within this many units of even
/// (half an ordinary piece on the recommended scale).
const DRAW_ACCEPT_MARGIN: Score = 50;

/// The search used to judge a draw offer: short and deterministic.
fn draw_search_config() -> SearchConfig {
    SearchConfig {
        limits: SearchLimits {
            max_depth: Some(6),
            time: Some(Duration::from_millis(300)),
        },
        tt_bytes: 1 << 20,
        seed: Some(0),
        ..SearchConfig::default()
    }
}

/// Whether a computer whose evaluation (from its own side) is `score` accepts a draw.
///
/// It accepts when the position is near even: from `-DRAW_ACCEPT_MARGIN` up to
/// `DRAW_ACCEPT_MARGIN - contempt`. An opponent with contempt for draws wants to be slightly
/// worse before it agrees (with contempt above the margin, more than slightly); one that
/// welcomes draws (negative contempt) also takes them when somewhat better. A forced result
/// is never traded for a draw.
fn accepts_draw(score: Score, contempt: Score) -> bool {
    let upper = DRAW_ACCEPT_MARGIN.saturating_sub(contempt);
    !is_mate_score(score) && (-DRAW_ACCEPT_MARGIN..=upper).contains(&score)
}

/// A draw decision in progress.
struct DrawSearch<G: Game, E> {
    task: SearchTask<G, E>,
    /// The search scores for the side to move; negate when that is not the computer.
    negate: bool,
}

/// A computer seat: moves come from an [`AiController`]; draw offers are judged by a short
/// search on its own background thread, so neither ever blocks the caller.
///
/// It accepts a draw when the position is near even, less its contempt for draws, and never
/// trades a forced win for one or takes one when clearly behind.
pub struct AiPlayer<G: Game, E> {
    game: Arc<G>,
    evaluator: E,
    controller: AiController<G, E>,
    draw: Option<DrawSearch<G, E>>,
    decided: Option<bool>,
    /// How much this computer dislikes draws (from its profile).
    contempt: Score,
}

impl<G: Game, E: Evaluator<G> + Clone + Send + 'static> AiPlayer<G, E> {
    /// A computer for `game` with an explicit search configuration.
    #[must_use]
    pub fn new(game: Arc<G>, evaluator: E, config: SearchConfig) -> Self {
        AiPlayer {
            controller: AiController::new(Arc::clone(&game), evaluator.clone(), config),
            game,
            evaluator,
            draw: None,
            decided: None,
            contempt: config.contempt,
        }
    }

    /// A computer that plays like `profile`: the style goes to the evaluator (also used to
    /// judge draw offers) and the rest to the search. `seed` makes its choices repeatable.
    #[must_use]
    pub fn with_profile(
        game: Arc<G>,
        mut evaluator: E,
        profile: &AiProfile,
        seed: Option<u64>,
    ) -> Self {
        evaluator.set_style(&profile.style);
        Self::new(game, evaluator, profile.search_config(seed))
    }

    /// The controller that finds the moves: whether it is searching for one, and the result of
    /// its last search ([`AiController::last_result`]), for display or logging.
    #[must_use]
    pub fn controller(&self) -> &AiController<G, E> {
        &self.controller
    }
}

impl<G: Game, E: Evaluator<G> + Clone + Send + 'static> PlayerController<G> for AiPlayer<G, E> {
    fn poll(&mut self, game: &G, state: &G::State) -> ControllerPoll<G::Move> {
        self.controller.poll(game, state)
    }

    fn observe(&mut self, game: &G, before: &G::State, mv: &G::Move, by: PlayerId) {
        self.controller.observe(game, before, mv, by);
    }

    fn cancel(&mut self) {
        self.controller.cancel();
        // Dropping the task stops its search.
        self.draw = None;
        self.decided = None;
    }
}

impl<G: Game, E: Evaluator<G> + Clone + Send + 'static> AiSeat<G> for AiPlayer<G, E> {
    fn is_thinking(&self) -> bool {
        self.controller.is_thinking() || self.draw.is_some()
    }

    fn consider_draw(&mut self, game: &G, state: &G::State, me: PlayerId) {
        self.draw = None;
        self.decided = None;
        if game.outcome(state).is_some() {
            self.decided = Some(false);
            return;
        }
        let evaluator = self.evaluator.clone();
        let make = move || Box::new(Searcher::new(evaluator, draw_search_config()));
        match SearchTask::spawn_with(make, Arc::clone(&self.game), state.clone()) {
            Ok(task) => {
                self.draw = Some(DrawSearch {
                    task,
                    negate: game.current_player(state) != me,
                });
            }
            Err(_) => self.decided = Some(false),
        }
    }

    fn draw_decision(&mut self) -> Option<bool> {
        if let Some(decided) = self.decided.take() {
            return Some(decided);
        }
        let draw = self.draw.as_ref()?;
        let decision = match draw.task.try_finish() {
            TaskPoll::Pending => return None,
            TaskPoll::Done(_, result) => {
                let score = if draw.negate {
                    -result.score
                } else {
                    result.score
                };
                accepts_draw(score, self.contempt)
            }
            TaskPoll::Lost => false,
        };
        self.draw = None;
        Some(decision)
    }
}

/// A computer seat in a game with hidden information: moves come from a
/// [`DeterminizedController`], which decides from the seat's view only.
///
/// It declines every draw offer: judging one would need a search of the hidden state.
pub struct HiddenAiPlayer<G: HiddenInfo, E> {
    controller: DeterminizedController<G, E>,
}

impl<G: HiddenInfo, E: HiddenInfoEvaluator<G> + Clone + Send + 'static> HiddenAiPlayer<G, E> {
    /// A computer that plays like `profile`; `seed` makes its choices repeatable.
    #[must_use]
    pub fn with_profile(
        game: Arc<G>,
        evaluator: E,
        profile: &AiProfile,
        seed: Option<u64>,
    ) -> Self {
        HiddenAiPlayer {
            controller: DeterminizedController::with_profile(game, evaluator, profile, seed),
        }
    }

    /// The controller that finds the moves: whether it is searching for one, and the result of
    /// its last search ([`DeterminizedController::last_result`]), for display or logging.
    #[must_use]
    pub fn controller(&self) -> &DeterminizedController<G, E> {
        &self.controller
    }
}

impl<G: HiddenInfo, E: HiddenInfoEvaluator<G> + Clone + Send + 'static> PlayerController<G>
    for HiddenAiPlayer<G, E>
{
    fn poll(&mut self, game: &G, state: &G::State) -> ControllerPoll<G::Move> {
        self.controller.poll(game, state)
    }

    fn observe(&mut self, game: &G, before: &G::State, mv: &G::Move, by: PlayerId) {
        self.controller.observe(game, before, mv, by);
    }

    fn cancel(&mut self) {
        self.controller.cancel();
    }
}

impl<G: HiddenInfo, E: HiddenInfoEvaluator<G> + Clone + Send + 'static> AiSeat<G>
    for HiddenAiPlayer<G, E>
{
    fn is_thinking(&self) -> bool {
        self.controller.is_thinking()
    }

    fn consider_draw(&mut self, _game: &G, _state: &G::State, _me: PlayerId) {}

    fn draw_decision(&mut self) -> Option<bool> {
        Some(false)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use tabletop_core::{Ending, GameSession, Seat};

    use super::*;
    use crate::MATE;
    use crate::test_game::{ShellEvaluator, ShellGame, TicTacToe, TttEvaluator};

    /// A quick, neutral profile.
    fn quick() -> AiProfile {
        AiProfile {
            max_depth: 2,
            time_ms: 250,
            ..AiProfile::FULL_STRENGTH
        }
    }

    fn computer(profile: &AiProfile) -> AiPlayer<TicTacToe, TttEvaluator> {
        AiPlayer::with_profile(Arc::new(TicTacToe), TttEvaluator, profile, Some(1))
    }

    /// Updates `session` until `done`, or fails after ten seconds.
    fn run_until<G: Game>(session: &mut GameSession<G>, done: impl Fn(&GameSession<G>) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done(session) {
            assert!(Instant::now() < deadline, "the computer never answered");
            session.update();
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn two_computers_play_a_whole_game_in_a_session() {
        let seats = vec![
            Seat::Ai(Box::new(computer(&quick()))),
            Seat::Ai(Box::new(computer(&quick()))),
        ];
        let mut session = GameSession::new(Arc::new(TicTacToe), seats);
        run_until(&mut session, GameSession::is_over);
        assert_eq!(session.result().map(|r| r.ending), Some(Ending::Rules));
        assert!(session.log().is_empty());
    }

    #[test]
    fn the_last_search_can_be_read_through_the_controller() {
        let mut ai = computer(&quick());
        let start = TicTacToe.initial_state();
        assert!(ai.controller().last_result().is_none());
        assert_eq!(ai.poll(&TicTacToe, &start), ControllerPoll::Pending);
        assert!(ai.is_thinking() && ai.controller().is_thinking());
        let deadline = Instant::now() + Duration::from_secs(10);
        let mv = loop {
            assert!(Instant::now() < deadline, "the computer never answered");
            if let ControllerPoll::Ready(mv) = ai.poll(&TicTacToe, &start) {
                break mv;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        let result = ai.controller().last_result();
        assert_eq!(result.and_then(|r| r.best_move), Some(mv));
    }

    #[test]
    fn judging_a_draw_is_thinking_but_not_a_search_for_a_move() {
        let mut ai = computer(&quick());
        ai.consider_draw(&TicTacToe, &TicTacToe.initial_state(), PlayerId::SECOND);
        assert!(ai.is_thinking());
        assert!(!ai.controller().is_thinking());
        ai.cancel();
        assert!(!ai.is_thinking());
        assert_eq!(ai.draw_decision(), None);
    }

    #[test]
    fn contempt_decides_an_even_draw_offer() {
        for (contempt, accepts) in [(0, true), (200, false)] {
            let profile = AiProfile {
                contempt,
                ..quick()
            };
            let seats = vec![Seat::human(), Seat::Ai(Box::new(computer(&profile)))];
            let mut session = GameSession::new(Arc::new(TicTacToe), seats);
            assert!(session.offer_draw());
            run_until(&mut session, |s| s.draw_offer().is_none());
            assert_eq!(session.is_over(), accepts, "contempt {contempt}");
        }
    }

    #[test]
    fn a_seat_with_hidden_information_declines_every_draw() {
        let game = ShellGame::cups(3);
        let state = game.initial_state();
        let mut ai =
            HiddenAiPlayer::with_profile(Arc::new(game), ShellEvaluator, &quick(), Some(1));
        ai.consider_draw(&ShellGame::cups(3), &state, PlayerId::FIRST);
        assert!(!ai.is_thinking());
        assert_eq!(ai.draw_decision(), Some(false));
    }

    #[test]
    fn draw_margin() {
        assert!(accepts_draw(0, 0));
        assert!(accepts_draw(-DRAW_ACCEPT_MARGIN, 0));
        assert!(accepts_draw(DRAW_ACCEPT_MARGIN, 0));
        assert!(!accepts_draw(DRAW_ACCEPT_MARGIN + 1, 0));
        assert!(!accepts_draw(-300, 0));
        assert!(!accepts_draw(MATE - 5, 0));
        assert!(!accepts_draw(-(MATE - 5), -100));
    }

    #[test]
    fn contempt_moves_the_upper_bound() {
        // Contempt 30: an even position is fine, being 30 better is not.
        assert!(accepts_draw(0, 30));
        assert!(accepts_draw(20, 30));
        assert!(!accepts_draw(21, 30));
        // Contempt 100: only a position at least 50 worse.
        assert!(!accepts_draw(0, 100));
        assert!(accepts_draw(-50, 100));
        // An opponent that likes draws takes one when 120 better, still not when lost.
        assert!(accepts_draw(120, -100));
        assert!(!accepts_draw(-51, -100));
    }
}
