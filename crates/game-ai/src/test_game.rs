//! Tiny games used to test the search without depending on any real game crate:
//! tic-tac-toe, a shell game with a hidden coin, and take-away for more than two seats.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tabletop_core::{
    DrawReason, Game, HiddenInfo, Outcome, PlayerId, RulesError, SplitMix64, StableHasher,
    StateHash,
};

use crate::{Evaluator, HiddenInfoEvaluator, MATE, MATE_BOUND, Recall, Score};

const LINES: [[usize; 3]; 8] = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
];

/// X (the first player) to move and able to win at once on square 2. O threatens 5.
pub const X_WINS_IN_ONE: &str = "XX.OO....";

/// Tic-tac-toe. X is [`PlayerId::FIRST`].
pub struct TicTacToe;

/// A position: 0 empty, 1 X, 2 O.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct Board {
    cells: [u8; 9],
}

impl Board {
    /// The number of marks on the board.
    pub fn marks(&self) -> usize {
        self.cells.iter().filter(|&&c| c != 0).count()
    }

    fn mover_mark(&self) -> u8 {
        if self.marks().is_multiple_of(2) { 1 } else { 2 }
    }

    fn winner(&self) -> Option<u8> {
        LINES.iter().find_map(|line| {
            let [a, b, c] = line.map(|i| self.cells[i]);
            (a != 0 && a == b && b == c).then_some(a)
        })
    }
}

/// Builds a position from 9 characters: `X`, `O` or `.`. The side to move follows from the
/// number of marks.
pub fn position(cells: &str) -> Board {
    let mut board = Board { cells: [0; 9] };
    for (cell, ch) in board.cells.iter_mut().zip(cells.chars()) {
        *cell = match ch {
            'X' => 1,
            'O' => 2,
            _ => 0,
        };
    }
    board
}

impl Game for TicTacToe {
    type Rules = ();
    type State = Board;
    type Move = u8;

    fn new((): ()) -> Result<Self, RulesError> {
        Ok(TicTacToe)
    }

    fn rules(&self) -> &() {
        &()
    }

    fn initial_state(&self) -> Board {
        Board { cells: [0; 9] }
    }

    fn current_player(&self, state: &Board) -> PlayerId {
        PlayerId::new(state.mover_mark() - 1)
    }

    fn generate_moves(&self, state: &Board, out: &mut Vec<u8>) {
        if self.outcome(state).is_none() {
            out.extend((0..9u8).filter(|&i| state.cells[usize::from(i)] == 0));
        }
    }

    fn apply(&self, state: &Board, mv: &u8) -> Board {
        let mut next = state.clone();
        next.cells[usize::from(*mv)] = state.mover_mark();
        next
    }

    fn outcome(&self, state: &Board) -> Option<Outcome> {
        if let Some(mark) = state.winner() {
            return Some(Outcome::Win(PlayerId::new(mark - 1)));
        }
        (state.marks() == 9).then_some(Outcome::Draw(DrawReason::BoardFull))
    }

    fn state_hash(&self, state: &Board) -> StateHash {
        let mut hasher = StableHasher::new();
        hasher.write_bytes(&state.cells);
        hasher.finish()
    }
}

/// Lines still open for the mover minus lines still open for the opponent.
#[derive(Clone)]
pub struct TttEvaluator;

impl Evaluator<TicTacToe> for TttEvaluator {
    fn evaluate(&self, _game: &TicTacToe, state: &Board) -> Score {
        let me = state.mover_mark();
        let open = |mark: u8| {
            LINES
                .iter()
                .filter(|line| {
                    line.iter()
                        .all(|&i| state.cells[i] == 0 || state.cells[i] == mark)
                })
                .count()
        };
        let mine = i32::try_from(open(me)).unwrap_or(0);
        let theirs = i32::try_from(open(3 - me)).unwrap_or(0);
        10 * (mine - theirs)
    }

    fn move_order_score(&self, _game: &TicTacToe, _state: &Board, mv: &u8) -> Score {
        // Centre, then corners, then edges.
        match mv {
            4 => 2,
            0 | 2 | 6 | 8 => 1,
            _ => 0,
        }
    }
}

/// Every position reachable from the empty board.
pub fn reachable_states() -> Vec<Board> {
    let game = TicTacToe;
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![game.initial_state()];
    let mut all = Vec::new();
    while let Some(state) = stack.pop() {
        if !seen.insert(state.clone()) {
            continue;
        }
        for mv in game.legal_moves(&state) {
            stack.push(game.apply(&state, &mv));
        }
        all.push(state);
    }
    all
}

/// Converts a child's score into its parent's point of view, one ply further from the end.
pub fn parent_score(child: Score) -> Score {
    if child > MATE_BOUND {
        -(child - 1)
    } else if child < -MATE_BOUND {
        -(child + 1)
    } else {
        -child
    }
}

/// The exact game value of `state` for the side to move, without pruning: `MATE - n` for a
/// win `n` plies away, `-(MATE - n)` for a loss, 0 for a draw.
pub fn minimax(state: &Board, memo: &mut HashMap<Board, Score>) -> Score {
    if let Some(&score) = memo.get(state) {
        return score;
    }
    let game = TicTacToe;
    let score = match game.outcome(state) {
        Some(Outcome::Win(winner)) if winner == game.current_player(state) => MATE,
        Some(Outcome::Win(_)) => -MATE,
        Some(_) => 0,
        None => game
            .legal_moves(state)
            .iter()
            .map(|mv| parent_score(minimax(&game.apply(state, mv), memo)))
            .max()
            .unwrap_or(0),
    };
    memo.insert(state.clone(), score);
    score
}

// ---------------------------------------------------------------------------------------
// A shell game: hidden information for the determinized search
// ---------------------------------------------------------------------------------------

/// A shell game: a coin lies under one of several cups, hidden from the first player
/// (the only one to move) unless it was shown. The first player bets on a cup (winning if
/// the coin is there, losing otherwise) or passes (a draw).
pub struct ShellGame {
    cups: u8,
}

impl ShellGame {
    /// A game with `cups` cups.
    pub fn cups(cups: u8) -> Self {
        ShellGame { cups }
    }
}

/// A position of the shell game.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct ShellState {
    coin: u8,
    shown: bool,
    done: Option<ShellMove>,
}

impl ShellState {
    /// The coin under cup `coin`, shown to the first player or not; nobody has moved.
    pub fn new(coin: u8, shown: bool) -> Self {
        ShellState {
            coin,
            shown,
            done: None,
        }
    }
}

/// The first player's one move.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum ShellMove {
    /// Bet on this cup.
    Bet(u8),
    /// Take the draw.
    Pass,
}

/// What a seat knows: the coin if it may see it.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ShellView {
    coin: Option<u8>,
    shown: bool,
    done: Option<ShellMove>,
}

impl Game for ShellGame {
    type Rules = u8;
    type State = ShellState;
    type Move = ShellMove;

    fn new(cups: u8) -> Result<Self, RulesError> {
        Ok(ShellGame { cups })
    }

    fn rules(&self) -> &u8 {
        &self.cups
    }

    fn initial_state(&self) -> ShellState {
        ShellState::new(0, false)
    }

    fn current_player(&self, _: &ShellState) -> PlayerId {
        PlayerId::FIRST
    }

    fn generate_moves(&self, state: &ShellState, out: &mut Vec<ShellMove>) {
        if state.done.is_none() {
            out.extend((0..self.cups).map(ShellMove::Bet));
            out.push(ShellMove::Pass);
        }
    }

    fn apply(&self, state: &ShellState, mv: &ShellMove) -> ShellState {
        ShellState {
            done: Some(*mv),
            ..state.clone()
        }
    }

    fn outcome(&self, state: &ShellState) -> Option<Outcome> {
        match state.done? {
            ShellMove::Bet(cup) if cup == state.coin => Some(Outcome::Win(PlayerId::FIRST)),
            ShellMove::Bet(_) => Some(Outcome::Win(PlayerId::new(1))),
            ShellMove::Pass => Some(Outcome::Draw(DrawReason::Agreement)),
        }
    }

    fn state_hash(&self, state: &ShellState) -> StateHash {
        let mut hasher = StableHasher::new();
        let done = match state.done {
            None => 0,
            Some(ShellMove::Pass) => 1,
            Some(ShellMove::Bet(cup)) => 2 + u64::from(cup),
        };
        hasher.write_u64(u64::from(state.coin) << 32 | u64::from(state.shown) << 16 | done);
        hasher.finish()
    }
}

impl HiddenInfo for ShellGame {
    type View = ShellView;

    fn view(&self, state: &ShellState, viewer: PlayerId) -> ShellView {
        ShellView {
            coin: (state.shown || viewer != PlayerId::FIRST).then_some(state.coin),
            shown: state.shown,
            done: state.done,
        }
    }

    fn determinize(&self, view: &ShellView, _: PlayerId, rng: &mut SplitMix64) -> ShellState {
        let coin = view.coin.unwrap_or_else(|| {
            u8::try_from(rng.next_u64() % u64::from(self.cups.max(1))).unwrap_or(0)
        });
        ShellState {
            coin,
            shown: view.shown,
            done: view.done,
        }
    }
}

/// Scores nothing; forgets that the coin was shown unless it remembers at least one entry.
#[derive(Clone)]
pub struct ShellEvaluator;

impl Evaluator<ShellGame> for ShellEvaluator {
    fn evaluate(&self, _: &ShellGame, _: &ShellState) -> Score {
        0
    }
}

impl HiddenInfoEvaluator<ShellGame> for ShellEvaluator {
    fn forget(
        &self,
        _: &ShellGame,
        view: &ShellView,
        viewer: PlayerId,
        recall: Recall,
    ) -> ShellView {
        if recall == Recall::Last(0) && viewer == PlayerId::FIRST {
            ShellView {
                coin: None,
                shown: false,
                ..view.clone()
            }
        } else {
            view.clone()
        }
    }
}

// ---------------------------------------------------------------------------------------
// Three-player take-away: more than two seats for the paranoid search
// ---------------------------------------------------------------------------------------

/// Take-away for `players` seats: each turn the player to move takes one or two stones,
/// and whoever takes the last stone wins. Taking exactly one stone from an even pile earns
/// another turn, so the same player sometimes moves twice.
pub struct TakeAway {
    /// The number of seats.
    pub players: u8,
}

/// A take-away position.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct Pile {
    /// Stones left.
    pub stones: u8,
    /// The seat to move.
    pub turn: u8,
    /// The seat that took the last stone.
    pub winner: Option<u8>,
}

impl Game for TakeAway {
    type Rules = u8;
    type State = Pile;
    type Move = u8;

    fn new(players: u8) -> Result<Self, RulesError> {
        Ok(TakeAway { players })
    }

    fn rules(&self) -> &u8 {
        &self.players
    }

    fn player_count(&self) -> u8 {
        self.players
    }

    fn initial_state(&self) -> Pile {
        Pile {
            stones: 10,
            turn: 0,
            winner: None,
        }
    }

    fn current_player(&self, state: &Pile) -> PlayerId {
        PlayerId::new(state.turn)
    }

    fn generate_moves(&self, state: &Pile, out: &mut Vec<u8>) {
        if state.winner.is_none() {
            out.extend((1..=2).filter(|&n| n <= state.stones));
        }
    }

    fn apply(&self, state: &Pile, mv: &u8) -> Pile {
        let stones = state.stones.saturating_sub(*mv);
        let again = *mv == 1 && state.stones.is_multiple_of(2);
        Pile {
            stones,
            turn: if again || stones == 0 {
                state.turn
            } else {
                (state.turn + 1) % self.players
            },
            winner: (stones == 0).then_some(state.turn),
        }
    }

    fn outcome(&self, state: &Pile) -> Option<Outcome> {
        state.winner.map(|w| Outcome::Win(PlayerId::new(w)))
    }

    fn state_hash(&self, state: &Pile) -> StateHash {
        let mut hasher = StableHasher::new();
        hasher.write_bytes(&[state.stones, state.turn, state.winner.unwrap_or(u8::MAX)]);
        hasher.finish()
    }
}

/// Whether `root` can force a win from `state` when every other seat plays against it (the
/// paranoid value), by plain recursion.
pub fn paranoid_wins(game: &TakeAway, state: &Pile, root: u8) -> bool {
    if let Some(winner) = state.winner {
        return winner == root;
    }
    let children = game
        .legal_moves(state)
        .into_iter()
        .map(|mv| paranoid_wins(game, &game.apply(state, &mv), root));
    if state.turn == root {
        children.into_iter().any(|w| w)
    } else {
        children.into_iter().all(|w| w)
    }
}

/// Scores take-away so that seat 0 likes big piles ([`Evaluator::evaluate_for`]), while
/// [`Evaluator::evaluate`] says every seat to move likes them: a search that negated it for
/// the root's opponents, as a two-player search does, would think the root likes small ones.
#[derive(Clone)]
pub struct PileEvaluator;

impl Evaluator<TakeAway> for PileEvaluator {
    fn evaluate(&self, _: &TakeAway, state: &Pile) -> Score {
        10 * Score::from(state.stones)
    }

    fn evaluate_for(&self, _: &TakeAway, state: &Pile, player: PlayerId) -> Score {
        if player == PlayerId::FIRST {
            10 * Score::from(state.stones)
        } else {
            -10 * Score::from(state.stones)
        }
    }
}
