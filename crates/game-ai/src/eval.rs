//! [`Evaluator`] and the score scale shared by every game.

use tabletop_core::{Game, PlayerId};

use crate::StyleAxes;

/// A search score from the point of view of the side to move: positive is good for it.
///
/// Evaluators should use a scale where one ordinary piece (such as a chess pawn) is
/// worth about 100, so that mistake margins, noise and contempt mean the same thing in every
/// game.
pub type Score = i32;

/// The score of a game won at the root. A win `n` plies from the root scores `MATE - n`, so
/// faster wins score higher and slower losses score higher (less negative).
pub const MATE: Score = 1_000_000;

/// Scores whose absolute value is above this are forced wins or losses.
pub const MATE_BOUND: Score = MATE - 1_000;

/// The largest absolute score an evaluator may return. Larger values are clamped so that a
/// heuristic score can never be mistaken for a forced win.
pub const MAX_EVAL: Score = MATE_BOUND - 1;

/// Larger than every real score: the initial alpha-beta window is `(-INFINITY, INFINITY)`.
pub(crate) const INFINITY: Score = MATE + 1;

/// Whether `score` is a forced win or loss found by the search.
#[must_use]
pub fn is_mate_score(score: Score) -> bool {
    score.abs() > MATE_BOUND && score.abs() <= MATE
}

/// The number of plies until the game ends, if `score` is a forced win or loss.
#[must_use]
pub fn mate_distance(score: Score) -> Option<u32> {
    is_mate_score(score).then(|| (MATE - score.abs()).unsigned_abs())
}

/// Scores positions of one game for the search.
///
/// An evaluator is only asked about positions that are not over: the search scores finished
/// games itself (wins, losses and draws). It must be deterministic and cheap, since it runs at
/// every leaf of the search tree.
///
/// # Example
///
/// `Nim` is the small game of the [front page](crate#example): take one, two or three sticks, and
/// whoever takes the last one wins.
///
/// ```
/// # mod nim { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/doc/nim.rs")); }
/// # use nim::{Nim, Pile};
/// use tabletop_ai::{Evaluator, Score};
///
/// struct NimEvaluator;
///
/// impl Evaluator<Nim> for NimEvaluator {
///     fn evaluate(&self, _game: &Nim, pile: &Pile) -> Score {
///         // Always from the side of the player to move: a multiple of four is bad for it.
///         if pile.sticks % 4 == 0 { -100 } else { 100 }
///     }
///
///     // Optional: look at the move that leaves a multiple of four first.
///     fn move_order_score(&self, _game: &Nim, pile: &Pile, take: &u8) -> Score {
///         if pile.sticks % 4 == *take { 1 } else { 0 }
///     }
/// }
/// ```
pub trait Evaluator<G: Game> {
    /// Scores `state` from the point of view of the player to move in it. Positive is good for
    /// that player. See [`Score`] for the recommended scale; values beyond [`MAX_EVAL`] are
    /// clamped.
    fn evaluate(&self, game: &G, state: &G::State) -> Score;

    /// Scores `state` from the point of view of `player`, who need not be the player to move.
    ///
    /// The search only asks this in games with more than two seats, where it plays the
    /// paranoid strategy: every other seat is assumed to play against the searching seat, and
    /// positions are scored from the searching seat's side. The default is
    /// right for two players, where one side's gain is the other's loss: [`evaluate`] as it
    /// stands for the player to move, negated for anyone else. A game with more seats
    /// overrides it, for example with the player's standing minus the best opponent's.
    ///
    /// [`evaluate`]: Evaluator::evaluate
    fn evaluate_for(&self, game: &G, state: &G::State, player: PlayerId) -> Score {
        let score = self.evaluate(game, state);
        if game.current_player(state) == player {
            score
        } else {
            score.saturating_neg()
        }
    }

    /// A move-ordering hint: moves with higher values are searched first (for example
    /// captures and promotions). Good ordering makes alpha-beta prune far more; it never
    /// changes which move is best. Every move scores 0 by default.
    fn move_order_score(&self, game: &G, state: &G::State, mv: &G::Move) -> Score {
        let _ = (game, state, mv);
        0
    }

    /// Whether the search runs a quiescence search at its horizon, using
    /// [`is_noisy`](Evaluator::is_noisy). Defaults to `false`: horizon positions are evaluated
    /// as they stand.
    fn uses_quiescence(&self) -> bool {
        false
    }

    /// Whether `mv` is noisy: a move after which the static evaluation cannot be trusted until
    /// the position settles, such as a capture or a promotion.
    ///
    /// When [`uses_quiescence`](Evaluator::uses_quiescence) is `true`, the search does not stop
    /// at its depth limit in the middle of an exchange: it keeps searching noisy moves only,
    /// and the side to move may instead "stand pat" on the static evaluation. It may not stand
    /// pat when every legal move is noisy (a compulsory capture) or the position is
    /// [forcing](Evaluator::is_forcing). Every move is quiet by default.
    fn is_noisy(&self, game: &G, state: &G::State, mv: &G::Move) -> bool {
        let _ = (game, state, mv);
        false
    }

    /// Whether the quiescence search may stand pat before it generates the moves, which saves
    /// most of the work in a game with many moves.
    ///
    /// Return `true` only if the side to move practically always has a quiet move when the
    /// position is not [forcing](Evaluator::is_forcing): the search then no longer notices
    /// that every move is noisy. It is wrong for a game with compulsory captures. Defaults to
    /// `false`.
    fn stands_pat_early(&self) -> bool {
        false
    }

    /// Whether the search looks less deeply at the moves it orders late (late-move
    /// reductions), and looks again at full depth only when one turns out better than
    /// expected.
    ///
    /// It suits games with many moves whose [ordering](Evaluator::move_order_score) is good.
    /// [Noisy](Evaluator::is_noisy) moves, answers to a [forcing](Evaluator::is_forcing)
    /// position and moves extended for reaching one are never reduced. A reduced search can overlook a quiet
    /// move that only pays off deeper, so scores at a given depth are no longer exact.
    /// Defaults to `false`.
    fn reduces_late_moves(&self) -> bool {
        false
    }

    /// Whether the side to move in `state` must answer a direct threat (in chess, a check).
    ///
    /// The search looks one ply deeper after a move that reaches a forcing position (an
    /// extension, limited to twice the iteration's depth), and the quiescence search answers
    /// a forcing position with every legal move instead of standing pat. Nothing is forcing by
    /// default.
    fn is_forcing(&self, game: &G, state: &G::State) -> bool {
        let _ = (game, state);
        false
    }

    /// The position after the side to move passes, for null-move pruning, or `None` when a
    /// pass must not be assumed harmless.
    ///
    /// Null-move pruning searches a pass with reduced depth: if the side to move is still
    /// winning after giving the opponent a free move, the full search is skipped. That is
    /// wrong in zugzwang, where every move makes things worse, so return `None` in positions
    /// where zugzwang is likely (chess endings with only kings and pawns), in forcing
    /// positions, and in every position of a game where passing has no meaning. The state is
    /// only searched, never played. The default, `None`, turns null-move pruning off.
    fn null_move(&self, game: &G, state: &G::State) -> Option<G::State> {
        let _ = (game, state);
        None
    }

    /// Adopts a playing style. Each game decides what the [`StyleAxes`] mean (for example,
    /// aggression could raise the weight of attacking terms). Called once, before the first
    /// search. A game that has no use for style keeps this default, which ignores it.
    fn set_style(&mut self, style: &StyleAxes) {
        let _ = style;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mate_scores() {
        assert!(is_mate_score(MATE - 3));
        assert!(is_mate_score(-(MATE - 3)));
        assert!(!is_mate_score(MAX_EVAL));
        assert!(!is_mate_score(INFINITY));
        assert_eq!(mate_distance(MATE - 3), Some(3));
        assert_eq!(mate_distance(-(MATE - 4)), Some(4));
        assert_eq!(mate_distance(250), None);
    }
}
