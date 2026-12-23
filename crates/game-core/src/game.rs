//! The generic [`Game`] trait.

use std::fmt::Debug;
use std::hash::Hash;

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::{DrawReason, MoveError, Outcome, PlayerId, RulesError, StateHash};

/// The bounds shared by every type a game exchanges with the rest of the engine.
///
/// Values must be cloneable and comparable (records, undo, tests), printable (logs), serde
/// serializable (save files, netplay), and `Send + Sync + 'static` (AI worker threads, network
/// tasks). This trait is implemented automatically for every type that meets the bounds.
pub trait GameData:
    Clone + Eq + Debug + Serialize + DeserializeOwned + Send + Sync + 'static
{
}

impl<T> GameData for T where
    T: Clone + Eq + Debug + Serialize + DeserializeOwned + Send + Sync + 'static
{
}

/// The rules of a turn-based game.
///
/// A value of the implementing type is a game built from a [`Rules`](Game::Rules) value with
/// [`Game::new`]. Variants (International draughts, Chess960, board sizes) are therefore
/// configuration, not new code, and `new` is the place to validate the configuration and to
/// precompute tables (Zobrist keys, board geometry).
///
/// Every method must be deterministic and free of I/O: the same code runs in local play, in AI
/// search and on both netplay peers.
///
/// # Contract
///
/// - [`outcome`](Game::outcome) returns `None` exactly when the position has at least one legal
///   move. A forced pass is itself a move.
/// - [`apply`](Game::apply) is only required to be correct for legal moves. Callers that cannot
///   guarantee legality use [`try_apply`](Game::try_apply).
/// - Equal states have equal [`state_hash`](Game::state_hash) values.
/// - No method panics on a state the rules could never reach. States arrive from outside, in saved
///   games and from other computers, and nothing checks them before the game sees them.
///
/// # Example
///
/// The [front page](crate#example) implements a small game, `Nim`: take one, two or three sticks,
/// and whoever takes the last one wins. This is how any game is used:
///
/// ```
/// # mod nim { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/doc/nim.rs")); }
/// # use nim::{Nim, NimRules};
/// use tabletop_core::{Game, MoveError, Outcome, PlayerId};
///
/// let nim = Nim::new(NimRules { sticks: 5 })?;
/// let start = nim.initial_state();
/// assert_eq!(nim.current_player(&start), PlayerId::FIRST);
/// assert_eq!(nim.legal_moves(&start), [1, 2, 3]);
///
/// // Moves from outside go through `try_apply`, which checks them.
/// assert_eq!(nim.try_apply(&start, &4), Err(MoveError::Illegal));
///
/// let next = nim.try_apply(&start, &3)?;
/// assert_eq!(nim.outcome(&next), None);
/// let end = nim.try_apply(&next, &2)?;
/// assert_eq!(nim.outcome(&end), Some(Outcome::Win(PlayerId::SECOND)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait Game: Sized + Send + Sync + 'static {
    /// The configuration of a variant (board size, optional rules, starting layout).
    type Rules: GameData;
    /// A complete game position, including whose turn it is and any history the rules need
    /// (castling rights, repetition keys, move counters).
    type State: GameData + Hash;
    /// One complete turn. Compound turns (a checkers multi-jump, castling) are one move.
    type Move: GameData + Hash;

    /// Builds the game from its rules.
    ///
    /// # Errors
    ///
    /// Returns [`RulesError`] if the rules describe an impossible game.
    fn new(rules: Self::Rules) -> Result<Self, RulesError>;

    /// The rules this game was built from.
    fn rules(&self) -> &Self::Rules;

    /// How many seats the game has. Defaults to 2.
    fn player_count(&self) -> u8 {
        2
    }

    /// The starting position.
    fn initial_state(&self) -> Self::State;

    /// The player whose turn it is in `state`.
    fn current_player(&self, state: &Self::State) -> PlayerId;

    /// Appends every legal move of `state` to `out`. Nothing is appended once the game is over.
    ///
    /// Moves are written into a caller-provided buffer, and the buffer is not cleared, so that
    /// a search can reuse one `Vec` per ply and make no heap allocations at all while it runs.
    /// Callers that do not care use [`legal_moves`](Game::legal_moves).
    fn generate_moves(&self, state: &Self::State, out: &mut Vec<Self::Move>);

    /// Returns the position after `mv` is played in `state`. `state` is left unchanged.
    fn apply(&self, state: &Self::State, mv: &Self::Move) -> Self::State;

    /// The result of the game, or `None` while it is still in progress.
    fn outcome(&self, state: &Self::State) -> Option<Outcome>;

    /// A stable hash of `state`: identical on every machine and in every run.
    ///
    /// Build it with [`ZobristTable`](crate::ZobristTable) or
    /// [`StableHasher`](crate::StableHasher), never with `std::hash`.
    fn state_hash(&self, state: &Self::State) -> StateHash;

    /// A draw the player to move may claim in `state`, when the rules make it a claim rather
    /// than an automatic result (under FIDE rules, chess threefold repetition and the
    /// fifty-move rule). `None` while no claim is possible, and always `None` once the game is
    /// over.
    ///
    /// A claim is not a move. [`GameSession`](crate::GameSession) has no way to make one yet, so
    /// a program that offers claims checks with this method and then ends the game with
    /// [`agree_draw`](crate::GameSession::agree_draw). Games without claimable draws keep the
    /// default, which never offers one.
    fn claimable_draw(&self, state: &Self::State) -> Option<DrawReason> {
        let _ = state;
        None
    }

    /// Every legal move of `state`, in a new `Vec`.
    fn legal_moves(&self, state: &Self::State) -> Vec<Self::Move> {
        let mut moves = Vec::new();
        self.generate_moves(state, &mut moves);
        moves
    }

    /// Whether `mv` is legal in `state`. Games may override this with a faster check.
    fn is_legal(&self, state: &Self::State, mv: &Self::Move) -> bool {
        self.legal_moves(state).contains(mv)
    }

    /// Validates `mv` and applies it.
    ///
    /// This is the single place where moves from untrusted sources (human input, AI, remote
    /// peers, save files) enter a game.
    ///
    /// # Errors
    ///
    /// Returns [`MoveError::GameOver`] if the game has ended, or [`MoveError::Illegal`] if `mv`
    /// is not a legal move of `state`.
    fn try_apply(&self, state: &Self::State, mv: &Self::Move) -> Result<Self::State, MoveError> {
        if self.outcome(state).is_some() {
            return Err(MoveError::GameOver);
        }
        if !self.is_legal(state, mv) {
            return Err(MoveError::Illegal);
        }
        Ok(self.apply(state, mv))
    }
}
