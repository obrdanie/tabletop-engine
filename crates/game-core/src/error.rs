//! Error types shared by every game.

use thiserror::Error;

/// A `Rules` value could not be turned into a playable game.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
#[error("invalid rules: {reason}")]
pub struct RulesError {
    /// A human-readable explanation of what is wrong with the rules.
    pub reason: String,
}

impl RulesError {
    /// Creates a rules error with the given explanation.
    #[must_use]
    pub fn new(reason: impl Into<String>) -> Self {
        RulesError {
            reason: reason.into(),
        }
    }
}

/// A move was rejected by the rules.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Error)]
#[non_exhaustive]
pub enum MoveError {
    /// The game has already ended, so no move can be played.
    #[error("the game is already over")]
    GameOver,
    /// The move is not among the legal moves of the position.
    #[error("illegal move")]
    Illegal,
}

/// A [`GameRecord`](crate::GameRecord) operation failed.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
#[non_exhaustive]
pub enum RecordError {
    /// The game passed in was built from different rules than the record.
    #[error("the game's rules do not match the record's rules")]
    RulesMismatch,
    /// A move index past the end of the record was requested.
    #[error("move index {index} is out of range (record has {len} moves)")]
    IndexOutOfRange {
        /// The requested index.
        index: usize,
        /// The number of moves in the record.
        len: usize,
    },
    /// A move in the record (or a move being added) is not legal in its position.
    #[error("move {index} is not legal: {source}")]
    IllegalMove {
        /// The zero-based index of the offending move.
        index: usize,
        /// Why the move was rejected.
        source: MoveError,
    },
}

/// A [`PlayerController`](crate::PlayerController) could not produce a move.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
#[non_exhaustive]
pub enum ControllerError {
    /// A remote peer went away.
    #[error("disconnected: {0}")]
    Disconnected(String),
    /// The controller failed internally (for example an AI worker thread died).
    #[error("controller failed: {0}")]
    Internal(String),
}
