#![doc = include_str!("../README.md")]
//!
//! # Where to look
//!
//! - [`Game`]: the rules of a game, built from a `Rules` value. Pure, deterministic, I/O-free.
//! - `GridGame`: the board view a renderer and input layer use (squares, pieces, move paths,
//!   input matching and player choices). Only with the `grid` feature, which is off by default.
//! - [`HiddenInfo`]: optional per-seat views and determinization for games with hidden
//!   information (card hands).
//! - [`RuleOptions`]: optional rule switches a game offers before it starts, as data.
//! - [`PlayerId`] and [`Outcome`]: who plays and how the game ended, including wins shared by
//!   some players.
//! - [`StateHash`], [`ZobristTable`], [`StableHasher`], [`SplitMix64`]: hashing that is identical
//!   on every machine and in every run, for transposition tables and desync detection.
//! - [`GameRecord`]: rules, initial state and moves, with undo, redo and replay.
//! - [`PlayerController`]: the non-blocking interface every seat (human, AI, remote) implements.
//! - [`GameSession`]: one game in progress: a [`Seat`] per player, every move validated, undo,
//!   resignation and draw offers, reported as [`SessionEvent`]s.

mod controller;
mod error;
mod game;
#[cfg(feature = "grid")]
mod grid;
mod hash;
mod hidden;
mod options;
mod outcome;
mod player;
mod record;
mod session;

#[cfg(test)]
mod hidden_info_tests;
#[cfg(test)]
mod tictactoe_tests;

pub use controller::{ControllerPoll, PlayerController};
pub use error::{ControllerError, MoveError, RecordError, RulesError};
pub use game::{Game, GameData};
#[cfg(feature = "grid")]
pub use grid::{
    BoardAlert, BoardSize, ChoiceOption, GridGame, InputMatch, InputStatus, MoveChoice, MovePath,
    PieceFlags, PieceKind, PieceView, Square, algebraic_name, match_input,
};
pub use hash::{SplitMix64, StableHasher, StateHash, ZobristTable};
pub use hidden::HiddenInfo;
pub use options::{OptionValue, OptionValues, RuleOption, RuleOptions};
pub use outcome::{DrawReason, Outcome};
pub use player::PlayerId;
pub use record::GameRecord;
pub use session::{
    AiSeat, DrawOffer, Ending, GameResult, GameSession, HumanController, Seat, SessionEvent,
};
