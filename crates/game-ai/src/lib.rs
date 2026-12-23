#![doc = include_str!("../README.md")]
//!
//! # Where to look
//!
//! - [`Evaluator`]: scores a position for the side to move, and optionally orders moves.
//! - [`Searcher`]: iterative-deepening negamax with alpha-beta pruning and a fixed-size
//!   transposition table keyed by the game's stable state hash. It stops at a depth limit or
//!   a time budget, whichever comes first, or when a shared flag is set, and always returns a
//!   legal move.
//! - [`SearchTask`]: a search on a background thread that can be stopped at any time.
//! - [`AiProfile`]: everything about how a computer opponent plays: search strength,
//!   deliberate [`Mistakes`] among nearly-best moves (never random moves), evaluation noise,
//!   contempt for draws, [`Opening`] variety and generic [`StyleAxes`] that each game's
//!   evaluator interprets through [`Evaluator::set_style`].
//! - [`AiController`]: the AI as a [`PlayerController`](tabletop_core::PlayerController).
//! - [`DeterminizedSearcher`] and [`DeterminizedController`]: the same search for games with
//!   hidden information ([`HiddenInfo`](tabletop_core::HiddenInfo)), by perfect-information
//!   Monte Carlo: the seat's view is sampled into full states, every move is scored in each
//!   and the best average is played. The true state is never searched. A profile's
//!   mistakes and noise also make it forget older public history ([`Recall`]).
//! - [`AiPlayer`] and [`HiddenAiPlayer`]: the two controllers as finished computer seats
//!   ([`AiSeat`](tabletop_core::AiSeat)) for a [`GameSession`](tabletop_core::GameSession); the first
//!   also judges draw offers.
//!
//! Scores are [`Score`] values from the side to move's point of view. Forced wins score
//! [`MATE`] minus their distance in plies, so faster wins and slower losses are preferred.
//! Games with more than two seats are searched paranoid: every other seat is assumed to play
//! against the searching one ([`Evaluator::evaluate_for`]).

mod controller;
mod determinized;
mod determinized_controller;
mod eval;
mod player;
mod profile;
mod search;
mod task;
mod tt;

#[cfg(test)]
mod test_game;

pub use controller::AiController;
pub use determinized::{
    DeterminizedConfig, DeterminizedResult, DeterminizedSearcher, HiddenInfoEvaluator, Recall,
};
pub use determinized_controller::DeterminizedController;
pub use eval::{Evaluator, MATE, MATE_BOUND, MAX_EVAL, Score, is_mate_score, mate_distance};
pub use player::{AiPlayer, HiddenAiPlayer};
pub use profile::{AiProfile, ProfileError, StyleAxes};
pub use search::{
    MAX_DEPTH, Mistakes, Opening, ScoredMoves, SearchConfig, SearchFeatures, SearchLimits,
    SearchResult, Searcher,
};
pub use task::{Finished, SearchTask, TaskPoll};
