//! [`GameRecord`]: a saved game with undo, redo and replay.

use serde::{Deserialize, Serialize};

use crate::{Game, RecordError};

/// A complete game: its rules, its starting position and the moves played.
///
/// The record stores moves, not positions. Every state it hands out is rebuilt by replaying
/// from the initial state through [`Game::try_apply`], so a tampered save file or a desynced
/// peer can never produce an illegal position.
///
/// Undo and redo only move a cursor: moves after the cursor are kept for redo until a new move
/// is pushed.
///
/// # Example
///
/// `Nim` is the small game of the [front page](crate#example).
///
/// ```
/// # mod nim { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/doc/nim.rs")); }
/// # use nim::{Nim, NimRules};
/// use tabletop_core::{Game, GameRecord};
///
/// let nim = Nim::new(NimRules { sticks: 9 })?;
/// let mut record = GameRecord::new(&nim);
/// record.push(&nim, 3)?;
/// record.push(&nim, 2)?;
/// assert_eq!(record.current_state(&nim)?.sticks, 4);
///
/// // An illegal move is an error and changes nothing.
/// assert!(record.push(&nim, 7).is_err());
///
/// record.undo();
/// assert_eq!(record.played(), [3]);
/// assert_eq!(record.moves(), [3, 2]); // the 2 can still be redone
///
/// // Save it in any format `serde` has. A loaded record is checked when it is replayed.
/// let json = serde_json::to_string(&record)?;
/// let loaded: GameRecord<Nim> = serde_json::from_str(&json)?;
/// assert_eq!(loaded.replay(&nim)?.len(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
pub struct GameRecord<G: Game> {
    rules: G::Rules,
    initial: G::State,
    moves: Vec<G::Move>,
    cursor: usize,
}

impl<G: Game> GameRecord<G> {
    /// Starts an empty record from the game's rules and standard starting position.
    #[must_use]
    pub fn new(game: &G) -> Self {
        Self::from_position(game.rules().clone(), game.initial_state())
    }

    /// Starts an empty record from a custom starting position (a puzzle or a setup).
    #[must_use]
    pub fn from_position(rules: G::Rules, initial: G::State) -> Self {
        GameRecord {
            rules,
            initial,
            moves: Vec::new(),
            cursor: 0,
        }
    }

    /// The rules the game is played with.
    #[must_use]
    pub fn rules(&self) -> &G::Rules {
        &self.rules
    }

    /// The starting position.
    #[must_use]
    pub fn initial_state(&self) -> &G::State {
        &self.initial
    }

    /// Every recorded move, including moves after the cursor that can be redone.
    #[must_use]
    pub fn moves(&self) -> &[G::Move] {
        &self.moves
    }

    /// The moves currently played (before the cursor).
    #[must_use]
    pub fn played(&self) -> &[G::Move] {
        self.moves.get(..self.cursor).unwrap_or(&self.moves)
    }

    /// How many moves are currently played.
    #[must_use]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// The total number of recorded moves.
    #[must_use]
    pub fn len(&self) -> usize {
        self.moves.len()
    }

    /// Whether no move has been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }

    /// Whether a move can be undone.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        self.cursor > 0
    }

    /// Whether an undone move can be redone.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        self.cursor < self.moves.len()
    }

    /// Steps back one move. Returns `false` if there was nothing to undo.
    pub fn undo(&mut self) -> bool {
        let can = self.can_undo();
        if can {
            self.cursor -= 1;
        }
        can
    }

    /// Steps forward one undone move. Returns `false` if there was nothing to redo.
    pub fn redo(&mut self) -> bool {
        let can = self.can_redo();
        if can {
            self.cursor += 1;
        }
        can
    }

    /// Moves the cursor so that exactly `index` moves are played.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError::IndexOutOfRange`] if `index` is greater than [`len`](Self::len).
    pub fn seek(&mut self, index: usize) -> Result<(), RecordError> {
        self.check_index(index)?;
        self.cursor = index;
        Ok(())
    }

    /// The position after the first `index` moves, replayed and validated from the start.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError::RulesMismatch`] if `game` has different rules,
    /// [`RecordError::IndexOutOfRange`] if `index` is past the end, or
    /// [`RecordError::IllegalMove`] if a recorded move is illegal.
    pub fn state_at(&self, game: &G, index: usize) -> Result<G::State, RecordError> {
        self.check_rules(game)?;
        self.check_index(index)?;
        let mut state = self.initial.clone();
        for (i, mv) in self.moves.iter().take(index).enumerate() {
            state = game
                .try_apply(&state, mv)
                .map_err(|source| RecordError::IllegalMove { index: i, source })?;
        }
        Ok(state)
    }

    /// The position at the cursor.
    ///
    /// # Errors
    ///
    /// See [`state_at`](Self::state_at).
    pub fn current_state(&self, game: &G) -> Result<G::State, RecordError> {
        self.state_at(game, self.cursor)
    }

    /// Every position of the recorded game, from the initial state to the last move.
    ///
    /// # Errors
    ///
    /// See [`state_at`](Self::state_at).
    pub fn replay(&self, game: &G) -> Result<Vec<G::State>, RecordError> {
        self.check_rules(game)?;
        let mut states = Vec::with_capacity(self.moves.len() + 1);
        let mut state = self.initial.clone();
        for (i, mv) in self.moves.iter().enumerate() {
            let next = game
                .try_apply(&state, mv)
                .map_err(|source| RecordError::IllegalMove { index: i, source })?;
            states.push(std::mem::replace(&mut state, next));
        }
        states.push(state);
        Ok(states)
    }

    /// Plays `mv` at the cursor after checking it is legal. Moves that could be redone are
    /// discarded. Returns the new position.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError::IllegalMove`] if `mv` (or an earlier recorded move) is illegal,
    /// or [`RecordError::RulesMismatch`] if `game` has different rules. The record is unchanged
    /// on error.
    pub fn push(&mut self, game: &G, mv: G::Move) -> Result<G::State, RecordError> {
        let state = self.current_state(game)?;
        let next = game
            .try_apply(&state, &mv)
            .map_err(|source| RecordError::IllegalMove {
                index: self.cursor,
                source,
            })?;
        self.moves.truncate(self.cursor);
        self.moves.push(mv);
        self.cursor += 1;
        Ok(next)
    }

    fn check_rules(&self, game: &G) -> Result<(), RecordError> {
        if game.rules() == &self.rules {
            Ok(())
        } else {
            Err(RecordError::RulesMismatch)
        }
    }

    fn check_index(&self, index: usize) -> Result<(), RecordError> {
        if index <= self.moves.len() {
            Ok(())
        } else {
            Err(RecordError::IndexOutOfRange {
                index,
                len: self.moves.len(),
            })
        }
    }
}

// Implemented by hand: `#[derive]` would wrongly require `G` itself to be `Clone`, `Debug`, ...

impl<G: Game> Clone for GameRecord<G> {
    fn clone(&self) -> Self {
        GameRecord {
            rules: self.rules.clone(),
            initial: self.initial.clone(),
            moves: self.moves.clone(),
            cursor: self.cursor,
        }
    }
}

impl<G: Game> PartialEq for GameRecord<G> {
    fn eq(&self, other: &Self) -> bool {
        self.rules == other.rules
            && self.initial == other.initial
            && self.moves == other.moves
            && self.cursor == other.cursor
    }
}

impl<G: Game> Eq for GameRecord<G> {}

impl<G: Game> std::fmt::Debug for GameRecord<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GameRecord")
            .field("rules", &self.rules)
            .field("initial", &self.initial)
            .field("moves", &self.moves)
            .field("cursor", &self.cursor)
            .finish()
    }
}
