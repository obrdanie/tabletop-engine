//! Player identities.

use serde::{Deserialize, Serialize};

/// Identifies one seat at the table.
///
/// Seats are numbered from 0 in turn order. A `u8` keeps the type `Copy` and tiny while
/// allowing up to 256 seats.
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, Serialize, Deserialize,
)]
pub struct PlayerId(u8);

impl PlayerId {
    /// The first seat (moves first in most games; "White" in chess, "Black" in checkers).
    pub const FIRST: PlayerId = PlayerId(0);
    /// The second seat.
    pub const SECOND: PlayerId = PlayerId(1);

    /// Creates a player id from a zero-based seat index.
    #[must_use]
    pub const fn new(index: u8) -> Self {
        PlayerId(index)
    }

    /// The zero-based seat index.
    #[must_use]
    pub const fn index(self) -> u8 {
        self.0
    }

    /// The next seat in turn order, wrapping around after `player_count` seats.
    ///
    /// A `player_count` of 0 is treated as 1.
    #[must_use]
    pub const fn next(self, player_count: u8) -> Self {
        let count = if player_count == 0 { 1 } else { player_count };
        PlayerId(((self.0 as u16 + 1) % count as u16) as u8)
    }
}

impl std::fmt::Display for PlayerId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Player {}", u16::from(self.0) + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_wraps_for_two_players() {
        assert_eq!(PlayerId::FIRST.next(2), PlayerId::SECOND);
        assert_eq!(PlayerId::SECOND.next(2), PlayerId::FIRST);
    }

    #[test]
    fn next_supports_more_players() {
        assert_eq!(PlayerId::new(2).next(4), PlayerId::new(3));
        assert_eq!(PlayerId::new(3).next(4), PlayerId::FIRST);
        assert_eq!(PlayerId::new(255).next(0), PlayerId::FIRST);
    }

    #[test]
    fn display_is_one_based() {
        assert_eq!(PlayerId::FIRST.to_string(), "Player 1");
    }
}
