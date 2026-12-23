//! Game results.

use serde::{Deserialize, Serialize};

use crate::PlayerId;

/// How a finished game ended, as decided by the rules.
///
/// Resignation is not a rules outcome: a session turns a resigning controller into
/// `Win(opponent)` itself. The enum is `#[non_exhaustive]` so that results for games with
/// more than two players (for example a full ranking) can be added later.
///
/// Most callers need not match on the variants: [`winner`](Outcome::winner),
/// [`winners`](Outcome::winners), [`is_winner`](Outcome::is_winner) and
/// [`is_draw`](Outcome::is_draw) answer the usual questions for every variant.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Outcome {
    /// The given player won.
    Win(PlayerId),
    /// The game was drawn for the given reason.
    Draw(DrawReason),
    /// The listed players share the win and every other seat lost: three
    /// Go Fish players tied on books, two of four players tied on points.
    ///
    /// Build it with [`Outcome::shared`], which keeps the list canonical (at least two
    /// distinct seats, ascending), so equal results are equal values. A list naming every
    /// seat is allowed: everyone tied on score is a shared result, not a [`Draw`](Outcome::Draw),
    /// which means "drawn for a reason". Two-player games keep `Win` and `Draw`.
    ///
    /// A value from outside (a save file) may not be canonical; the helpers below still
    /// answer sensibly for it.
    Shared(Vec<PlayerId>),
}

impl Outcome {
    /// The result shared by `players`: sorted, without duplicates, [`Win`](Outcome::Win)
    /// for a single player and `None` for no player at all.
    #[must_use]
    pub fn shared(players: impl IntoIterator<Item = PlayerId>) -> Option<Outcome> {
        let mut players: Vec<PlayerId> = players.into_iter().collect();
        players.sort_unstable();
        players.dedup();
        match players.as_slice() {
            [] => None,
            [single] => Some(Outcome::Win(*single)),
            _ => Some(Outcome::Shared(players)),
        }
    }

    /// The sole winner: `Some` only for [`Win`](Outcome::Win). A shared win has no sole
    /// winner; see [`winners`](Outcome::winners).
    #[must_use]
    pub fn winner(&self) -> Option<PlayerId> {
        match self {
            Outcome::Win(player) => Some(*player),
            Outcome::Draw(_) | Outcome::Shared(_) => None,
        }
    }

    /// Everyone who won: the winner of a [`Win`](Outcome::Win), the list of a
    /// [`Shared`](Outcome::Shared) result, nobody for a [`Draw`](Outcome::Draw).
    #[must_use]
    pub fn winners(&self) -> &[PlayerId] {
        match self {
            Outcome::Win(player) => std::slice::from_ref(player),
            Outcome::Draw(_) => &[],
            Outcome::Shared(players) => players,
        }
    }

    /// Whether `player` won, alone or sharing the win.
    #[must_use]
    pub fn is_winner(&self, player: PlayerId) -> bool {
        self.winners().contains(&player)
    }

    /// Whether `player` lost: someone won and `player` is not among the winners.
    #[must_use]
    pub fn is_loser(&self, player: PlayerId) -> bool {
        !self.winners().is_empty() && !self.is_winner(player)
    }

    /// Whether the game was drawn for a reason. A shared win is not a draw.
    #[must_use]
    pub fn is_draw(&self) -> bool {
        matches!(self, Outcome::Draw(_))
    }
}

/// Why a game was drawn.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DrawReason {
    /// The player to move has no legal move but is not lost (chess stalemate).
    Stalemate,
    /// A position repeated often enough (chess threefold repetition).
    Repetition,
    /// Too many moves without progress (chess 50-move rule, checkers 40-move rule).
    NoProgress,
    /// Neither side can win with the material left.
    InsufficientMaterial,
    /// The board filled up with no winner (tic-tac-toe, connect-four).
    BoardFull,
    /// A hard move limit set by the rules was reached.
    MoveLimit,
    /// The players agreed to a draw.
    Agreement,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn winner_and_is_draw() {
        assert_eq!(
            Outcome::Win(PlayerId::SECOND).winner(),
            Some(PlayerId::SECOND)
        );
        assert!(!Outcome::Win(PlayerId::FIRST).is_draw());
        let draw = Outcome::Draw(DrawReason::BoardFull);
        assert_eq!(draw.winner(), None);
        assert!(draw.is_draw());
        assert!(draw.winners().is_empty());
        assert!(!draw.is_winner(PlayerId::FIRST));
        assert!(!draw.is_loser(PlayerId::FIRST));
    }

    #[test]
    fn a_win_has_one_winner_and_the_rest_lost() {
        let win = Outcome::Win(PlayerId::new(2));
        assert_eq!(win.winners(), &[PlayerId::new(2)]);
        assert!(win.is_winner(PlayerId::new(2)));
        assert!(win.is_loser(PlayerId::FIRST));
        assert!(!win.is_loser(PlayerId::new(2)));
    }

    #[test]
    fn shared_is_canonical() {
        let a = Outcome::shared([PlayerId::new(3), PlayerId::FIRST, PlayerId::new(3)]);
        let b = Outcome::shared([PlayerId::FIRST, PlayerId::new(3)]);
        assert_eq!(a, b);
        assert_eq!(
            a,
            Some(Outcome::Shared(vec![PlayerId::FIRST, PlayerId::new(3)]))
        );
        assert_eq!(
            Outcome::shared([PlayerId::SECOND, PlayerId::SECOND]),
            Some(Outcome::Win(PlayerId::SECOND))
        );
        assert_eq!(Outcome::shared([]), None);
    }

    #[test]
    fn a_shared_win_is_neither_a_sole_win_nor_a_draw() {
        let shared = Outcome::Shared(vec![PlayerId::FIRST, PlayerId::new(2)]);
        assert_eq!(shared.winner(), None);
        assert!(!shared.is_draw());
        assert_eq!(shared.winners(), &[PlayerId::FIRST, PlayerId::new(2)]);
        assert!(shared.is_winner(PlayerId::new(2)));
        assert!(!shared.is_winner(PlayerId::SECOND));
        assert!(shared.is_loser(PlayerId::SECOND));
        assert!(!shared.is_loser(PlayerId::FIRST));
    }

    #[test]
    fn a_non_canonical_shared_value_from_outside_is_still_answered() {
        let empty = Outcome::Shared(Vec::new());
        assert!(!empty.is_winner(PlayerId::FIRST));
        assert!(!empty.is_loser(PlayerId::FIRST));
        let messy = Outcome::Shared(vec![PlayerId::SECOND, PlayerId::SECOND]);
        assert!(messy.is_winner(PlayerId::SECOND));
        assert!(messy.is_loser(PlayerId::FIRST));
    }

    #[test]
    fn shared_survives_serde() {
        let shared = Outcome::Shared(vec![PlayerId::FIRST, PlayerId::SECOND]);
        let json = serde_json::to_string(&shared).expect("serializes");
        let back: Outcome = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back, shared);
    }
}
