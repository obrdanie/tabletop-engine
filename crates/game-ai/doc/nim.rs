// The game of the front page (README.md), included by the doc examples of this crate so that each
// one shows only what it is about. `tabletop-core` has a copy, because a package holds its own files
// only.

use tabletop_core::{Game, Outcome, PlayerId, RulesError, StableHasher, StateHash};
use serde::{Deserialize, Serialize};

/// Take one, two or three sticks from the pile. Whoever takes the last one wins.
pub struct Nim {
    rules: NimRules,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct NimRules {
    pub sticks: u8,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct Pile {
    pub sticks: u8,
    pub to_move: PlayerId,
}

impl Game for Nim {
    type Rules = NimRules;
    type State = Pile;
    type Move = u8;

    fn new(rules: NimRules) -> Result<Self, RulesError> {
        if rules.sticks == 0 {
            return Err(RulesError::new("the pile is empty"));
        }
        Ok(Nim { rules })
    }

    fn rules(&self) -> &NimRules {
        &self.rules
    }

    fn initial_state(&self) -> Pile {
        Pile {
            sticks: self.rules.sticks,
            to_move: PlayerId::FIRST,
        }
    }

    fn current_player(&self, pile: &Pile) -> PlayerId {
        pile.to_move
    }

    fn generate_moves(&self, pile: &Pile, out: &mut Vec<u8>) {
        out.extend(1..=pile.sticks.min(3));
    }

    fn apply(&self, pile: &Pile, take: &u8) -> Pile {
        Pile {
            sticks: pile.sticks.saturating_sub(*take),
            to_move: pile.to_move.next(2),
        }
    }

    fn outcome(&self, pile: &Pile) -> Option<Outcome> {
        // The pile is empty, so the player before took the last stick.
        (pile.sticks == 0).then(|| Outcome::Win(pile.to_move.next(2)))
    }

    fn state_hash(&self, pile: &Pile) -> StateHash {
        let mut hasher = StableHasher::new();
        hasher.write_u8(pile.sticks);
        hasher.write_u8(pile.to_move.index());
        hasher.finish()
    }
}
