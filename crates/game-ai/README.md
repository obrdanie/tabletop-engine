# tabletop-ai

A computer opponent for any turn-based game written with
[`tabletop-core`](https://github.com/obrdanie/tabletop-engine/tree/main/crates/game-core), card games with hidden hands included.

You say how good a position looks. The crate does the rest: a classical search (alpha-beta, not
machine learning) on a background thread, opponents of any strength, and computer players that sit down
in a `GameSession`.

## Example

The game is the one of the `tabletop-core` front page: take one, two or three sticks, and whoever takes the
last one wins. It needs `tabletop-core` and `serde` (with its `derive` feature) beside this crate.

```rust
use std::sync::Arc;
use std::time::Duration;

use tabletop_ai::{AiPlayer, AiProfile, Evaluator, Score};
use tabletop_core::{Game, GameSession, Outcome, PlayerId, RulesError, Seat, StableHasher, StateHash};
use serde::{Deserialize, Serialize};

/// Take one, two or three sticks from the pile. Whoever takes the last one wins.
struct Nim {
    rules: NimRules,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
struct NimRules {
    sticks: u8,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
struct Pile {
    sticks: u8,
    to_move: PlayerId,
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

/// How good a pile is for the player to move.
#[derive(Clone)]
struct NimEvaluator;

impl Evaluator<Nim> for NimEvaluator {
    fn evaluate(&self, _game: &Nim, pile: &Pile) -> Score {
        // With a multiple of four sticks left, the other player has the better of it.
        if pile.sticks % 4 == 0 { -100 } else { 100 }
    }
}

fn computer(nim: &Arc<Nim>, profile: AiProfile) -> Seat<Nim> {
    let player = AiPlayer::with_profile(Arc::clone(nim), NimEvaluator, &profile, None);
    Seat::Ai(Box::new(player))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let nim = Arc::new(Nim::new(NimRules { sticks: 10 })?);
    let strong = AiProfile {
        time_ms: 200,
        ..AiProfile::FULL_STRENGTH
    };
    let careless = AiProfile {
        mistake_chance: 0.5,
        mistake_top_n: 3,
        mistake_margin: 1_000,
        ..strong
    };
    let seats = vec![computer(&nim, strong), computer(&nim, careless)];
    let mut session = GameSession::new(nim, seats);

    while !session.is_over() {
        session.update(); // never waits: the search runs on its own thread
        std::thread::sleep(Duration::from_millis(1));
    }

    // Ten sticks are a win for whoever starts and makes no mistake.
    assert_eq!(session.outcome(), Some(Outcome::Win(PlayerId::FIRST)));
    Ok(())
}
```

The `examples` folder has three complete programs, each a single file with comments:

| Example | Shows |
|---|---|
| `tic_tac_toe` | A game in the terminal against the computer |
| `hidden_cards` | A card game against a computer that does not look at your cards |
| `remote_tic_tac_toe` | Two terminals playing over TCP, without a network crate |

## What is in it

- **`Evaluator`**: your judgement of a position. Only `evaluate` is required. The other methods turn on
  more of the search for games that suit it, such as looking further during an exchange of pieces.
- **`AiPlayer`**: a finished computer player. It also answers draw offers.
- **`AiProfile`**: how strong the opponent is and in what style it plays. A weaker opponent picks a move
  that is nearly as good as the best, so it makes mistakes a person might make and not random moves.
- **`HiddenAiPlayer`**: a computer player for card games. It is given only what its seat may know, deals
  the unseen cards at random many times, and plays what does best on average.
- **`Searcher`** and **`DeterminizedSearcher`**: the two searches by themselves, for analysis or tests.

## Limits

- The engine makes a new state for every move, which is simple but slower than undoing moves in place.
  This is not an engine for top-strength chess.
- The search uses one thread. There is no Monte Carlo tree search and no machine learning.
- With more than two players, the search assumes that everyone else plays against it.
- In a card game the computer assumes, within each deal it tries, that all cards are open. It therefore
  does not bluff, and does not play a card just to find something out.
- This is a hobby project, and the API will change before 1.0.
