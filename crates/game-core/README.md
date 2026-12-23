# tabletop-core

The rules side of a turn-based game, without a screen: describe a board or card game once, and get
move checking, undo and redo, saved games, resigning, draw offers and seats for people, computers and
players elsewhere.

You implement one trait, `Game`: the starting position, the legal moves, and what a move does. A
`GameSession` runs it. The crate draws nothing, reads no clock and does no input or output, so the
same rules work in a window, in a terminal, in a test and on a server. The only dependencies are
`serde` and `thiserror`.

For a computer opponent, add [`tabletop-ai`](https://github.com/obrdanie/tabletop-engine/tree/main/crates/game-ai).

## Example

A whole game: take one, two or three sticks from a pile, and whoever takes the last one wins. It needs
`serde` with its `derive` feature beside this crate.

```rust
use std::sync::Arc;

use tabletop_core::{
    Game, GameSession, Outcome, PlayerId, RulesError, Seat, SessionEvent, StableHasher, StateHash,
};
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let nim = Arc::new(Nim::new(NimRules { sticks: 5 })?);
    let mut session = GameSession::new(nim, vec![Seat::human(), Seat::human()]);

    // Your program would ask the players. Four is more than the rules allow.
    for take in [3, 4, 2] {
        session.submit_human_move(take);
        session.update();
        for event in session.take_events() {
            match event {
                SessionEvent::MoveApplied { by, mv, .. } => println!("{by} takes {mv}."),
                SessionEvent::MoveRejected { by, error, .. } => println!("{by}: {error}."),
                SessionEvent::GameOver(result) => println!("{:?}", result.outcome),
                _ => {}
            }
        }
    }

    assert_eq!(session.outcome(), Some(Outcome::Win(PlayerId::SECOND)));
    Ok(())
}
```

## What is in it

- **`Game`**: the rules, built from a value of your own type, so variants are settings and not code.
- **`GameSession`**: one game in progress, with a seat per player. It checks every move, whoever makes
  it, and never blocks, so a program with a window can call it once per frame.
- **`PlayerController`**: what sits in a seat. People and computers are controllers, and so is a player
  at the other end of a connection.
- **`GameRecord`**: the rules, the starting position and the moves. It can be saved with `serde` and is
  checked again when it is replayed.
- **`HiddenInfo`** (optional): what each player may know, for card games.
- **`RuleOptions`** (optional): house rules described as data, for a menu to show.
- **`StateHash`** and its helpers: hashes and random numbers that are the same on every computer.
- **`GridGame`** (optional, with the `grid` feature): how a game on a rectangular board looks to a
  program that draws it and turns clicks into moves.

## Limits

- `Game::apply` returns a new state for every move. That is simple and hard to get wrong, but slower
  than changing a position and changing it back, so this is not the base for a top-strength chess
  program.
- There is no networking, only what it needs: controllers, checked moves, types that can be serialized,
  and stable hashes. In the simplest design every computer holds the whole state, and then a modified
  program can see hidden cards.
- A `Game` can say that a draw may be claimed, but `GameSession` has no way to claim it yet.
- Turns are taken one at a time. Games in which everybody moves at once do not fit well.
- This is a hobby project, and the API will change before 1.0.
