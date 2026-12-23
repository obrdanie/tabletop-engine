# tabletop-engine

An engine for turn-based board and card games, in Rust. Write the rules of a game once, and get checked
moves, undo, saved games, computer opponents and card games with hidden hands. It has no graphics: you
bring the window or the terminal.

| Crate | What it does |
|---|---|
| [`tabletop-core`](crates/game-core) | The `Game` trait, game sessions, saved games, hidden information |
| [`tabletop-ai`](crates/game-ai) | Computer opponents of any strength, for any `Game` |

The engine comes out of a desktop application that plays chess, shogi, checkers, connect four,
tic-tac-toe, Go Fish and Crazy Eights with it, all through the same `Game` trait.

What may be of interest:

- **Rules are plain functions**: no clock, no randomness without a seed, no input or output. The same
  code runs on the screen, in the search and on both sides of a network game.
- **Every seat is the same to a session**, whether a person, the computer or a player elsewhere sits in
  it, and every move is checked, whoever makes it.
- **The computer does not cheat at cards.** It is given only what its seat may know, deals the unseen
  cards at random many times, and plays what does best on average.
- **Weaker opponents play like weaker players**: they choose moves that are nearly as good as the best,
  not random ones.

## See it work

```sh
cargo run --release --example tic_tac_toe      # you against the computer
cargo run --release --example hidden_cards     # a card game against a computer that plays fair
```

The third example is a game between two terminals over TCP. Start each in its own terminal:

```sh
cargo run --example remote_tic_tac_toe -- host 127.0.0.1:7878
cargo run --example remote_tic_tac_toe -- join 127.0.0.1:7878
```

Each [example](crates/game-ai/examples) is a single file with comments, meant to be copied from.

## Start your own game

We make a complete small game: a pile of sticks from which the players take one, two or three in turn.
Whoever takes the last one wins. You need Rust 1.88 or newer.

### 1. A new project

```sh
cargo new sticks
cd sticks
```

Add this to `Cargo.toml`:

```toml
[dependencies]
serde = { version = "1", features = ["derive"] }
tabletop-core = { git = "https://github.com/obrdanie/tabletop-engine" }
tabletop-ai = { git = "https://github.com/obrdanie/tabletop-engine" }
```

### 2. The rules

Replace `src/main.rs` with this. A game has three types of its own: the **rules** (what can differ from
one game to the next), the **state** (a position, with everything the rules need to know) and the
**move** (one whole turn).

```rust
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tabletop_core::{
    Game, GameSession, Outcome, PlayerId, RulesError, Seat, SessionEvent, StableHasher, StateHash,
};

struct Sticks {
    rules: SticksRules,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
struct SticksRules {
    sticks: u8,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
struct Pile {
    sticks: u8,
    to_move: PlayerId,
}

impl Game for Sticks {
    type Rules = SticksRules;
    type State = Pile;
    type Move = u8; // how many sticks to take

    fn new(rules: SticksRules) -> Result<Self, RulesError> {
        if rules.sticks == 0 {
            return Err(RulesError::new("the pile is empty"));
        }
        Ok(Sticks { rules })
    }

    fn rules(&self) -> &SticksRules {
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

    // Every legal move, and none once the game is over.
    fn generate_moves(&self, pile: &Pile, out: &mut Vec<u8>) {
        out.extend(1..=pile.sticks.min(3));
    }

    // The position after a move. The old one stays as it is.
    fn apply(&self, pile: &Pile, take: &u8) -> Pile {
        Pile {
            sticks: pile.sticks.saturating_sub(*take),
            to_move: pile.to_move.next(2),
        }
    }

    // `None` while the game goes on. An empty pile: the player before took the last stick.
    fn outcome(&self, pile: &Pile) -> Option<Outcome> {
        (pile.sticks == 0).then(|| Outcome::Win(pile.to_move.next(2)))
    }

    // Everything in the state goes in. The search uses it to recognise positions.
    fn state_hash(&self, pile: &Pile) -> StateHash {
        let mut hasher = StableHasher::new();
        hasher.write_u8(pile.sticks);
        hasher.write_u8(pile.to_move.index());
        hasher.finish()
    }
}
```

### 3. Two people at one keyboard

Add this below the rules. The session keeps the position, asks each seat for its move and checks it;
the program only reads the keyboard and prints what happened.

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let game = Arc::new(Sticks::new(SticksRules { sticks: 21 })?);
    let seats = vec![Seat::human(), Seat::human()];
    let mut session = GameSession::new(game, seats);

    while !session.is_over() {
        if session.accepts_human_input() {
            let pile = session.state();
            print!("{} sticks. {}, take: ", pile.sticks, pile.to_move);
            io::stdout().flush()?;
            let mut line = String::new();
            if io::stdin().lock().read_line(&mut line)? == 0 {
                return Ok(()); // the input has ended
            }
            if let Ok(take) = line.trim().parse() {
                session.submit_human_move(take);
            }
        }

        session.update(); // never waits
        std::thread::sleep(Duration::from_millis(10));

        for event in session.take_events() {
            match event {
                SessionEvent::MoveApplied { by, mv, .. } => println!("{by} takes {mv}."),
                SessionEvent::MoveRejected { .. } => println!("Take one, two or three."),
                SessionEvent::ControllerFailed { error, .. } => return Err(error.into()),
                _ => {}
            }
        }
    }

    if let Some(winner) = session.outcome().and_then(|outcome| outcome.winner()) {
        println!("{winner} wins.");
    }
    Ok(())
}
```

`cargo run` now plays a game for two.

### 4. Against the computer

The search needs one thing from you: how good a position looks to the player to move, on a scale where
100 is a clear advantage, such as a piece more. It finds wins and losses by itself. Add:

```rust
use tabletop_ai::{AiPlayer, AiProfile, Evaluator, Score};

#[derive(Clone)]
struct Judge;

impl Evaluator<Sticks> for Judge {
    fn evaluate(&self, _game: &Sticks, pile: &Pile) -> Score {
        // Whoever has to move with a multiple of four left is losing.
        if pile.sticks % 4 == 0 { -100 } else { 100 }
    }
}
```

and put the computer in the second seat, in place of the `let seats` line in `main`:

```rust
    let profile = AiProfile {
        time_ms: 500,
        ..AiProfile::FULL_STRENGTH
    };
    let computer = AiPlayer::with_profile(Arc::clone(&game), Judge, &profile, None);
    let seats = vec![Seat::human(), Seat::Ai(Box::new(computer))];
```

That is a finished game. You start with 21 sticks, so you can win, but only without a mistake. To get an
opponent that slips now and then, give the profile a `mistake_chance`, a `mistake_top_n` and a
`mistake_margin`.

[GAME_GUIDE.md](GAME_GUIDE.md) goes further: larger games, cards, better judgement, tests, more than two
players and playing over a network.

## What it is not

- **Not a base for top-strength chess.** Every move makes a new state, which is simple but slower than
  undoing moves in place, and the search uses one thread.
- **Not machine learning**, and not Monte Carlo tree search.
- **Not a network library.** It has what a network game needs (see the third example), and leaves the
  connection to you. If every computer holds the whole state, as in the simplest design, a modified
  program can see hidden cards.
- **Not at its best with three or more players**: the search then assumes that everyone else plays
  against it.
- **Not stable yet.** The API will change before 1.0.

## About this repository

It is a copy. The engine is developed together with the application that uses it, in another repository,
and is copied here now and then, so this one changes in occasional large steps. This is a hobby project
without promised support or a schedule. Bug reports are welcome. A change that is accepted is made in
the other repository first and arrives here with the next copy.

## Licence

`MIT OR Apache-2.0`, whichever you prefer.
