# tabletop-engine

**Write the rules of a board or card game. Get the rest of the game for free.**

[![CI](https://github.com/obrdanie/tabletop-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/obrdanie/tabletop-engine/actions/workflows/ci.yml)
![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange)
![Unsafe code: forbidden](https://img.shields.io/badge/unsafe-forbidden-brightgreen)
[![Licence: MIT or Apache-2.0](https://img.shields.io/badge/licence-MIT%20or%20Apache--2.0-blue)](#licence)

A Rust engine for turn-based games. You describe the rules once, and it gives you checked moves, undo,
saved games, computer opponents, and card games where the computer can't see your hand. It draws
nothing, so it fits behind any window, terminal or server.

**Bring your own game.** The engine knows no game by itself: anything played in turns can be written for it,
from a pile of sticks to chess. The desktop application it comes from plays chess, shogi, checkers,
connect four, tic-tac-toe, Go Fish and Crazy Eights, all through the same `Game` trait you would use. Those
games are not included here, but three small [examples](crates/game-ai/examples) are.

[See it play](#see-it-play) · [What you get](#what-you-get) · [How it fits together](#how-it-fits-together) ·
[What you can build](#what-you-can-build) · [Start your own game](#start-your-own-game) ·
[Game guide](GAME_GUIDE.md) · [Limits](#what-it-is-not)

## See it play

Here is the end of a small card game against the computer, two tricks each. The higher card wins:

```text
The computer leads 11.
Your cards: [12]
You play: 12
11, then 12. You take the trick: 3 to 2.

You win.
Put aside were [6, 8, 13].
```

The computer never knew you held the 12. It is given only what its own seat may know, so it deals the
unseen cards at random many times and plays what does best on average.

Try it yourself, with Rust 1.88 or newer:

```sh
git clone https://github.com/obrdanie/tabletop-engine
cd tabletop-engine
cargo run --release --example hidden_cards     # the card game above
cargo run --release --example tic_tac_toe      # you against the computer
```

<details>
<summary>There is also a game between two terminals over TCP</summary>

Start each side in its own terminal:

```sh
cargo run --example remote_tic_tac_toe -- host 127.0.0.1:7878
cargo run --example remote_tic_tac_toe -- join 127.0.0.1:7878
```

</details>

Each [example](crates/game-ai/examples) is a single commented file, meant to be copied from.

## What you get

| You write | You get |
|---|---|
| **The rules**: the starting position, the legal moves, what a move does, who has won | Checked moves, undo and redo, resigning, draw offers, and saved games that are checked again when loaded |
| **A judgement**: how good a position looks to the player to move | A computer opponent that thinks in the background, with adjustable strength and style |
| **What each player may see** (card games only) | A computer opponent that plays without looking at your cards |

Some choices behind it:

- **The same rules run everywhere.** They use no clock, no input or output, and no randomness without a
  seed. The code behind your screen is also the code in the search and at both ends of a network game.
- **Any seat can hold anyone.** A person, the computer and a player elsewhere are all the same to a
  session, and every move is checked, whoever makes it.
- **Weaker opponents play like weaker players.** They choose moves that are nearly as good as the best,
  not random ones.
- **It never blocks your program.** Call `session.update()` once per frame while the computer thinks on
  its own thread.

## How it fits together

```mermaid
flowchart LR
    rules["Your rules<br/>(Game)"] --> session
    person["A person"] --> session
    judge["Your judgement<br/>(Evaluator)"] --> ai["The computer<br/>(AiPlayer)"]
    ai --> session
    remote["A player elsewhere"] --> session
    session["GameSession<br/>asks, checks, applies"] --> events["Events for<br/>your screen"]
    session --> record["GameRecord<br/>save, undo, replay"]
```

There are two crates. Use the first alone if you don't need a computer opponent.

| Crate | What it does |
|---|---|
| [`tabletop-core`](crates/game-core) | The `Game` trait, game sessions, saved games, hidden information |
| [`tabletop-ai`](crates/game-ai) | Computer opponents for any `Game` |

## What you can build

| Kind of game | How well it fits |
|---|---|
| Board games for two | Very well. This is what the search is made for. |
| Card games with hidden hands | Well. The computer plays fair, but it does not bluff. |
| Variants and house rules | Well. They are settings in your rules, not other code. |
| Three or more players | They work, but the computer assumes that everyone plays against it. |
| Dice and other chance | They work from a seed in the rules. The search has no special handling for chance, so hide coming rolls from the computer as you would hide cards. |
| Everybody moves at once, or real time | Not a good fit. The engine takes one turn at a time. |

You bring the rules, the screen and, for a computer opponent, a judgement of positions. A simple judgement is
enough to start with; in a complex game, a better one makes a stronger opponent.

## Start your own game

Let's make a complete small game. Players take one, two or three sticks from a pile in turn, and whoever
takes the last one wins. It is one file, and you can play it after step 3.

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

A game has three types of its own:

- the **rules**: what can differ from one game to the next
- the **state**: a position, with everything the rules need to know
- the **move**: one whole turn

Replace `src/main.rs` with this:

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

`cargo run` now plays a game for two:

```text
21 sticks. Player 1, take: 3
Player 1 takes 3.
18 sticks. Player 2, take: 9
Take one, two or three.
18 sticks. Player 2, take: 2
Player 2 takes 2.
```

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

That is a finished game. You start with 21 sticks, so you can win, but only without a mistake.

### 5. Make it beatable

For an opponent that slips now and then, add these fields to the profile, above `..`:

| Field | Value | Meaning |
|---|---|---|
| `max_depth` | `2` | Look only two moves ahead |
| `mistake_chance` | `0.4` | Consider a weaker move on 40% of turns |
| `mistake_top_n` | `3` | Choose among the three best moves |
| `mistake_margin` | `300` | Accept a move that looks up to 300 points worse |

The depth matters here. A pile of 21 is small enough to search to the end, and a move the computer knows
to lose is never within the margin.

### Where to go next

[GAME_GUIDE.md](GAME_GUIDE.md) covers larger games, cards, better judgement, tests, more than two players,
drawing a board and playing over a network.

## What it is not

- **Not a base for top-strength chess.** Every move makes a new state, which is simple but slower than
  undoing moves in place, and the search uses one thread.
- **Not machine learning**, and not Monte Carlo tree search. It is a classical alpha-beta search.
- **Not a network library.** It has what a network game needs and leaves the connection to you. If every
  computer holds the whole state, as in the simplest design, a modified program can see hidden cards.
- **Not stable yet.** The API will change before 1.0.

## About this repository

This is a hobby project, without promised support or a schedule. **Bug reports are welcome.**

The engine is developed in another repository, together with the application that uses it, and is copied
here now and then. So this one changes in occasional large steps, and an accepted change is made there
first and arrives here with the next copy.

## Licence

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), whichever you prefer.
