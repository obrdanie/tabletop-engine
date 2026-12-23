//! A small card game in the terminal, against a computer that does not look at your cards.
//!
//! ```sh
//! cargo run --release --example hidden_cards
//! ```
//!
//! The deck is the numbers 1 to 13. You and the computer get five cards each and the other three
//! are put aside, unseen by both. One player leads a card, the other answers with a card, and the
//! higher card takes the trick and leads the next one. Whoever takes most of the five tricks wins.
//!
//! What this example adds to `tic_tac_toe.rs`:
//!
//! - **Chance**: the shuffle comes from a seed in the rules, so the rules stay deterministic and a
//!   saved game can be replayed.
//! - **Hidden information**: [`HiddenInfo::view`] says what one player may know, and
//!   [`HiddenInfo::determinize`] deals the cards that player cannot see at random.
//! - **A computer that plays fair**: [`HiddenAiPlayer`] gets the view of its own seat. It deals the
//!   unseen cards many times, searches every deal, and plays the card that does best on average.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tabletop_ai::{AiProfile, Evaluator, HiddenAiPlayer, HiddenInfoEvaluator, Score};
use tabletop_core::{
    Game, GameSession, HiddenInfo, Outcome, PlayerId, RulesError, Seat, SessionEvent, SplitMix64,
    StableHasher, StateHash,
};

const HIGHEST_CARD: u8 = 13;
const HAND_SIZE: usize = 5;

// ---------------------------------------------------------------------------------------------
// The rules
// ---------------------------------------------------------------------------------------------

struct Tricks {
    rules: TricksRules,
}

/// The seed decides the deal. Two games with the same seed are the same game.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
struct TricksRules {
    seed: u64,
}

/// The whole truth, which only the session (the referee) works with.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
struct Table {
    /// The cards in each hand, sorted.
    hands: [Vec<u8>; 2],
    /// The cards nobody sees, sorted.
    aside: Vec<u8>,
    /// Everything players can see.
    open: Open,
}

/// The public part of the table.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
struct Open {
    to_move: PlayerId,
    /// The card led to the trick being played.
    led: Option<u8>,
    /// Every card played so far, the one in `led` included, in order.
    played: Vec<u8>,
    /// How many tricks each player took.
    tricks: [u8; 2],
}

fn seat(player: PlayerId) -> usize {
    usize::from(player.index())
}

/// Shuffles with the engine's own generator (Fisher-Yates). The `rand` crate may give other
/// numbers in its next version, which would change the deal of every saved game.
fn shuffle(cards: &mut [u8], rng: &mut SplitMix64) {
    for last in (1..cards.len()).rev() {
        let pick = rng.next_u64() % (last as u64 + 1);
        cards.swap(last, pick as usize);
    }
}

impl Game for Tricks {
    type Rules = TricksRules;
    type State = Table;
    /// The card to play.
    type Move = u8;

    fn new(rules: TricksRules) -> Result<Self, RulesError> {
        Ok(Tricks { rules })
    }

    fn rules(&self) -> &TricksRules {
        &self.rules
    }

    fn initial_state(&self) -> Table {
        let mut deck: Vec<u8> = (1..=HIGHEST_CARD).collect();
        shuffle(&mut deck, &mut SplitMix64::new(self.rules.seed));
        let mut deal = |count: usize| {
            let mut cards = deck.split_off(deck.len() - count);
            cards.sort_unstable();
            cards
        };
        let hands = [deal(HAND_SIZE), deal(HAND_SIZE)];
        deck.sort_unstable();
        Table {
            hands,
            aside: deck,
            open: Open {
                to_move: PlayerId::FIRST,
                led: None,
                played: Vec::new(),
                tricks: [0, 0],
            },
        }
    }

    fn current_player(&self, table: &Table) -> PlayerId {
        table.open.to_move
    }

    fn generate_moves(&self, table: &Table, out: &mut Vec<u8>) {
        // Any card may be played. With empty hands there is no move, and the game is over.
        if let Some(hand) = table.hands.get(seat(table.open.to_move)) {
            out.extend(hand);
        }
    }

    fn apply(&self, table: &Table, &card: &u8) -> Table {
        let mut next = table.clone();
        let me = table.open.to_move;
        let other = me.next(2);
        if let Some(hand) = next.hands.get_mut(seat(me)) {
            hand.retain(|&held| held != card);
        }
        next.open.played.push(card);
        match table.open.led {
            None => {
                next.open.led = Some(card);
                next.open.to_move = other;
            }
            Some(led) => {
                let winner = if card > led { me } else { other };
                if let Some(tricks) = next.open.tricks.get_mut(seat(winner)) {
                    *tricks = tricks.saturating_add(1);
                }
                next.open.led = None;
                next.open.to_move = winner;
            }
        }
        next
    }

    fn outcome(&self, table: &Table) -> Option<Outcome> {
        let mover_has_cards = table
            .hands
            .get(seat(table.open.to_move))
            .is_some_and(|hand| !hand.is_empty());
        if mover_has_cards {
            return None;
        }
        // Five tricks cannot be shared evenly, so somebody won.
        let [first, second] = table.open.tricks;
        Some(Outcome::Win(if first > second {
            PlayerId::FIRST
        } else {
            PlayerId::SECOND
        }))
    }

    fn state_hash(&self, table: &Table) -> StateHash {
        let mut hasher = StableHasher::new();
        let mut write_cards = |cards: &[u8]| {
            // The length first, so that a card cannot move from one list to the next unnoticed.
            hasher.write_u64(cards.len() as u64);
            hasher.write_bytes(cards);
        };
        write_cards(&table.hands[0]);
        write_cards(&table.hands[1]);
        write_cards(&table.aside);
        write_cards(&table.open.played);
        hasher.write_u8(table.open.led.unwrap_or(0));
        hasher.write_u8(table.open.to_move.index());
        hasher.write_bytes(&table.open.tricks);
        hasher.finish()
    }
}

// ---------------------------------------------------------------------------------------------
// What a player may know
// ---------------------------------------------------------------------------------------------

/// The table as one player sees it. There is no field for the other hand or the cards put aside,
/// only for how many there are, so nothing that is given a view can use them.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
struct Seen {
    /// The viewer's own cards; empty for somebody who only watches.
    own: Vec<u8>,
    /// How many cards each player holds.
    hand_sizes: [usize; 2],
    open: Open,
}

impl HiddenInfo for Tricks {
    type View = Seen;

    fn view(&self, table: &Table, viewer: PlayerId) -> Seen {
        Seen {
            own: table.hands.get(seat(viewer)).cloned().unwrap_or_default(),
            hand_sizes: [table.hands[0].len(), table.hands[1].len()],
            open: table.open.clone(),
        }
    }

    fn determinize(&self, seen: &Seen, viewer: PlayerId, rng: &mut SplitMix64) -> Table {
        // The cards the viewer cannot place: neither in its own hand nor played.
        let mut unseen: Vec<u8> = (1..=HIGHEST_CARD)
            .filter(|card| !seen.own.contains(card) && !seen.open.played.contains(card))
            .collect();
        shuffle(&mut unseen, rng);
        // Deal them to the other hand, and whatever is left was put aside. In a game where play
        // gives something away ("I have no hearts"), this is the place to respect it.
        let mut hands = [Vec::new(), Vec::new()];
        for (index, hand) in hands.iter_mut().enumerate() {
            if index == seat(viewer) {
                hand.clone_from(&seen.own);
            } else {
                let count = seen.hand_sizes[index].min(unseen.len());
                *hand = unseen.split_off(unseen.len() - count);
                hand.sort_unstable();
            }
        }
        unseen.sort_unstable();
        Table {
            hands,
            aside: unseen,
            open: seen.open.clone(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The computer's judgement
// ---------------------------------------------------------------------------------------------

/// Scores a deal by the tricks taken so far.
#[derive(Clone)]
struct TrickCount;

impl Evaluator<Tricks> for TrickCount {
    fn evaluate(&self, _game: &Tricks, table: &Table) -> Score {
        let [first, second] = table.open.tricks.map(Score::from);
        let lead = 100 * (first - second);
        if table.open.to_move == PlayerId::FIRST {
            lead
        } else {
            -lead
        }
    }
}

impl HiddenInfoEvaluator<Tricks> for TrickCount {
    fn searches_replies(&self) -> bool {
        // Look at the other player's answers too. By default the search of a deal stops at the
        // end of the computer's own turn, because in a deal everybody's cards are open and the
        // answers are better than a real player's. In a game of tricks they still tell a lot.
        true
    }
}

// ---------------------------------------------------------------------------------------------
// The program
// ---------------------------------------------------------------------------------------------

const YOU: PlayerId = PlayerId::FIRST;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A seed on the command line repeats a deal; otherwise the operating system picks one.
    // Randomness enters here, outside the rules.
    let seed = match std::env::args().nth(1) {
        Some(text) => text.parse()?,
        None => RandomState::new().hash_one(()),
    };
    let game = Arc::new(Tricks::new(TricksRules { seed })?);
    let profile = AiProfile {
        time_ms: 1_000,
        ..AiProfile::FULL_STRENGTH
    };
    let computer = HiddenAiPlayer::with_profile(Arc::clone(&game), TrickCount, &profile, None);
    let seats = vec![Seat::human(), Seat::Ai(Box::new(computer))];
    let mut session = GameSession::new(game, seats);

    println!("Cards 1 to {HIGHEST_CARD}, {HAND_SIZE} each; the higher card takes the trick.");
    println!("Type a card to play it, or q to quit. This is deal {seed}.\n");

    while !session.is_over() {
        if session.accepts_human_input() {
            // Your side of the table is drawn from your view, never from the full state: what
            // must not be shown is not there to be shown by mistake.
            let seen = session.game().view(session.state(), YOU);
            if let Some(led) = seen.open.led {
                println!("The computer leads {led}.");
            }
            println!("Your cards: {:?}", seen.own);
            match read_line("You play: ")?.as_deref() {
                None | Some("q") => return Ok(()),
                Some(text) => match text.parse() {
                    Ok(card) => {
                        session.submit_human_move(card);
                    }
                    Err(_) => println!("Please type a number."),
                },
            }
        }

        session.update();
        thread::sleep(Duration::from_millis(10));

        for event in session.take_events() {
            match event {
                SessionEvent::MoveApplied { .. } => announce_trick(&session.state().open),
                SessionEvent::MoveRejected { .. } => println!("You do not have that card."),
                SessionEvent::ControllerFailed { error, .. } => return Err(error.into()),
                _ => {}
            }
        }
    }

    match session.outcome() {
        Some(outcome) if outcome.is_winner(YOU) => println!("You win."),
        _ => println!("The computer wins."),
    }
    println!("Put aside were {:?}.", session.state().aside);
    Ok(())
}

/// After the second card of a trick, says who took it.
fn announce_trick(open: &Open) {
    if let (None, [.., led, answer]) = (open.led, open.played.as_slice()) {
        let [yours, theirs] = open.tricks;
        // The winner of a trick leads the next one.
        let taker = if open.to_move == YOU {
            "You take"
        } else {
            "The computer takes"
        };
        println!("{led}, then {answer}. {taker} the trick: {yours} to {theirs}.\n");
    }
}

/// Asks for a line. `None` at the end of the input.
fn read_line(prompt: &str) -> io::Result<Option<String>> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut line = String::new();
    let read = io::stdin().lock().read_line(&mut line)?;
    Ok((read > 0).then(|| line.trim().to_lowercase()))
}
