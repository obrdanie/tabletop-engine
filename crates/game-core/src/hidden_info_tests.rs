//! Proves the [`HiddenInfo`] contract with a tiny hidden-information card game.
//!
//! "High card": the deck holds every rank of `0..ranks` twice and is shuffled from the seed in
//! the rules. Every seat is dealt one face-down card; the rest is a face-down
//! stock. In turn, each seat either keeps its card or swaps it: the old card goes face up on
//! the discard pile and the seat takes the top of the stock. After every seat has had one
//! turn, the highest card wins, and seats tied on the highest card share the win
//! ([`Outcome::Shared`]).
//!
//! Hidden: other seats' cards and the stock's order. Public: discards, how many cards each
//! hand and the stock hold, and who kept or swapped.

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    DrawReason, Game, GameRecord, HiddenInfo, Outcome, PlayerId, RulesError, SplitMix64,
    StableHasher, StateHash,
};

#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
struct HighCardRules {
    players: u8,
    ranks: u8,
    seed: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
enum Action {
    Keep,
    Swap,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
struct HighCardState {
    /// One card per seat.
    hands: Vec<u8>,
    /// Face down; the top is the last card.
    stock: Vec<u8>,
    /// Face up.
    discards: Vec<u8>,
    /// One action per turn taken; the mover of turn `i` is seat `i % players`.
    history: Vec<Action>,
}

/// Everything one seat may know.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
struct HighCardView {
    /// The viewer's own card; `None` for a spectator.
    own: Option<u8>,
    /// How many cards each seat holds.
    hand_sizes: Vec<u8>,
    stock_len: u32,
    discards: Vec<u8>,
    history: Vec<Action>,
}

struct HighCard {
    rules: HighCardRules,
}

impl HighCard {
    fn deck(&self) -> Vec<u8> {
        (0..self.rules.ranks).flat_map(|r| [r, r]).collect()
    }

    fn turns(&self) -> usize {
        usize::from(self.rules.players)
    }
}

/// Fisher-Yates from `rng`.
fn shuffle(cards: &mut [u8], rng: &mut SplitMix64) {
    for i in (1..cards.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        cards.swap(i, j);
    }
}

fn write_cards(hasher: &mut StableHasher, cards: &[u8]) {
    hasher.write_u64(cards.len() as u64);
    hasher.write_bytes(cards);
}

impl Game for HighCard {
    type Rules = HighCardRules;
    type State = HighCardState;
    type Move = Action;

    fn new(rules: HighCardRules) -> Result<Self, RulesError> {
        if !(2..=4).contains(&rules.players) {
            return Err(RulesError::new("players must be 2..=4"));
        }
        if !(rules.players..=13).contains(&rules.ranks) {
            return Err(RulesError::new("ranks must be players..=13"));
        }
        Ok(HighCard { rules })
    }

    fn rules(&self) -> &HighCardRules {
        &self.rules
    }

    fn player_count(&self) -> u8 {
        self.rules.players
    }

    fn initial_state(&self) -> HighCardState {
        let mut deck = self.deck();
        shuffle(&mut deck, &mut SplitMix64::new(self.rules.seed));
        let stock = deck.split_off(self.turns());
        HighCardState {
            hands: deck,
            stock,
            discards: Vec::new(),
            history: Vec::new(),
        }
    }

    fn current_player(&self, state: &HighCardState) -> PlayerId {
        let seat = state.history.len() % self.turns();
        PlayerId::new(u8::try_from(seat).unwrap_or(0))
    }

    fn generate_moves(&self, state: &HighCardState, out: &mut Vec<Action>) {
        if self.outcome(state).is_some() {
            return;
        }
        out.push(Action::Keep);
        if !state.stock.is_empty() {
            out.push(Action::Swap);
        }
    }

    fn apply(&self, state: &HighCardState, mv: &Action) -> HighCardState {
        let mut next = state.clone();
        let seat = usize::from(self.current_player(state).index());
        if *mv == Action::Swap
            && let Some(slot) = next.hands.get_mut(seat)
            && let Some(top) = next.stock.pop()
        {
            next.discards.push(*slot);
            *slot = top;
        }
        next.history.push(*mv);
        next
    }

    fn outcome(&self, state: &HighCardState) -> Option<Outcome> {
        if state.history.len() < self.turns() {
            return None;
        }
        let best = state.hands.iter().max()?;
        let winners = (0u8..)
            .zip(&state.hands)
            .filter(|(_, card)| *card == best)
            .map(|(seat, _)| PlayerId::new(seat));
        Some(Outcome::shared(winners).unwrap_or(Outcome::Draw(DrawReason::MoveLimit)))
    }

    fn state_hash(&self, state: &HighCardState) -> StateHash {
        let mut hasher = StableHasher::new();
        write_cards(&mut hasher, &state.hands);
        write_cards(&mut hasher, &state.stock);
        write_cards(&mut hasher, &state.discards);
        hasher.write_u64(state.history.len() as u64);
        for action in &state.history {
            hasher.write_u8(*action as u8);
        }
        hasher.finish()
    }
}

impl HiddenInfo for HighCard {
    type View = HighCardView;

    fn view(&self, state: &HighCardState, viewer: PlayerId) -> HighCardView {
        let own = if viewer.index() < self.rules.players {
            state.hands.get(usize::from(viewer.index())).copied()
        } else {
            None
        };
        HighCardView {
            own,
            hand_sizes: vec![1; state.hands.len()],
            stock_len: u32::try_from(state.stock.len()).unwrap_or(u32::MAX),
            discards: state.discards.clone(),
            history: state.history.clone(),
        }
    }

    fn determinize(
        &self,
        view: &HighCardView,
        viewer: PlayerId,
        rng: &mut SplitMix64,
    ) -> HighCardState {
        // The unknown cards: the deck minus what the viewer can see.
        let mut pool = self.deck();
        let known = view.own.iter().chain(&view.discards);
        for card in known {
            if let Some(at) = pool.iter().position(|c| c == card) {
                pool.swap_remove(at);
            }
        }
        shuffle(&mut pool, rng);
        let own_seat = view.own.map(|_| usize::from(viewer.index()));
        let hands = (0..view.hand_sizes.len())
            .map(|seat| match (own_seat, view.own) {
                (Some(s), Some(card)) if s == seat => card,
                _ => pool.pop().unwrap_or(0),
            })
            .collect();
        let stock_len = usize::try_from(view.stock_len).unwrap_or(usize::MAX);
        let stock = pool.split_off(pool.len().saturating_sub(stock_len));
        HighCardState {
            hands,
            stock,
            discards: view.discards.clone(),
            history: view.history.clone(),
        }
    }
}

fn game(players: u8, ranks: u8, seed: u64) -> HighCard {
    HighCard::new(HighCardRules {
        players,
        ranks,
        seed,
    })
    .expect("valid rules")
}

/// Every state of one game from `seed`, the moves picked by `rng`.
fn states_of_a_game(game: &HighCard, seed: u64) -> Vec<HighCardState> {
    let mut rng = SplitMix64::new(seed ^ 0xA5A5);
    let mut state = game.initial_state();
    let mut states = vec![state.clone()];
    loop {
        let moves = game.legal_moves(&state);
        if moves.is_empty() {
            return states;
        }
        let pick = (rng.next_u64() % moves.len() as u64) as usize;
        state = game.apply(&state, &moves[pick]);
        states.push(state.clone());
    }
}

/// `state` with every card hidden from `viewer` (other seats' cards, the stock) dealt again.
fn reshuffle_hidden(
    game: &HighCard,
    state: &HighCardState,
    viewer: PlayerId,
    rng: &mut SplitMix64,
) -> HighCardState {
    let own = usize::from(viewer.index());
    let is_seat = viewer.index() < game.player_count();
    let hidden_seats: Vec<usize> = (0..state.hands.len())
        .filter(|&s| !(is_seat && s == own))
        .collect();
    let mut hidden: Vec<u8> = hidden_seats.iter().map(|&s| state.hands[s]).collect();
    hidden.extend(&state.stock);
    shuffle(&mut hidden, rng);
    let mut next = state.clone();
    for &seat in &hidden_seats {
        next.hands[seat] = hidden.pop().expect("one card per hidden seat");
    }
    next.stock = hidden;
    next
}

fn sorted(mut cards: Vec<u8>) -> Vec<u8> {
    cards.sort_unstable();
    cards
}

/// Every viewer of `game`, plus one spectator.
fn viewers(game: &HighCard) -> impl Iterator<Item = PlayerId> {
    (0..=game.player_count()).map(PlayerId::new)
}

#[test]
fn the_deal_comes_from_the_seed_in_the_rules() {
    assert_eq!(game(3, 5, 7).initial_state(), game(3, 5, 7).initial_state());
    let deals: Vec<_> = (0..10).map(|s| game(3, 5, s).initial_state()).collect();
    assert!(deals.iter().any(|d| *d != deals[0]));
    let deal = &deals[0];
    assert_eq!(deal.hands.len(), 3);
    let mut all = deal.hands.clone();
    all.extend(&deal.stock);
    assert_eq!(sorted(all), game(3, 5, 0).deck());
}

#[test]
fn a_view_never_contains_another_seats_hidden_cards() {
    let mut changed = 0;
    for seed in 0..100 {
        let game = game(3, 4, seed);
        let mut rng = SplitMix64::new(seed);
        for state in states_of_a_game(&game, seed) {
            for viewer in viewers(&game) {
                let other = reshuffle_hidden(&game, &state, viewer, &mut rng);
                changed += usize::from(other != state);
                assert_eq!(
                    game.view(&other, viewer),
                    game.view(&state, viewer),
                    "{viewer} sees a hidden card in {state:?}"
                );
            }
        }
    }
    assert!(changed > 1000, "the hidden cards hardly changed: {changed}");
}

#[test]
fn a_view_shows_the_viewers_own_card_and_the_public_zones() {
    let game = game(3, 5, 11);
    let state = game.apply(&game.initial_state(), &Action::Swap);
    let view = game.view(&state, PlayerId::FIRST);
    assert_eq!(view.own, Some(state.hands[0]));
    assert_eq!(view.hand_sizes, vec![1, 1, 1]);
    assert_eq!(view.stock_len as usize, state.stock.len());
    assert_eq!(view.discards, state.discards);
    assert_eq!(view.history, vec![Action::Swap]);
    let spectator = game.view(&state, PlayerId::new(3));
    assert_eq!(spectator.own, None);
}

#[test]
fn determinize_round_trips_through_the_view() {
    for seed in 0..100 {
        let game = game(4, 6, seed);
        for state in states_of_a_game(&game, seed) {
            for viewer in viewers(&game) {
                let view = game.view(&state, viewer);
                for sample in 0..5 {
                    let guess = game.determinize(&view, viewer, &mut SplitMix64::new(sample));
                    assert_eq!(game.view(&guess, viewer), view, "{viewer} in {state:?}");
                    assert_eq!(game.current_player(&guess), game.current_player(&state));
                    let mut cards = guess.hands.clone();
                    cards.extend(&guess.stock);
                    cards.extend(&guess.discards);
                    assert_eq!(sorted(cards), game.deck(), "a card was lost or invented");
                }
            }
        }
    }
}

#[test]
fn determinize_is_deterministic_and_samples_the_unknown_cards() {
    let game = game(3, 6, 5);
    let view = game.view(&game.initial_state(), PlayerId::SECOND);
    let a = game.determinize(&view, PlayerId::SECOND, &mut SplitMix64::new(9));
    let b = game.determinize(&view, PlayerId::SECOND, &mut SplitMix64::new(9));
    assert_eq!(a, b);
    let samples: Vec<_> = (0..10)
        .map(|s| game.determinize(&view, PlayerId::SECOND, &mut SplitMix64::new(s)))
        .collect();
    assert!(samples.iter().any(|s| *s != samples[0]));
}

#[test]
fn a_tie_on_the_highest_card_is_a_shared_win() {
    let game = game(3, 5, 0);
    let finished = |hands: Vec<u8>| HighCardState {
        hands,
        stock: Vec::new(),
        discards: Vec::new(),
        history: vec![Action::Keep; 3],
    };
    assert_eq!(
        game.outcome(&finished(vec![4, 1, 4])),
        Some(Outcome::Shared(vec![PlayerId::FIRST, PlayerId::new(2)]))
    );
    assert_eq!(
        game.outcome(&finished(vec![2, 4, 1])),
        Some(Outcome::Win(PlayerId::SECOND))
    );
    assert!(game.legal_moves(&finished(vec![4, 1, 4])).is_empty());
}

#[test]
fn played_games_end_in_both_sole_and_shared_wins() {
    let (mut sole, mut shared) = (0, 0);
    for seed in 0..300 {
        let game = game(3, 3, seed);
        let last = states_of_a_game(&game, seed).pop().expect("a state");
        match game.outcome(&last).expect("finished") {
            Outcome::Win(_) => sole += 1,
            Outcome::Shared(winners) => {
                assert!(winners.len() >= 2 && winners.windows(2).all(|w| w[0] < w[1]));
                shared += 1;
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(sole > 0 && shared > 0, "sole {sole}, shared {shared}");
}

#[test]
fn the_record_referees_the_full_state() {
    let game = game(2, 4, 3);
    let mut record = GameRecord::new(&game);
    record.push(&game, Action::Swap).expect("legal");
    let last = record.push(&game, Action::Keep).expect("legal");
    assert!(
        record.push(&game, Action::Keep).is_err(),
        "the game is over"
    );
    assert!(game.outcome(&last).is_some());
    assert_eq!(record.replay(&game).expect("replays").last(), Some(&last));
}

fn arb_view() -> impl Strategy<Value = HighCardView> {
    (
        proptest::option::of(any::<u8>()),
        proptest::collection::vec(any::<u8>(), 0..8),
        any::<u32>(),
        proptest::collection::vec(any::<u8>(), 0..40),
        proptest::collection::vec(prop_oneof![Just(Action::Keep), Just(Action::Swap)], 0..8),
    )
        .prop_map(
            |(own, hand_sizes, stock_len, discards, history)| HighCardView {
                own,
                hand_sizes,
                stock_len,
                discards,
                history,
            },
        )
}

fn arb_state() -> impl Strategy<Value = HighCardState> {
    (
        proptest::collection::vec(any::<u8>(), 0..8),
        proptest::collection::vec(any::<u8>(), 0..40),
        proptest::collection::vec(any::<u8>(), 0..40),
        proptest::collection::vec(prop_oneof![Just(Action::Keep), Just(Action::Swap)], 0..8),
    )
        .prop_map(|(hands, stock, discards, history)| HighCardState {
            hands,
            stock,
            discards,
            history,
        })
}

proptest! {
    #[test]
    fn malformed_views_never_panic(view in arb_view(), viewer in any::<u8>(), seed in any::<u64>()) {
        let game = game(3, 5, 1);
        let viewer = PlayerId::new(viewer);
        let state = game.determinize(&view, viewer, &mut SplitMix64::new(seed));
        let _ = game.view(&state, viewer);
        let _ = game.outcome(&state);
        let _ = game.state_hash(&state);
        for mv in game.legal_moves(&state) {
            let _ = game.apply(&state, &mv);
        }
    }

    #[test]
    fn malformed_states_never_panic(state in arb_state(), viewer in any::<u8>()) {
        let game = game(4, 6, 2);
        let viewer = PlayerId::new(viewer);
        let view = game.view(&state, viewer);
        let _ = game.determinize(&view, viewer, &mut SplitMix64::new(0));
        let _ = game.outcome(&state);
        let _ = game.current_player(&state);
        for mv in [Action::Keep, Action::Swap] {
            let _ = game.try_apply(&state, &mv);
            let _ = game.apply(&state, &mv);
        }
    }
}
