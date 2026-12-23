//! The optional [`HiddenInfo`] trait for games with hidden information.

use crate::{Game, GameData, PlayerId, SplitMix64};

/// Per-seat views and determinization, for games in which a seat may not see everything
/// (card hands, a face-down stock).
///
/// Only games with hidden information implement it. A game in which everything is open, such as
/// chess, does without. The full [`Game::State`] stays the truth:
/// [`GameRecord`](crate::GameRecord), sessions and controllers keep working on it, as the
/// referee must see everything. A `View` is what one seat is allowed to know.
///
/// # Who uses it
///
/// - A card screen draws `view(state, local_seat)`, never the full state.
/// - A computer seat decides from its view alone, by determinizing it (sampling full states
///   consistent with the view and searching those), so it never plays with the opponents'
///   cards face up.
/// - A server that keeps the full state to itself can send each player its view.
///
/// # Contract
///
/// For every state `s` the game can reach, every `viewer` and every generator `rng`:
///
/// - **No leaks**: `view(s, viewer)` contains everything `viewer` may know and nothing else.
///   Two states that differ only in cards hidden from `viewer` (another seat's hand, the
///   order of a face-down stock) have equal views. What `viewer` may know includes its own
///   hidden cards, every public zone, the sizes of hidden zones, whose turn it is and the
///   public action history (a player who asked for sevens holds a seven).
/// - **Round trip**: `determinize(&view(s, viewer), viewer, rng)` is a full state with the
///   same view: `view(&determinize(&view(s, p), p, rng), p) == view(s, p)`. It respects
///   everything the view reveals, history included, and draws only the unknown parts from
///   `rng`.
/// - **Deterministic**: `determinize` gives the same state for generators in the same state;
///   both methods are free of I/O like every [`Game`] method.
/// - **Spectators**: a `viewer` that is not a seat (`viewer.index() >= player_count()`) gets
///   the public view, with no seat's hidden cards.
/// - **Malformed input**: views and states arrive from outside unvalidated, so neither method
///   may panic on a malformed value. The round trip is only promised for
///   views of reachable states.
///
/// Property tests are the way to check the first two and the last: play random games, and compare
/// views and samples at every position.
///
/// # Example
///
/// Two players get one card each from the cards 1 to 10. The first player sees only its own card
/// and guesses whether it is the higher one; then both cards are shown.
///
/// ```
/// use tabletop_core::{Game, HiddenInfo, PlayerId, SplitMix64};
/// # use tabletop_core::{Outcome, RulesError, StableHasher, StateHash};
/// use serde::{Deserialize, Serialize};
///
/// struct Guess;
///
/// #[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
/// struct Cards {
///     cards: [u8; 2],
///     guess: Option<bool>,
/// }
/// # impl Game for Guess {
/// #     type Rules = ();
/// #     type State = Cards;
/// #     type Move = bool;
/// #     fn new((): ()) -> Result<Self, RulesError> { Ok(Guess) }
/// #     fn rules(&self) -> &() { &() }
/// #     fn initial_state(&self) -> Cards { Cards { cards: [7, 4], guess: None } }
/// #     fn current_player(&self, _: &Cards) -> PlayerId { PlayerId::FIRST }
/// #     fn generate_moves(&self, state: &Cards, out: &mut Vec<bool>) {
/// #         if state.guess.is_none() { out.extend([true, false]); }
/// #     }
/// #     fn apply(&self, state: &Cards, guess: &bool) -> Cards {
/// #         Cards { guess: Some(*guess), ..state.clone() }
/// #     }
/// #     fn outcome(&self, state: &Cards) -> Option<Outcome> {
/// #         let right = state.guess? == (state.cards[0] > state.cards[1]);
/// #         Some(Outcome::Win(if right { PlayerId::FIRST } else { PlayerId::SECOND }))
/// #     }
/// #     fn state_hash(&self, state: &Cards) -> StateHash {
/// #         let mut hasher = StableHasher::new();
/// #         hasher.write_bytes(&state.cards);
/// #         hasher.write_u8(state.guess.map_or(2, u8::from));
/// #         hasher.finish()
/// #     }
/// # }
///
/// // impl Game for Guess { .. }
///
/// /// `None` is a card the viewer does not see.
/// #[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
/// struct Seen {
///     cards: [Option<u8>; 2],
///     guess: Option<bool>,
/// }
///
/// impl HiddenInfo for Guess {
///     type View = Seen;
///
///     fn view(&self, state: &Cards, viewer: PlayerId) -> Seen {
///         let shown = |seat: u8| state.guess.is_some() || viewer.index() == seat;
///         Seen {
///             cards: [0, 1].map(|seat| {
///                 shown(seat).then_some(state.cards[usize::from(seat)])
///             }),
///             guess: state.guess,
///         }
///     }
///
///     fn determinize(&self, view: &Seen, _viewer: PlayerId, rng: &mut SplitMix64) -> Cards {
///         // Deal the cards the viewer does not see from those that may still be anywhere.
///         let mut deck: Vec<u8> =
///             (1..=10).filter(|&card| !view.cards.contains(&Some(card))).collect();
///         let cards = view.cards.map(|card| {
///             card.unwrap_or_else(|| {
///                 let pick = rng.next_u64() % deck.len() as u64;
///                 deck.swap_remove(pick as usize)
///             })
///         });
///         Cards { cards, guess: view.guess }
///     }
/// }
///
/// let me = PlayerId::FIRST;
/// let truth = Cards { cards: [7, 4], guess: None };
/// let view = Guess.view(&truth, me);
/// assert_eq!(view.cards, [Some(7), None]);
///
/// // No leaks: another hidden card gives the same view.
/// assert_eq!(view, Guess.view(&Cards { cards: [7, 9], guess: None }, me));
///
/// // Round trip: a sampled state looks the same to the viewer.
/// let sample = Guess.determinize(&view, me, &mut SplitMix64::new(1));
/// assert_eq!(Guess.view(&sample, me), view);
/// ```
///
/// A whole card game with a computer player is in the `hidden_cards` example of the `tabletop-ai` crate.
pub trait HiddenInfo: Game {
    /// Everything one seat may know.
    type View: GameData;

    /// What `viewer` may know in `state`.
    fn view(&self, state: &Self::State, viewer: PlayerId) -> Self::View;

    /// A full state consistent with `view`, as seen by `viewer`, with the unknown parts drawn
    /// from `rng`.
    fn determinize(&self, view: &Self::View, viewer: PlayerId, rng: &mut SplitMix64)
    -> Self::State;
}
