# Writing a game

This guide continues from the walk-through in the [README](README.md#start-your-own-game). It says what to
think about when a game is larger than a pile of sticks. The three
[examples](crates/game-ai/examples) show most of it in working code.

1. [Rules](#1-rules)
2. [State and move](#2-state-and-move)
3. [The `Game` trait](#3-the-game-trait)
4. [Hashing](#4-hashing)
5. [Tests](#5-tests)
6. [The computer opponent](#6-the-computer-opponent)
7. [Cards and other hidden information](#7-cards-and-other-hidden-information)
8. [More than two players](#8-more-than-two-players)
9. [Drawing a board](#9-drawing-a-board)
10. [Playing over a network](#10-playing-over-a-network)

## 1. Rules

Everything that can differ from one game to the next goes into `Game::Rules`: the size of the board,
the number of players, house rules. A variant is then another value and not other code.

- Check the rules in `Game::new`, since they may come from a saved game or another computer. It is also
  the place to work out tables once.
- Rules must be deterministic: no clock, no files, no random numbers from the system. A game with chance
  gets a **seed in its rules** and shuffles with `SplitMix64`, whose numbers will never change. The
  program picks the seed. A saved game then replays exactly, and two computers deal the same cards.
- To let players switch rules on and off in a menu, implement `RuleOptions`, which describes the
  switches as data.

## 2. State and move

- The **state** is a complete position: the board, whose turn it is, and all the history the rules need,
  such as the right to castle or the positions that count for a repetition.
- The **move** is one whole turn. Jumping over three pieces is one move, and castling is one move. If a
  player must sometimes pass, passing is a move too. Keep it small: the search makes millions.
- The search copies the state for every move it tries, so each `Vec` in it costs an allocation. That is
  fine for a small game. For a larger one prefer arrays and bit masks.

## 3. The `Game` trait

| Method | What to know |
|---|---|
| `generate_moves` | Legal moves only. Append to `out` and do not clear it. Nothing once the game is over. |
| `apply` | Returns the new state. It has to be right only for legal moves. |
| `outcome` | `None` exactly when there is a legal move. |
| `state_hash` | See [hashing](#4-hashing). |
| `is_legal` | Optional: a faster check than looking through all legal moves. |
| `player_count` | Two unless you say otherwise. |

Two rules that are easy to break:

- **Every game must end.** Two computers will happily repeat moves for ever, so add a rule against
  repetition, or a limit.
- **No method may panic on an impossible state.** States come from saved games and other computers, and
  nobody has checked them before your code sees them. Use `get` in place of an index, and saturating
  arithmetic for counters.

`Game::try_apply` is the one door for moves from outside: it checks the move and then applies it. The
session and the saved games use it for you.

## 4. Hashing

Put every field that matters into `state_hash`, with `StableHasher` or, for a board that changes a little
at a time, `ZobristTable`. Never use `std::hash`: its results can differ between computers and versions.

The search takes two states with the same hash for the same position, so a field left out makes the
computer play strange moves. Write the length before a list, so that `[1, 2], [3]` and `[1], [2, 3]` differ.

## 5. Tests

Playing random games finds most mistakes in rules. This test works for any game; here it is for the
sticks of the README:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use tabletop_core::SplitMix64;

    #[test]
    fn random_games_follow_the_contract() {
        let game = Sticks::new(SticksRules { sticks: 21 }).expect("good rules");
        let mut rng = SplitMix64::new(1);
        for _ in 0..200 {
            let mut state = game.initial_state();
            let mut turns = 0;
            while game.outcome(&state).is_none() {
                let moves = game.legal_moves(&state);
                assert!(!moves.is_empty(), "no moves, but no result: {state:?}");
                let pick = rng.next_u64() % moves.len() as u64;
                state = game.apply(&state, &moves[pick as usize]);
                turns += 1;
                assert!(turns < 1_000, "the game does not end");
            }
            assert!(game.legal_moves(&state).is_empty());
        }
    }
}
```

Also worth testing:

- **Every special rule**, once where it applies and once where it just does not.
- **The number of positions** after one, two, three moves and so on, if somebody has published it, as for
  chess. Nothing finds errors in move generation better.
- **Impossible states**: make them at random (the `proptest` crate is good at it) and call every method.

## 6. The computer opponent

Implement `Evaluator`. Only `evaluate` is required:

- Score from the side of **the player to move**: positive is good for that player.
- Use a scale on which an ordinary piece is worth about 100. The strength settings assume it.
- Leave won, lost and drawn games out of it. The search knows them from `outcome`.
- If both sides are alike, the same position with the sides exchanged should have the same score. That
  makes a good test.

Next, `move_order_score` says which moves to look at first: captures, usually. It never changes which
move is best, but good order lets the search look much deeper in the same time.

The rest is for games that need it:

| Method | Turn it on when |
|---|---|
| `uses_quiescence` and `is_noisy` | Pieces are captured. Otherwise the search may stop in the middle of an exchange. |
| `is_forcing` | There are threats that must be answered, like check. |
| `null_move` | Being allowed to move is nearly always an advantage. |
| `reduces_late_moves` | There are many moves and their order is good. |
| `set_style` | You want opponents of the same strength with different tastes. |

`AiProfile` sets the strength. A weaker opponent looks less far (`max_depth`), misjudges positions
(`noise`), and now and then picks a move that is a little worse (`mistake_chance`, `mistake_top_n`,
`mistake_margin`).

## 7. Cards and other hidden information

The state still holds everything, all hands included, because the session is the referee. Implement
`HiddenInfo` to say what each player may know:

- `view` returns what one player sees, in a type of its own. Give that type no field for the other hands,
  only for their sizes, and a leak becomes hard to write. Draw the screen from the view as well.
- `determinize` goes the other way: it deals the cards the viewer cannot see at random and returns a full
  state. Respect what play has shown: someone who asked for sevens holds a seven.

Two properties to test at every position of random games: exchanging hidden cards does not change the
view, and the view of a dealt state is the view it was made from.

The computer then sits down as a `HiddenAiPlayer`, with an evaluator that also implements
`HiddenInfoEvaluator`. Its methods all have defaults. Two are worth a thought:

- `searches_replies`: whether to look at the other players' answers. In a dealt state they answer as if
  all cards were open, which misleads in some games and helps in others, such as games of tricks.
- `sample_depth`: stop early in games where most moves turn up new cards.

[`hidden_cards.rs`](crates/game-ai/examples/hidden_cards.rs) is a complete card game.

## 8. More than two players

Return the number from `player_count`, and use `PlayerId::next` with it for the turn order.

- `Outcome::shared` is for several winners. Ask an outcome with `is_winner` and `is_loser` in place of
  matching on it.
- Override `Evaluator::evaluate_for`, which scores a position for a player who is not to move: for
  example, the player's points less those of the best opponent. The default is only right for two.
- The search assumes that everyone else plays against the computer. It is careful, and it does not form
  alliances.

## 9. Drawing a board

The engine draws nothing, but the `grid` feature of `tabletop-core` has the part between rules and
drawing. A game on a rectangular board implements `GridGame`: which piece is on which square, and which
squares a move passes. In return, `match_input` turns clicks and drags into moves, and says which squares
to highlight next. The drawing code then works for every such game.

## 10. Playing over a network

Every program runs the same rules, and the player at the other end is a `PlayerController` in
`Seat::Remote`. [`remote_tic_tac_toe.rs`](crates/game-ai/examples/remote_tic_tac_toe.rs) does this in
about 60 lines, for any game.

- Send moves and not states, and let the session check them.
- Compare `state_hash` before every move, to notice at once when two programs disagree.
- Send the `GameRecord` to somebody who joins or comes back, and put it in with
  `GameSession::replace_record`, which replays and checks it.
- **Hidden cards**: with this design every computer knows all the cards, and only the program keeps them
  off the screen. That is fine among friends. To be safe from a modified program, keep the state on a
  server and send each player only its view.
