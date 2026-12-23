# Changelog

Each crate has its own version number. Before 1.0, a breaking change raises the middle number (0.1 to
0.2) and any other change the last one.

## Unreleased

### tabletop-core 0.1.0

First release: the `Game` trait, `GameSession`, `GameRecord`, `HiddenInfo`, `RuleOptions`, stable hashing,
and `GridGame` behind the `grid` feature.

### tabletop-ai 0.1.0

First release: the alpha-beta search, the determinized search for games with hidden information, opponents
of adjustable strength (`AiProfile`), and the finished computer seats `AiPlayer` and `HiddenAiPlayer`.
