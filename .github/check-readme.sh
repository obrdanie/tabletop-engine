#!/usr/bin/env bash
# Builds the game of README.md the way a reader would, adds the test of GAME_GUIDE.md, and runs both.
# The README has four Rust blocks: the rules, `main`, the evaluator, and the lines that replace
# `let seats` in `main`.
set -euo pipefail
cd "$(dirname "$0")/.."

project=target/readme-check
mkdir -p "$project/src"

# Prints the Rust block number $2 of file $1.
block() {
    tr -d '\r' < "$1" | awk -v want="$2" '
        /^```rust$/ { n++; inside = 1; next }
        /^```$/     { inside = 0 }
        inside && n == want
    '
}

count=$(tr -d '\r' < README.md | grep -c '^```rust$')
if [ "$count" -ne 4 ]; then
    echo "README.md has $count Rust blocks, not 4: update this script." >&2
    exit 1
fi

cat > "$project/Cargo.toml" <<'TOML'
[package]
name = "sticks"
version = "0.0.0"
edition = "2024"

[workspace]

[dependencies]
serde = { version = "1", features = ["derive"] }
tabletop-core = { path = "../../crates/game-core" }
tabletop-ai = { path = "../../crates/game-ai" }
TOML

export CARGO_TARGET_DIR=target
run() { cargo "$@" --manifest-path "$project/Cargo.toml"; }

# Two people at one keyboard. Every line is a move, and the end of the input ends the program.
{ block README.md 1; block README.md 2; } > "$project/src/main.rs"
two_people=$(printf '3\n9\n2\n' | run run)
grep -q 'player 2 takes 2' <<< "${two_people,,}"
grep -q 'Take one, two or three.' <<< "$two_people"

# Against the computer.
block README.md 4 > "$project/seats.txt"
{
    block README.md 1
    block README.md 2 | sed -e "/^    let seats = /{r $project/seats.txt" -e 'd}'
    block README.md 3
    block GAME_GUIDE.md 1
} > "$project/src/main.rs"
grep -q 'Seat::Ai' "$project/src/main.rs"
run test
computer=$(printf '1\n' | run run)
grep -q 'player 2 takes' <<< "${computer,,}"

echo "The code of README.md and GAME_GUIDE.md works."
