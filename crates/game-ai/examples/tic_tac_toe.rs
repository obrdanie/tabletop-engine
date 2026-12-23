//! Tic-tac-toe in the terminal: you against the computer.
//!
//! ```sh
//! cargo run --release --example tic_tac_toe
//! ```
//!
//! The file has three parts: the rules (a [`Game`]), a judgement of unfinished positions for
//! the computer (an [`Evaluator`]), and the program, which lets a [`GameSession`] run the game.

use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tabletop_ai::{AiPlayer, AiProfile, Evaluator, Score};
use tabletop_core::{
    DrawReason, Game, GameSession, Outcome, PlayerId, RulesError, Seat, SessionEvent, StableHasher,
    StateHash,
};

// ---------------------------------------------------------------------------------------------
// The rules
// ---------------------------------------------------------------------------------------------

/// The eight ways to have three in a row, as indices into [`Board::cells`].
const LINES: [[usize; 3]; 8] = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
];

/// The game itself. There is only one kind of tic-tac-toe, so it holds nothing; a game with
/// variants would keep its rules here, and any tables it works out from them.
struct TicTacToe;

/// A position. `cells[0]` is the top left and `cells[8]` the bottom right.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
struct Board {
    cells: [Option<PlayerId>; 9],
    to_move: PlayerId,
}

impl Game for TicTacToe {
    type Rules = ();
    type State = Board;
    /// The cell to mark, from 0 to 8.
    type Move = u8;

    fn new((): ()) -> Result<Self, RulesError> {
        Ok(TicTacToe)
    }

    fn rules(&self) -> &() {
        &()
    }

    fn initial_state(&self) -> Board {
        Board {
            cells: [None; 9],
            to_move: PlayerId::FIRST,
        }
    }

    fn current_player(&self, board: &Board) -> PlayerId {
        board.to_move
    }

    fn generate_moves(&self, board: &Board, out: &mut Vec<u8>) {
        // No moves once the game is over: the engine relies on it.
        if self.outcome(board).is_none() {
            out.extend((0..9).filter(|&cell| board.cells[usize::from(cell)].is_none()));
        }
    }

    fn apply(&self, board: &Board, &cell: &u8) -> Board {
        let mut next = board.clone();
        // `get_mut`, not an index: a move from outside is checked before it gets here, but
        // rules code that cannot panic is one thing less to worry about.
        if let Some(slot) = next.cells.get_mut(usize::from(cell)) {
            *slot = Some(board.to_move);
        }
        next.to_move = board.to_move.next(2);
        next
    }

    fn outcome(&self, board: &Board) -> Option<Outcome> {
        for line in LINES {
            let [a, b, c] = line.map(|cell| board.cells[cell]);
            if let Some(player) = a
                && a == b
                && b == c
            {
                return Some(Outcome::Win(player));
            }
        }
        let full = board.cells.iter().all(Option::is_some);
        full.then_some(Outcome::Draw(DrawReason::BoardFull))
    }

    fn state_hash(&self, board: &Board) -> StateHash {
        let mut hasher = StableHasher::new();
        for cell in board.cells {
            hasher.write_u8(cell.map_or(0, |player| player.index() + 1));
        }
        hasher.write_u8(board.to_move.index());
        hasher.finish()
    }
}

// ---------------------------------------------------------------------------------------------
// The computer's judgement
// ---------------------------------------------------------------------------------------------

/// Counts the lines each side can still complete.
#[derive(Clone)]
struct OpenLines;

impl Evaluator<TicTacToe> for OpenLines {
    fn evaluate(&self, _game: &TicTacToe, board: &Board) -> Score {
        // The search finds wins and losses itself. This only has to say who stands better in a
        // position the search did not play to the end, as seen by the player to move.
        let open_for = |player: PlayerId| -> Score {
            LINES
                .iter()
                .filter(|line| {
                    line.iter()
                        .all(|&cell| board.cells[cell].is_none_or(|owner| owner == player))
                })
                .map(|_| 10)
                .sum()
        };
        open_for(board.to_move) - open_for(board.to_move.next(2))
    }
}

// ---------------------------------------------------------------------------------------------
// The program
// ---------------------------------------------------------------------------------------------

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let game = Arc::new(TicTacToe::new(())?);

    // A profile says how the computer plays. For an opponent that can be beaten, add for example
    // `mistake_chance: 0.4, mistake_top_n: 4, mistake_margin: 60`.
    let profile = AiProfile {
        max_depth: 9,
        time_ms: 1_000,
        ..AiProfile::FULL_STRENGTH
    };
    let computer = AiPlayer::with_profile(Arc::clone(&game), OpenLines, &profile, None);

    // The seats are in turn order: you are X and move first. Swap them to let the computer start.
    let seats = vec![Seat::human(), Seat::Ai(Box::new(computer))];
    let mut session = GameSession::new(game, seats);

    println!("You are X. Type the number of a cell, u to take back a move, or q to quit.");
    print_board(session.state());

    while !session.is_over() {
        if session.accepts_human_input() {
            match read_line("Your move: ")?.as_deref() {
                None | Some("q") => return Ok(()),
                Some("u") => {
                    if !session.undo() {
                        println!("There is nothing to take back.");
                    }
                }
                Some(text) => match text.parse::<u8>() {
                    // The session checks the move, so any number may be handed to it.
                    Ok(number) => {
                        session.submit_human_move(number.wrapping_sub(1));
                    }
                    Err(_) => println!("Please type a number from 1 to 9."),
                },
            }
        }

        // Asks the player to move for a move, once, and never waits: the computer thinks on its
        // own thread. A program with a window calls this once per frame instead of sleeping.
        session.update();
        thread::sleep(Duration::from_millis(10));

        for event in session.take_events() {
            match event {
                SessionEvent::MoveApplied { by, mv, .. } => {
                    println!("\n{} takes {}.", mark(by), mv + 1);
                    print_board(session.state());
                }
                SessionEvent::MoveRejected { .. } => println!("That cell is not free."),
                SessionEvent::PositionReset => print_board(session.state()),
                SessionEvent::ControllerFailed { error, .. } => return Err(error.into()),
                _ => {}
            }
        }
    }

    match session.outcome().and_then(|outcome| outcome.winner()) {
        Some(winner) => println!("{} wins.", mark(winner)),
        None => println!("A draw."),
    }
    Ok(())
}

/// Asks for a line. `None` at the end of the input.
fn read_line(prompt: &str) -> io::Result<Option<String>> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut line = String::new();
    let read = io::stdin().lock().read_line(&mut line)?;
    Ok((read > 0).then(|| line.trim().to_lowercase()))
}

fn mark(player: PlayerId) -> char {
    if player == PlayerId::FIRST { 'X' } else { 'O' }
}

/// Free cells show the number to type.
fn print_board(board: &Board) {
    for (row, cells) in board.cells.chunks(3).enumerate() {
        for (col, cell) in cells.iter().enumerate() {
            match cell {
                Some(player) => print!(" {}", mark(*player)),
                None => print!(" {}", row * 3 + col + 1),
            }
        }
        println!();
    }
}
