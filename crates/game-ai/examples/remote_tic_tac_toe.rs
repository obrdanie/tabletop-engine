//! Tic-tac-toe between two terminals, over plain TCP from the standard library.
//!
//! ```sh
//! cargo run --example remote_tic_tac_toe -- host 127.0.0.1:7878    # first terminal, plays X
//! cargo run --example remote_tic_tac_toe -- join 127.0.0.1:7878    # second terminal, plays O
//! ```
//!
//! The engine has no networking and does not need any: a player somewhere else is one more
//! [`PlayerController`]. See [`RemotePlayer`], which is all there is to it. Both programs hold the
//! whole game and check every move with the same rules, so the other side cannot cheat; it can only
//! send a move that is refused.
//!
//! This is as simple as it can be. A real program would also encrypt the connection, let a lost
//! player come back (send them the [`GameRecord`](tabletop_core::GameRecord)), and first agree on the
//! rules and the version. For the rules of the game with comments, see `tic_tac_toe.rs`.

use std::io::{self, BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tabletop_core::{
    ControllerError, ControllerPoll, DrawReason, Game, GameSession, Outcome, PlayerController,
    PlayerId, RulesError, Seat, SessionEvent, StableHasher, StateHash,
};

// ---------------------------------------------------------------------------------------------
// The player at the other end
// ---------------------------------------------------------------------------------------------

/// What crosses the wire: a move, and the position it was played in.
///
/// Moves and states of every game can be serialized, and a [`StateHash`] is the same on every
/// computer. Comparing it shows at once if the two programs ever disagree about the game.
#[derive(Serialize, Deserialize)]
struct Played<M> {
    before: StateHash,
    mv: M,
}

/// The seat of the player at the other end of `stream`. It works for any game.
struct RemotePlayer<G: Game> {
    seat: PlayerId,
    stream: TcpStream,
    /// Filled by a thread that reads the stream, so that `poll` never waits.
    received: Receiver<Played<G::Move>>,
}

impl<G: Game> RemotePlayer<G> {
    fn new(seat: PlayerId, stream: TcpStream) -> io::Result<Self> {
        let mut reader = stream.try_clone()?;
        let (sender, received) = mpsc::channel();
        thread::spawn(move || {
            // Ends when the connection does, or at the first message that makes no sense. That
            // closes the channel, which `poll` reports.
            while let Ok(played) = read_message(&mut reader) {
                if sender.send(played).is_err() {
                    break;
                }
            }
        });
        Ok(RemotePlayer {
            seat,
            stream,
            received,
        })
    }
}

impl<G: Game> PlayerController<G> for RemotePlayer<G> {
    /// The session asks for a move when it is this player's turn.
    fn poll(&mut self, game: &G, state: &G::State) -> ControllerPoll<G::Move> {
        match self.received.try_recv() {
            Ok(played) if played.before == game.state_hash(state) => {
                // Not checked here: the session checks every move, wherever it comes from.
                ControllerPoll::Ready(played.mv)
            }
            Ok(_) => ControllerPoll::Failed(ControllerError::Internal(
                "the two programs have different positions".to_owned(),
            )),
            Err(TryRecvError::Empty) => ControllerPoll::Pending,
            Err(TryRecvError::Disconnected) => ControllerPoll::Failed(
                ControllerError::Disconnected("the other player has gone".to_owned()),
            ),
        }
    }

    /// The session tells every seat about every move. Ours are sent to the other side.
    fn observe(&mut self, game: &G, before: &G::State, mv: &G::Move, by: PlayerId) {
        if by != self.seat {
            let played = Played {
                before: game.state_hash(before),
                mv: mv.clone(),
            };
            // If this fails the connection is gone, and the next `poll` says so.
            let _ = write_message(&mut self.stream, &played);
        }
    }

    /// Called when the position changes in another way (undo, a new game). This program does
    /// neither, so there is nothing to abandon.
    fn cancel(&mut self) {}
}

/// Sends one length byte, then the message. Moves are tiny.
fn write_message<M: Serialize>(stream: &mut TcpStream, message: &M) -> io::Result<()> {
    let bytes = postcard::to_stdvec(message).map_err(io::Error::other)?;
    let length = u8::try_from(bytes.len()).map_err(io::Error::other)?;
    let mut frame = vec![length];
    frame.extend(bytes);
    stream.write_all(&frame)
}

fn read_message<M: for<'de> Deserialize<'de>>(stream: &mut TcpStream) -> io::Result<M> {
    let mut length = [0];
    stream.read_exact(&mut length)?;
    let mut bytes = vec![0; usize::from(length[0])];
    stream.read_exact(&mut bytes)?;
    postcard::from_bytes(&bytes).map_err(io::Error::other)
}

// ---------------------------------------------------------------------------------------------
// The program
// ---------------------------------------------------------------------------------------------

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (stream, me) = match args.as_slice() {
        ["host", address] => {
            let listener = TcpListener::bind(address)?;
            println!("Waiting for the other player at {address}.");
            (listener.accept()?.0, PlayerId::FIRST)
        }
        ["join", address] => (TcpStream::connect(address)?, PlayerId::SECOND),
        _ => return Err("say `host <address>` or `join <address>`".into()),
    };

    let remote = RemotePlayer::new(me.next(2), stream)?;
    let mut seats = vec![Seat::human(), Seat::Remote(Box::new(remote))];
    if me == PlayerId::SECOND {
        seats.reverse();
    }
    let mut session = GameSession::new(Arc::new(TicTacToe::new(())?), seats);

    println!(
        "You are {}. Type the number of a cell, or q to quit.",
        mark(me)
    );
    print_board(session.state());

    while !session.is_over() {
        if session.accepts_human_input() {
            match read_line("Your move: ")?.as_deref() {
                None | Some("q") => return Ok(()),
                Some(text) => match text.parse::<u8>() {
                    Ok(number) => {
                        session.submit_human_move(number.wrapping_sub(1));
                    }
                    Err(_) => println!("Please type a number from 1 to 9."),
                },
            }
        }

        session.update();
        thread::sleep(Duration::from_millis(10));

        for event in session.take_events() {
            match event {
                SessionEvent::MoveApplied { by, mv, .. } => {
                    println!("\n{} takes {}.", mark(by), mv + 1);
                    print_board(session.state());
                }
                SessionEvent::MoveRejected { by, .. } if by == me => {
                    println!("That cell is not free.");
                }
                // The other program uses the same rules, so it should never send such a move.
                SessionEvent::MoveRejected { error, .. } => return Err(error.into()),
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

// ---------------------------------------------------------------------------------------------
// The rules, as in `tic_tac_toe.rs`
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

/// The game itself.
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
        if self.outcome(board).is_none() {
            out.extend((0..9).filter(|&cell| board.cells[usize::from(cell)].is_none()));
        }
    }

    fn apply(&self, board: &Board, &cell: &u8) -> Board {
        let mut next = board.clone();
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
