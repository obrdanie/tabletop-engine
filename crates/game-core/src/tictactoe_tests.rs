//! Proves the `tabletop-core` design with a complete tic-tac-toe implementation.
//!
//! The board is `size × size` and a player wins with `size` marks in a row, so the rules value
//! (`size`) selects the variant without new code. Moves are drops onto a square (no origin),
//! the same shape as connect-four.

use serde::{Deserialize, Serialize};

use crate::{
    ControllerPoll, DrawReason, Game, GameRecord, MoveError, Outcome, PlayerController, PlayerId,
    RecordError, RulesError, SplitMix64, StateHash, ZobristTable,
};

#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub(crate) struct TicTacToeRules {
    pub(crate) size: u8,
}

impl Default for TicTacToeRules {
    fn default() -> Self {
        TicTacToeRules { size: 3 }
    }
}

/// A move: the cell to mark, from the bottom left. The game has its own type rather than
/// `Square`, so that it also builds without the `grid` feature.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub(crate) struct Cell {
    col: u8,
    row: u8,
}

/// A cell holds `None` or the player who marked it.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub(crate) struct TicTacToeState {
    cells: Vec<Option<PlayerId>>,
    to_move: PlayerId,
    hash: StateHash,
}

pub(crate) struct TicTacToe {
    rules: TicTacToeRules,
    zobrist: ZobristTable,
}

impl TicTacToe {
    fn cell_count(&self) -> usize {
        usize::from(self.rules.size) * usize::from(self.rules.size)
    }

    /// The index of `mv` in the state's cells, or `None` if it is off the board.
    fn index_of(&self, mv: Cell) -> Option<usize> {
        let size = self.rules.size;
        (mv.col < size && mv.row < size)
            .then(|| usize::from(mv.row) * usize::from(size) + usize::from(mv.col))
    }

    fn piece_key(&self, cell: usize, player: PlayerId) -> u64 {
        self.zobrist.key(cell * 2 + usize::from(player.index()))
    }

    fn side_key(&self) -> u64 {
        self.zobrist.key(self.cell_count() * 2)
    }

    /// Recomputes the Zobrist hash from scratch, to check the incremental updates.
    fn full_hash(&self, state: &TicTacToeState) -> StateHash {
        let mut hash = StateHash::default();
        for (cell, mark) in state.cells.iter().enumerate() {
            if let Some(player) = mark {
                hash = hash.toggled(self.piece_key(cell, *player));
            }
        }
        if state.to_move == PlayerId::SECOND {
            hash = hash.toggled(self.side_key());
        }
        hash
    }

    fn lines(&self) -> Vec<Vec<usize>> {
        let n = usize::from(self.rules.size);
        let mut lines = Vec::new();
        for i in 0..n {
            lines.push((0..n).map(|j| i * n + j).collect());
            lines.push((0..n).map(|j| j * n + i).collect());
        }
        lines.push((0..n).map(|i| i * n + i).collect());
        lines.push((0..n).map(|i| i * n + (n - 1 - i)).collect());
        lines
    }

    fn winner(&self, state: &TicTacToeState) -> Option<PlayerId> {
        self.lines().into_iter().find_map(|line| {
            let first = state.cells.get(*line.first()?).copied().flatten()?;
            line.iter()
                .all(|&c| state.cells.get(c) == Some(&Some(first)))
                .then_some(first)
        })
    }
}

impl Game for TicTacToe {
    type Rules = TicTacToeRules;
    type State = TicTacToeState;
    type Move = Cell;

    fn new(rules: TicTacToeRules) -> Result<Self, RulesError> {
        if !(1..=16).contains(&rules.size) {
            return Err(RulesError::new(format!(
                "size must be 1..=16, got {}",
                rules.size
            )));
        }
        let keys = usize::from(rules.size) * usize::from(rules.size) * 2 + 1;
        Ok(TicTacToe {
            rules,
            zobrist: ZobristTable::new(ZobristTable::DEFAULT_SEED, keys),
        })
    }

    fn rules(&self) -> &TicTacToeRules {
        &self.rules
    }

    fn initial_state(&self) -> TicTacToeState {
        TicTacToeState {
            cells: vec![None; self.cell_count()],
            to_move: PlayerId::FIRST,
            hash: StateHash::default(),
        }
    }

    fn current_player(&self, state: &TicTacToeState) -> PlayerId {
        state.to_move
    }

    fn generate_moves(&self, state: &TicTacToeState, out: &mut Vec<Cell>) {
        if self.outcome(state).is_some() {
            return;
        }
        let size = self.rules.size;
        out.extend(
            (0..size)
                .flat_map(|row| (0..size).map(move |col| sq(col, row)))
                .filter(|&mv| self.index_of(mv).and_then(|i| state.cells.get(i)) == Some(&None)),
        );
    }

    fn apply(&self, state: &TicTacToeState, mv: &Cell) -> TicTacToeState {
        let mut next = state.clone();
        if let Some(cell) = self.index_of(*mv)
            && let Some(slot) = next.cells.get_mut(cell)
        {
            *slot = Some(state.to_move);
            next.hash = next
                .hash
                .toggled(self.piece_key(cell, state.to_move))
                .toggled(self.side_key());
            next.to_move = state.to_move.next(self.player_count());
        }
        next
    }

    fn outcome(&self, state: &TicTacToeState) -> Option<Outcome> {
        if let Some(winner) = self.winner(state) {
            Some(Outcome::Win(winner))
        } else if state.cells.iter().all(Option::is_some) {
            Some(Outcome::Draw(DrawReason::BoardFull))
        } else {
            None
        }
    }

    fn state_hash(&self, state: &TicTacToeState) -> StateHash {
        state.hash
    }
}

pub(crate) fn game() -> TicTacToe {
    TicTacToe::new(TicTacToeRules::default()).expect("default rules are valid")
}

pub(crate) fn sq(col: u8, row: u8) -> Cell {
    Cell { col, row }
}

/// Plays `moves` from the initial position, validating each one.
fn play(game: &TicTacToe, moves: &[Cell]) -> TicTacToeState {
    moves.iter().fold(game.initial_state(), |state, mv| {
        game.try_apply(&state, mv).expect("legal")
    })
}

// --- Rules -------------------------------------------------------------------------------

#[test]
fn invalid_rules_are_rejected() {
    assert!(TicTacToe::new(TicTacToeRules { size: 0 }).is_err());
    assert!(TicTacToe::new(TicTacToeRules { size: 17 }).is_err());
}

#[test]
fn rules_select_the_variant() {
    let big = TicTacToe::new(TicTacToeRules { size: 4 }).expect("valid");
    assert_eq!(big.legal_moves(&big.initial_state()).len(), 16);
    // Three in a row is not enough on a 4x4 board.
    let state = play(
        &big,
        &[sq(0, 0), sq(0, 1), sq(1, 0), sq(1, 1), sq(2, 0), sq(2, 1)],
    );
    assert_eq!(big.outcome(&state), None);
    let state = big.try_apply(&state, &sq(3, 0)).expect("legal");
    assert_eq!(big.outcome(&state), Some(Outcome::Win(PlayerId::FIRST)));
}

// --- Move generation ---------------------------------------------------------------------

#[test]
fn initial_position() {
    let g = game();
    let state = g.initial_state();
    assert_eq!(g.current_player(&state), PlayerId::FIRST);
    assert_eq!(g.outcome(&state), None);
    let moves = g.legal_moves(&state);
    assert_eq!(moves.len(), 9);
    assert_eq!(moves.first(), Some(&sq(0, 0)));
    assert_eq!(moves.last(), Some(&sq(2, 2)));
}

#[test]
fn generate_moves_appends_to_the_buffer() {
    let g = game();
    let mut buffer = vec![sq(9, 9)];
    g.generate_moves(&play(&g, &[sq(1, 1)]), &mut buffer);
    assert_eq!(
        buffer.len(),
        9,
        "the existing entry is kept and 8 moves appended"
    );
    assert_eq!(buffer.first(), Some(&sq(9, 9)));
    assert!(!buffer[1..].contains(&sq(1, 1)));
}

#[test]
fn players_alternate() {
    let g = game();
    let state = play(&g, &[sq(0, 0)]);
    assert_eq!(g.current_player(&state), PlayerId::SECOND);
    let state = play(&g, &[sq(0, 0), sq(1, 1)]);
    assert_eq!(g.current_player(&state), PlayerId::FIRST);
}

#[test]
fn apply_is_pure() {
    let g = game();
    let before = g.initial_state();
    let copy = before.clone();
    let _after = g.apply(&before, &sq(1, 1));
    assert_eq!(before, copy);
}

// --- Outcome -----------------------------------------------------------------------------

#[test]
fn row_column_and_diagonal_wins() {
    let g = game();
    let row = play(&g, &[sq(0, 0), sq(0, 1), sq(1, 0), sq(1, 1), sq(2, 0)]);
    assert_eq!(g.outcome(&row), Some(Outcome::Win(PlayerId::FIRST)));
    let col = play(
        &g,
        &[sq(0, 0), sq(1, 0), sq(0, 1), sq(1, 1), sq(2, 2), sq(1, 2)],
    );
    assert_eq!(g.outcome(&col), Some(Outcome::Win(PlayerId::SECOND)));
    let diag = play(&g, &[sq(0, 0), sq(1, 0), sq(1, 1), sq(2, 0), sq(2, 2)]);
    assert_eq!(g.outcome(&diag), Some(Outcome::Win(PlayerId::FIRST)));
    let anti = play(&g, &[sq(2, 0), sq(0, 0), sq(1, 1), sq(1, 0), sq(0, 2)]);
    assert_eq!(g.outcome(&anti), Some(Outcome::Win(PlayerId::FIRST)));
}

#[test]
fn full_board_without_line_is_a_draw() {
    // X O X / X O O / O X X
    let g = game();
    let state = play(
        &g,
        &[
            sq(0, 2),
            sq(1, 2),
            sq(2, 2),
            sq(1, 1),
            sq(0, 1),
            sq(2, 1),
            sq(1, 0),
            sq(0, 0),
            sq(2, 0),
        ],
    );
    assert_eq!(
        g.outcome(&state),
        Some(Outcome::Draw(DrawReason::BoardFull))
    );
    assert!(g.legal_moves(&state).is_empty());
}

#[test]
fn no_moves_after_a_win_and_try_apply_rejects_them() {
    let g = game();
    let won = play(&g, &[sq(0, 0), sq(0, 1), sq(1, 0), sq(1, 1), sq(2, 0)]);
    assert!(g.legal_moves(&won).is_empty());
    assert_eq!(g.try_apply(&won, &sq(2, 2)), Err(MoveError::GameOver));
}

#[test]
fn try_apply_rejects_illegal_moves() {
    let g = game();
    let state = play(&g, &[sq(1, 1)]);
    assert_eq!(
        g.try_apply(&state, &sq(1, 1)),
        Err(MoveError::Illegal),
        "occupied"
    );
    assert_eq!(
        g.try_apply(&state, &sq(5, 5)),
        Err(MoveError::Illegal),
        "off the board"
    );
}

#[test]
fn every_game_ends_and_has_moves_until_then() {
    // Plays many seeded random games and checks the outcome/legal-move contract.
    let g = game();
    let mut rng = SplitMix64::new(7);
    for _ in 0..200 {
        let mut state = g.initial_state();
        while g.outcome(&state).is_none() {
            let moves = g.legal_moves(&state);
            assert!(!moves.is_empty());
            let pick = (rng.next_u64() % moves.len() as u64) as usize;
            state = g
                .try_apply(&state, &moves[pick])
                .expect("generated moves are legal");
        }
        assert!(g.legal_moves(&state).is_empty());
    }
}

// --- Hashing -----------------------------------------------------------------------------

#[test]
fn incremental_hash_matches_full_recomputation() {
    let g = game();
    let mut rng = SplitMix64::new(42);
    for _ in 0..100 {
        let mut state = g.initial_state();
        while g.outcome(&state).is_none() {
            assert_eq!(g.state_hash(&state), g.full_hash(&state));
            let moves = g.legal_moves(&state);
            let pick = (rng.next_u64() % moves.len() as u64) as usize;
            state = g.apply(&state, &moves[pick]);
        }
        assert_eq!(g.state_hash(&state), g.full_hash(&state));
    }
}

#[test]
fn transpositions_have_equal_hashes() {
    let g = game();
    let a = play(&g, &[sq(0, 0), sq(1, 1), sq(2, 2)]);
    let b = play(&g, &[sq(2, 2), sq(1, 1), sq(0, 0)]);
    assert_eq!(a, b);
    assert_eq!(g.state_hash(&a), g.state_hash(&b));
}

#[test]
fn different_positions_have_different_hashes() {
    let g = game();
    let mut seen = std::collections::HashMap::new();
    let mut frontier = vec![g.initial_state()];
    while let Some(state) = frontier.pop() {
        let hash = g.state_hash(&state);
        if let Some(existing) = seen.insert(hash, state.clone()) {
            assert_eq!(existing, state, "hash collision between distinct positions");
            continue;
        }
        for mv in g.legal_moves(&state) {
            frontier.push(g.apply(&state, &mv));
        }
    }
    // All reachable tic-tac-toe positions, each with its own hash.
    assert_eq!(seen.len(), 5478);
}

#[test]
fn side_to_move_is_part_of_the_hash() {
    let g = game();
    let mut state = play(&g, &[sq(1, 1)]);
    let hash = g.state_hash(&state);
    state.to_move = PlayerId::FIRST;
    assert_ne!(g.full_hash(&state), hash);
}

#[test]
fn hash_is_stable_across_runs_and_machines() {
    // Golden values: these must never change, or saved transposition data and netplay peers
    // on different builds would disagree.
    let g = game();
    assert_eq!(g.state_hash(&g.initial_state()), StateHash(0));
    let state = play(&g, &[sq(1, 1), sq(0, 0)]);
    assert_eq!(g.state_hash(&state), StateHash(GOLDEN_HASH));
}

const GOLDEN_HASH: u64 = 0x3FA7_8ED3_A451_49BE;

// --- GameRecord --------------------------------------------------------------------------

#[test]
fn record_push_undo_redo() {
    let g = game();
    let mut record = GameRecord::new(&g);
    assert!(record.is_empty());
    assert!(!record.can_undo());

    let after = record.push(&g, sq(1, 1)).expect("legal");
    assert_eq!(after, play(&g, &[sq(1, 1)]));
    record.push(&g, sq(0, 0)).expect("legal");
    assert_eq!(record.cursor(), 2);

    assert!(record.undo());
    assert_eq!(record.current_state(&g), Ok(play(&g, &[sq(1, 1)])));
    assert_eq!(record.played(), &[sq(1, 1)]);
    assert_eq!(record.len(), 2, "the undone move is kept for redo");
    assert!(record.can_redo());

    assert!(record.redo());
    assert!(!record.redo());
    assert_eq!(
        record.current_state(&g),
        Ok(play(&g, &[sq(1, 1), sq(0, 0)]))
    );

    assert!(record.undo());
    assert!(record.undo());
    assert!(!record.undo());
    assert_eq!(record.current_state(&g), Ok(g.initial_state()));
}

#[test]
fn pushing_after_undo_discards_the_redo_tail() {
    let g = game();
    let mut record = GameRecord::new(&g);
    record.push(&g, sq(1, 1)).expect("legal");
    record.push(&g, sq(0, 0)).expect("legal");
    record.undo();
    record.push(&g, sq(2, 2)).expect("legal");
    assert_eq!(record.moves(), &[sq(1, 1), sq(2, 2)]);
    assert!(!record.can_redo());
}

#[test]
fn illegal_push_leaves_the_record_unchanged() {
    let g = game();
    let mut record = GameRecord::new(&g);
    record.push(&g, sq(1, 1)).expect("legal");
    let before = record.clone();
    assert_eq!(
        record.push(&g, sq(1, 1)),
        Err(RecordError::IllegalMove {
            index: 1,
            source: MoveError::Illegal
        })
    );
    assert_eq!(record, before);
}

#[test]
fn replay_to_index() {
    let g = game();
    let moves = [sq(1, 1), sq(0, 0), sq(2, 2), sq(0, 2), sq(0, 1)];
    let mut record = GameRecord::new(&g);
    for mv in moves {
        record.push(&g, mv).expect("legal");
    }
    let states = record.replay(&g).expect("valid record");
    assert_eq!(states.len(), moves.len() + 1);
    for (i, state) in states.iter().enumerate() {
        assert_eq!(record.state_at(&g, i).as_ref(), Ok(state));
        assert_eq!(state, &play(&g, &moves[..i]));
    }

    record.seek(2).expect("in range");
    assert_eq!(record.cursor(), 2);
    assert_eq!(record.current_state(&g), Ok(play(&g, &moves[..2])));
    assert!(record.redo());
    assert_eq!(record.cursor(), 3);

    assert_eq!(
        record.seek(6),
        Err(RecordError::IndexOutOfRange { index: 6, len: 5 })
    );
    assert_eq!(
        record.state_at(&g, 9),
        Err(RecordError::IndexOutOfRange { index: 9, len: 5 })
    );
}

#[test]
fn record_rejects_a_game_with_other_rules() {
    let g = game();
    let other = TicTacToe::new(TicTacToeRules { size: 4 }).expect("valid");
    let mut record = GameRecord::new(&g);
    assert_eq!(
        record.current_state(&other),
        Err(RecordError::RulesMismatch)
    );
    assert_eq!(
        record.push(&other, sq(0, 0)),
        Err(RecordError::RulesMismatch)
    );
}

#[test]
fn record_serde_round_trip_and_tamper_detection() {
    let g = game();
    let mut record = GameRecord::new(&g);
    for mv in [sq(1, 1), sq(0, 0), sq(2, 2)] {
        record.push(&g, mv).expect("legal");
    }
    record.undo();

    let json = serde_json::to_string(&record).expect("serializes");
    let loaded: GameRecord<TicTacToe> = serde_json::from_str(&json).expect("deserializes");
    assert_eq!(loaded, record);
    assert_eq!(loaded.current_state(&g), record.current_state(&g));

    // A save file whose second move repeats the first square is caught on replay.
    let tampered = json.replacen(r#"{"col":0,"row":0}"#, r#"{"col":1,"row":1}"#, 1);
    let tampered: GameRecord<TicTacToe> = serde_json::from_str(&tampered).expect("deserializes");
    assert_eq!(
        tampered.replay(&g),
        Err(RecordError::IllegalMove {
            index: 1,
            source: MoveError::Illegal
        })
    );
}

// --- PlayerController --------------------------------------------------------------------

/// Plays a fixed list of moves, one per poll, after waiting `delay` polls.
struct Scripted {
    moves: Vec<Cell>,
    delay: u32,
    waited: u32,
    observed: usize,
}

impl PlayerController<TicTacToe> for Scripted {
    fn poll(&mut self, _: &TicTacToe, _: &TicTacToeState) -> ControllerPoll<Cell> {
        if self.waited < self.delay {
            self.waited += 1;
            return ControllerPoll::Pending;
        }
        self.waited = 0;
        if self.moves.is_empty() {
            ControllerPoll::Resign
        } else {
            ControllerPoll::Ready(self.moves.remove(0))
        }
    }

    fn observe(&mut self, _: &TicTacToe, _: &TicTacToeState, _: &Cell, _: PlayerId) {
        self.observed += 1;
    }

    fn cancel(&mut self) {
        self.waited = 0;
    }
}

/// A minimal session loop: polls the seat to move each "frame" and validates every move.
fn run(
    g: &TicTacToe,
    seats: &mut [Scripted; 2],
    frames: usize,
) -> (GameRecord<TicTacToe>, Option<Outcome>, usize) {
    let mut record = GameRecord::new(g);
    let mut state = g.initial_state();
    let mut rejected = 0;
    for _ in 0..frames {
        if let Some(outcome) = g.outcome(&state) {
            return (record, Some(outcome), rejected);
        }
        let seat = g.current_player(&state);
        let Some(controller) = seats.get_mut(usize::from(seat.index())) else {
            break;
        };
        match controller.poll(g, &state) {
            ControllerPoll::Pending => {}
            ControllerPoll::Ready(mv) => match record.push(g, mv) {
                Ok(next) => {
                    for c in seats.iter_mut() {
                        c.observe(g, &state, &mv, seat);
                    }
                    state = next;
                }
                Err(_) => rejected += 1,
            },
            ControllerPoll::Resign => {
                return (
                    record,
                    Some(Outcome::Win(seat.next(g.player_count()))),
                    rejected,
                );
            }
            ControllerPoll::Failed(_) => break,
        }
    }
    (record, None, rejected)
}

#[test]
fn controllers_are_polled_and_their_moves_validated() {
    let g = game();
    let mut seats = [
        Scripted {
            moves: vec![sq(0, 0), sq(1, 0), sq(2, 0)],
            delay: 2,
            waited: 0,
            observed: 0,
        },
        // The second seat first tries to play on an occupied square: it is rejected.
        Scripted {
            moves: vec![sq(0, 0), sq(0, 1), sq(1, 1)],
            delay: 0,
            waited: 0,
            observed: 0,
        },
    ];
    let (record, outcome, rejected) = run(&g, &mut seats, 100);
    assert_eq!(rejected, 1);
    assert_eq!(outcome, Some(Outcome::Win(PlayerId::FIRST)));
    assert_eq!(
        record.moves(),
        &[sq(0, 0), sq(0, 1), sq(1, 0), sq(1, 1), sq(2, 0)]
    );
    assert!(seats.iter().all(|s| s.observed == 5));
}

#[test]
fn resigning_hands_the_win_to_the_opponent() {
    let g = game();
    let mut seats = [
        Scripted {
            moves: vec![],
            delay: 0,
            waited: 0,
            observed: 0,
        },
        Scripted {
            moves: vec![],
            delay: 0,
            waited: 0,
            observed: 0,
        },
    ];
    let (_, outcome, _) = run(&g, &mut seats, 10);
    assert_eq!(outcome, Some(Outcome::Win(PlayerId::SECOND)));
}

#[test]
fn cancel_resets_pending_work() {
    let g = game();
    let state = g.initial_state();
    let mut c = Scripted {
        moves: vec![sq(1, 1)],
        delay: 2,
        waited: 0,
        observed: 0,
    };
    assert_eq!(c.poll(&g, &state), ControllerPoll::Pending);
    c.cancel();
    assert_eq!(c.poll(&g, &state), ControllerPoll::Pending);
    assert_eq!(c.poll(&g, &state), ControllerPoll::Pending);
    assert_eq!(c.poll(&g, &state), ControllerPoll::Ready(sq(1, 1)));
}

#[test]
fn games_offer_no_claimable_draw_by_default() {
    let game = game();
    let state = game.initial_state();
    assert_eq!(game.claimable_draw(&state), None);
}

// --- GridGame ----------------------------------------------------------------------------

/// The board view of the test game.
#[cfg(feature = "grid")]
mod grid_view {
    use super::{Cell, TicTacToe, TicTacToeState, game, play, sq};
    use crate::{
        BoardSize, Game, GridGame, InputStatus, MovePath, PieceFlags, PieceKind, PieceView,
        PlayerId, Square,
    };

    fn at(col: u8, row: u8) -> Square {
        Square::new(col, row)
    }

    impl GridGame for TicTacToe {
        fn board_size(&self) -> BoardSize {
            BoardSize::new(self.rules.size, self.rules.size)
        }

        fn piece_at(&self, state: &TicTacToeState, square: Square) -> Option<PieceView> {
            let owner = (*state
                .cells
                .get(self.index_of(sq(square.col, square.row))?)?)?;
            Some(PieceView {
                kind: PieceKind(u16::from(owner.index())),
                owner,
                flags: PieceFlags::NONE,
            })
        }

        fn move_path(&self, _state: &TicTacToeState, mv: &Cell) -> MovePath {
            MovePath {
                origin: None,
                waypoints: vec![at(mv.col, mv.row)],
                ..MovePath::default()
            }
        }

        fn piece_name(&self, kind: PieceKind) -> String {
            if kind.0 == 0 {
                "X".to_owned()
            } else {
                "O".to_owned()
            }
        }
    }

    #[test]
    fn grid_view_of_the_board() {
        let g = game();
        assert_eq!(g.board_size(), BoardSize::new(3, 3));
        assert!(g.is_playable(at(2, 2)));
        assert!(!g.is_playable(at(3, 0)));
        let state = play(&g, &[sq(1, 1), sq(0, 2)]);
        let x = g.piece_at(&state, at(1, 1)).expect("X is there");
        assert_eq!(x.owner, PlayerId::FIRST);
        assert_eq!(g.piece_name(x.kind), "X");
        assert_eq!(
            g.piece_at(&state, at(0, 2)).map(|p| p.owner),
            Some(PlayerId::SECOND)
        );
        assert_eq!(g.piece_at(&state, at(0, 0)), None);
        assert_eq!(g.piece_at(&state, at(7, 7)), None);
    }

    #[test]
    fn drop_moves_have_no_origin() {
        let g = game();
        let path = g.move_path(&g.initial_state(), &sq(2, 1));
        assert_eq!(path.origin, None);
        assert_eq!(path.destination(), Some(at(2, 1)));
        assert!(path.captured.is_empty());
        assert!(!g.needs_choice(&g.initial_state(), &sq(2, 1)));
    }

    #[test]
    fn input_matching() {
        let g = game();
        let state = play(&g, &[sq(1, 1)]);

        let nothing = g.match_input(&state, &[]);
        assert_eq!(nothing.status(), InputStatus::Partial);
        assert_eq!(nothing.next_squares.len(), 8);
        assert!(!nothing.next_squares.contains(&at(1, 1)));

        let click = g.match_input(&state, &[at(0, 0)]);
        assert_eq!(click.status(), InputStatus::Ready(&sq(0, 0)));

        assert_eq!(
            g.match_input(&state, &[at(1, 1)]).status(),
            InputStatus::Invalid
        );
        assert_eq!(g.moves_consistent_with(&state, &[at(2, 2)]), vec![sq(2, 2)]);
    }

    #[test]
    fn board_hooks_default_to_squares_letters_and_numbers() {
        let game = game();
        let state = game.initial_state();
        assert_eq!(
            (game.col_label(2), game.row_label(2)),
            ("c".into(), "3".into())
        );
        assert_eq!(game.move_text(&state, &sq(1, 2)), "b3");
        assert_eq!(game.ending_text(&state, &|p| p.to_string()), None);
        // No reserves: entering a square plays, and nothing can be picked beside the board.
        assert!(game.reserve_kinds().is_empty());
        assert_eq!(game.reserve_count(&state, PlayerId::FIRST, PieceKind(0)), 0);
        assert_eq!(game.reserve_kind(&state, &sq(1, 2)), None);
        assert_eq!(game.match_input(&state, &[at(1, 2)]).candidates, [sq(1, 2)]);
        let picked = game.match_reserve_input(&state, PieceKind(0), &[]);
        assert!(picked.candidates.is_empty());
    }
}
