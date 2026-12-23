//! The [`GridGame`] extension trait: everything a program needs to draw the
//! board and to turn clicks into moves.

use serde::{Deserialize, Serialize};

use crate::{Game, PlayerId};

/// A square on a rectangular board. `(0, 0)` is the bottom-left square as seen by the first
/// player; the renderer may flip the board for display.
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, Serialize, Deserialize,
)]
pub struct Square {
    /// The column, counted from the left (a chess file).
    pub col: u8,
    /// The row, counted from the bottom (a chess rank).
    pub row: u8,
}

impl Square {
    /// Creates a square from its column and row.
    #[must_use]
    pub const fn new(col: u8, row: u8) -> Self {
        Square { col, row }
    }
}

/// The dimensions of a board.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct BoardSize {
    /// The number of columns.
    pub cols: u8,
    /// The number of rows.
    pub rows: u8,
}

impl BoardSize {
    /// Creates a board size.
    #[must_use]
    pub const fn new(cols: u8, rows: u8) -> Self {
        BoardSize { cols, rows }
    }

    /// Whether `square` lies on the board.
    #[must_use]
    pub const fn contains(self, square: Square) -> bool {
        square.col < self.cols && square.row < self.rows
    }

    /// The row-major index of `square` (`row * cols + col`), or `None` if it is off the board.
    #[must_use]
    pub fn index_of(self, square: Square) -> Option<usize> {
        self.contains(square)
            .then(|| usize::from(square.row) * usize::from(self.cols) + usize::from(square.col))
    }

    /// Every square of the board, row by row from the bottom.
    pub fn squares(self) -> impl Iterator<Item = Square> {
        (0..self.rows).flat_map(move |row| (0..self.cols).map(move |col| Square::new(col, row)))
    }
}

/// A game-defined piece type (man, king, queen, ...). The numbering belongs to the game.
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, Serialize, Deserialize,
)]
pub struct PieceKind(pub u16);

/// Display flags of a piece, as a small bit set.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct PieceFlags(u8);

impl PieceFlags {
    /// No flags.
    pub const NONE: PieceFlags = PieceFlags(0);
    /// The piece is crowned (a checkers king).
    pub const CROWNED: PieceFlags = PieceFlags(1);
    /// The piece has been promoted from another kind (shown with a marker in some variants).
    pub const PROMOTED: PieceFlags = PieceFlags(1 << 1);

    /// Whether every flag in `other` is set.
    #[must_use]
    pub const fn contains(self, other: PieceFlags) -> bool {
        self.0 & other.0 == other.0
    }

    /// The union of both flag sets.
    #[must_use]
    pub const fn union(self, other: PieceFlags) -> PieceFlags {
        PieceFlags(self.0 | other.0)
    }

    /// The raw bits.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }
}

/// What the renderer needs to know about the piece on a square.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct PieceView {
    /// The piece type.
    pub kind: PieceKind,
    /// The player who owns the piece.
    pub owner: PlayerId,
    /// Display flags such as [`PieceFlags::CROWNED`].
    pub flags: PieceFlags,
}

/// How a move looks on the board, for highlighting, animation and input matching.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct MovePath {
    /// The square the moving piece starts on, or `None` if the piece enters from outside the
    /// board (a connect-four drop).
    pub origin: Option<Square>,
    /// Every square the moving piece lands on, in order; the last one is its destination.
    pub waypoints: Vec<Square>,
    /// Squares whose pieces are captured (not necessarily a waypoint: en passant).
    pub captured: Vec<Square>,
    /// Other squares that change (the rook's squares when castling).
    pub affected: Vec<Square>,
}

impl MovePath {
    /// The squares a user enters to play the move: the origin, if any, then the waypoints.
    pub fn input_squares(&self) -> impl Iterator<Item = Square> + '_ {
        self.origin
            .into_iter()
            .chain(self.waypoints.iter().copied())
    }

    /// Where the moving piece ends up.
    #[must_use]
    pub fn destination(&self) -> Option<Square> {
        self.waypoints.last().copied().or(self.origin)
    }
}

/// How one option of a player choice is presented (for example "Queen" when promoting).
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct ChoiceOption {
    /// The text shown for this option.
    pub label: String,
    /// A piece to draw for this option, if any.
    pub piece: Option<PieceView>,
}

/// Something on the board the players should notice, such as a king in check, with the
/// pieces that cause it and why. A renderer can mark `target`, ring every source, draw
/// a line from each source to the target, and show `message`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BoardAlert {
    /// The square in danger (the king in check).
    pub target: Square,
    /// The pieces that threaten it (the checking pieces).
    pub sources: Vec<Square>,
    /// One sentence saying who threatens what ("White is in check from the queen on h5.").
    pub message: String,
}

/// A move the user can pick when several moves share the same input.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MoveChoice<M> {
    /// The move this option plays.
    pub mv: M,
    /// How to present it.
    pub option: ChoiceOption,
}

/// The legal moves consistent with what the user has entered so far.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InputMatch<M> {
    /// Every legal move consistent with the entered squares.
    pub candidates: Vec<M>,
    /// Squares that continue at least one candidate, sorted and without duplicates. The UI
    /// highlights these.
    pub next_squares: Vec<Square>,
    /// Candidates whose input ends exactly at the last entered square, with their presentation.
    pub complete: Vec<MoveChoice<M>>,
}

/// What the UI should do with an [`InputMatch`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InputStatus<'a, M> {
    /// No legal move fits: the UI clears the selection.
    Invalid,
    /// The input can still be extended (highlight [`InputMatch::next_squares`]). Some moves
    /// may already be complete; after a drag ends, a UI should play them (asking if several)
    /// because the drop names a destination.
    Partial,
    /// Exactly one move fits and nothing extends it: play it.
    Ready(&'a M),
    /// Several moves end here (promotion pieces, or different jump routes): ask the player.
    NeedsChoice(&'a [MoveChoice<M>]),
}

impl<M> InputMatch<M> {
    /// Classifies the match.
    #[must_use]
    pub fn status(&self) -> InputStatus<'_, M> {
        if self.candidates.is_empty() {
            return InputStatus::Invalid;
        }
        if !self.next_squares.is_empty() {
            return InputStatus::Partial;
        }
        match self.complete.as_slice() {
            [] => InputStatus::Partial,
            [only] => InputStatus::Ready(&only.mv),
            several => InputStatus::NeedsChoice(several),
        }
    }
}

/// Where `entered` matches inside `input`: `Some(None)` for an empty entry, `Some(Some(i))`
/// when the last entered square matched `input[i]`, and `None` when it does not match.
fn match_position(input: &[Square], entered: &[Square]) -> Option<Option<usize>> {
    let (first, rest) = match entered.split_first() {
        None => return Some(None),
        Some(split) => split,
    };
    if input.first() != Some(first) {
        return None;
    }
    let mut position = 0;
    for square in rest {
        let offset = input
            .get(position + 1..)?
            .iter()
            .position(|s| s == square)?;
        position += 1 + offset;
    }
    Some(Some(position))
}

/// Matches entered squares against moves and their paths. This is the pure core of
/// [`GridGame::match_input`]; `choice` presents a complete move.
pub fn match_input<M>(
    moves: impl IntoIterator<Item = (M, MovePath)>,
    entered: &[Square],
    mut choice: impl FnMut(&M, &MovePath) -> ChoiceOption,
) -> InputMatch<M>
where
    M: Clone,
{
    let mut result = InputMatch {
        candidates: Vec::new(),
        next_squares: Vec::new(),
        complete: Vec::new(),
    };
    for (mv, path) in moves {
        let input: Vec<Square> = path.input_squares().collect();
        let Some(position) = match_position(&input, entered) else {
            continue;
        };
        // Before anything is entered only a first square can be clicked; afterwards any later
        // square can, so a drag may skip intermediate waypoints.
        match position {
            None => result.next_squares.extend(input.first()),
            Some(p) => result
                .next_squares
                .extend(input.get(p + 1..).unwrap_or_default()),
        }
        if position.is_some_and(|p| p + 1 == input.len()) {
            let option = choice(&mv, &path);
            result.complete.push(MoveChoice {
                mv: mv.clone(),
                option,
            });
        }
        result.candidates.push(mv);
    }
    result.next_squares.sort_unstable();
    result.next_squares.dedup();
    result
}

/// The default name of a square: a letter for the column and a 1-based row, like `"c3"`.
#[must_use]
pub fn algebraic_name(square: Square) -> String {
    if square.col < 26 {
        format!(
            "{}{}",
            char::from(b'a' + square.col),
            u16::from(square.row) + 1
        )
    } else {
        format!("c{}r{}", square.col, square.row)
    }
}

/// A game played on a rectangular grid of squares.
///
/// A program can write its drawing and its input against this trait alone. A new grid game then
/// needs no UI code.
///
/// Such a UI never looks inside a game's `State` or `Move`. It draws the board from
/// [`GridGame::board_size`], [`GridGame::is_playable`] and [`GridGame::piece_at`], animates
/// moves from [`MovePath`], and turns clicks and drags into moves with
/// [`GridGame::match_input`].
///
/// # Input model
///
/// The *input sequence* of a move is its origin square (if it has one) followed by its
/// waypoints. The squares the user has entered so far match a move when they are an ordered
/// subsequence of that sequence starting at its first square. One rule therefore covers
/// clicking hop by hop through a multi-jump, dragging a piece straight to its final square,
/// and clicking a piece then its final square. Moves with no origin (a connect-four drop) start
/// at their first waypoint, so their landing squares are highlighted before anything is clicked.
///
/// # Reserves
///
/// A game may let players hold pieces beside the board and drop them onto it (captured pieces
/// that change sides). It names them with [`GridGame::reserve_kinds`] and
/// [`GridGame::reserve_count`], and says which moves are such drops with
/// [`GridGame::reserve_kind`]. The user picks the piece from the reserve first, so these moves
/// are matched by [`GridGame::match_reserve_input`] and never by [`GridGame::match_input`].
pub trait GridGame: Game {
    /// The board dimensions.
    fn board_size(&self) -> BoardSize;

    /// Whether pieces can ever stand on `square` (only the dark squares in checkers).
    /// Defaults to every square on the board.
    fn is_playable(&self, square: Square) -> bool {
        self.board_size().contains(square)
    }

    /// The piece on `square` in `state`, if any.
    fn piece_at(&self, state: &Self::State, square: Square) -> Option<PieceView>;

    /// How `mv` looks on the board when played from `state`.
    fn move_path(&self, state: &Self::State, mv: &Self::Move) -> MovePath;

    /// How `mv` is presented when it is one of several moves sharing the same input, such as
    /// a promotion piece. Returns `None` for moves that need no player choice.
    fn move_choice(&self, state: &Self::State, mv: &Self::Move) -> Option<ChoiceOption> {
        let _ = (state, mv);
        None
    }

    /// A short name for a piece kind, used for labels and fallback rendering.
    fn piece_name(&self, kind: PieceKind) -> String {
        format!("piece {}", kind.0)
    }

    /// The name of a square, used in move lists and choice labels. Defaults to `"a1"` style.
    fn square_name(&self, square: Square) -> String {
        algebraic_name(square)
    }

    /// The label of board column `col` at the board's edge. Defaults to letters, `a` for
    /// column 0.
    fn col_label(&self, col: u8) -> String {
        algebraic_name(Square::new(col, 0))
            .chars()
            .take_while(|c| c.is_alphabetic())
            .collect()
    }

    /// The label of board row `row` at the board's edge. Defaults to numbers, `1` for row 0.
    fn row_label(&self, row: u8) -> String {
        (u16::from(row) + 1).to_string()
    }

    /// `mv`, played from `before`, as the move list shows it. Defaults to the names of its
    /// squares: `"11-15"`, or `"15x24x31"` for a capture. Games with their own notation
    /// (naming the piece, a drop or a promotion) override this.
    fn move_text(&self, before: &Self::State, mv: &Self::Move) -> String {
        let path = self.move_path(before, mv);
        let separator = if path.captured.is_empty() { "-" } else { "x" };
        path.input_squares()
            .map(|s| self.square_name(s))
            .collect::<Vec<_>>()
            .join(separator)
    }

    /// Why the rules ended the game in `state`, as one sentence, for games that can be won
    /// or drawn in several ways; `name` gives a player's display name. Only asked once
    /// [`outcome`](Game::outcome) is `Some`. Defaults to `None`: the UI then uses its own
    /// wording for the outcome.
    fn ending_text(
        &self,
        state: &Self::State,
        name: &dyn Fn(PlayerId) -> String,
    ) -> Option<String> {
        let _ = (state, name);
        None
    }

    /// The piece kinds a player may hold in reserve beside the board, in display order.
    /// Defaults to none: the game has no reserves.
    fn reserve_kinds(&self) -> &[PieceKind] {
        &[]
    }

    /// How many pieces of `kind` `player` holds in reserve. Must not panic on a malformed
    /// state.
    fn reserve_count(&self, state: &Self::State, player: PlayerId, kind: PieceKind) -> u8 {
        let _ = (state, player, kind);
        0
    }

    /// The kind of piece `mv` takes from the mover's reserve, or `None` when it takes none.
    /// Such a move has no [`MovePath::origin`].
    fn reserve_kind(&self, state: &Self::State, mv: &Self::Move) -> Option<PieceKind> {
        let _ = (state, mv);
        None
    }

    /// What the players should notice in `state`, such as a king in check and the pieces
    /// giving it. Defaults to nothing. Must not panic on a malformed state.
    fn alerts(&self, state: &Self::State) -> Vec<BoardAlert> {
        let _ = state;
        Vec::new()
    }

    /// Whether `mv` needs the player to choose between options, for example a promotion piece.
    fn needs_choice(&self, state: &Self::State, mv: &Self::Move) -> bool {
        self.move_choice(state, mv).is_some()
    }

    /// The legal moves of `state` consistent with the squares entered so far. The matching rule
    /// is explained at [`GridGame`](GridGame#input-model). Moves from the reserve are left
    /// out: the user picks the piece first, see
    /// [`match_reserve_input`](GridGame::match_reserve_input).
    fn match_input(&self, state: &Self::State, entered: &[Square]) -> InputMatch<Self::Move> {
        match_moves(self, state, None, entered)
    }

    /// The legal moves of `state` that take a piece of `kind` from the mover's reserve and are
    /// consistent with the squares entered since it was picked. With nothing entered,
    /// [`InputMatch::next_squares`] are the squares it can be dropped on.
    fn match_reserve_input(
        &self,
        state: &Self::State,
        kind: PieceKind,
        entered: &[Square],
    ) -> InputMatch<Self::Move> {
        match_moves(self, state, Some(kind), entered)
    }

    /// The legal moves of `state` still consistent with the squares entered so far.
    fn moves_consistent_with(&self, state: &Self::State, entered: &[Square]) -> Vec<Self::Move> {
        self.match_input(state, entered).candidates
    }
}

/// Matches `entered` against the legal moves of `state` that take `reserve` from the mover's
/// reserve (`None`: the moves that take nothing from it).
fn match_moves<G: GridGame>(
    game: &G,
    state: &G::State,
    reserve: Option<PieceKind>,
    entered: &[Square],
) -> InputMatch<G::Move> {
    let moves = game
        .legal_moves(state)
        .into_iter()
        .filter(|mv| game.reserve_kind(state, mv) == reserve)
        .map(|mv| {
            let path = game.move_path(state, &mv);
            (mv, path)
        });
    match_input(moves, entered, |mv, path| {
        game.move_choice(state, mv).unwrap_or_else(|| ChoiceOption {
            label: path
                .input_squares()
                .map(|s| game.square_name(s))
                .collect::<Vec<_>>()
                .join("-"),
            piece: None,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sq(col: u8, row: u8) -> Square {
        Square::new(col, row)
    }

    fn path(origin: Option<Square>, waypoints: &[Square]) -> MovePath {
        MovePath {
            origin,
            waypoints: waypoints.to_vec(),
            ..MovePath::default()
        }
    }

    fn label(_: &&str, p: &MovePath) -> ChoiceOption {
        let names: Vec<String> = p.input_squares().map(algebraic_name).collect();
        ChoiceOption {
            label: names.join("-"),
            piece: None,
        }
    }

    /// A checkers double jump and a single step from the same piece.
    fn checkers_moves() -> Vec<(&'static str, MovePath)> {
        vec![
            ("double", path(Some(sq(2, 0)), &[sq(4, 2), sq(6, 4)])),
            ("step", path(Some(sq(2, 0)), &[sq(1, 1)])),
            ("other", path(Some(sq(4, 0)), &[sq(5, 1)])),
        ]
    }

    #[test]
    fn empty_input_highlights_first_squares() {
        let m = match_input(checkers_moves(), &[], label);
        assert_eq!(m.candidates.len(), 3);
        assert_eq!(m.next_squares, vec![sq(2, 0), sq(4, 0)]);
        assert!(m.complete.is_empty());
        assert_eq!(m.status(), InputStatus::Partial);
    }

    #[test]
    fn clicking_hop_by_hop_through_a_multi_jump() {
        let m = match_input(checkers_moves(), &[sq(2, 0)], label);
        assert_eq!(m.candidates, vec!["double", "step"]);
        assert_eq!(m.next_squares, vec![sq(1, 1), sq(4, 2), sq(6, 4)]);

        let m = match_input(checkers_moves(), &[sq(2, 0), sq(4, 2)], label);
        assert_eq!(m.candidates, vec!["double"]);
        assert_eq!(m.status(), InputStatus::Partial);

        let m = match_input(checkers_moves(), &[sq(2, 0), sq(4, 2), sq(6, 4)], label);
        assert_eq!(m.status(), InputStatus::Ready(&"double"));
    }

    #[test]
    fn dragging_straight_to_the_final_square() {
        let m = match_input(checkers_moves(), &[sq(2, 0), sq(6, 4)], label);
        assert_eq!(m.status(), InputStatus::Ready(&"double"));
    }

    #[test]
    fn unmatched_input_is_invalid() {
        let m = match_input(checkers_moves(), &[sq(2, 0), sq(3, 3)], label);
        assert_eq!(m.status(), InputStatus::Invalid);
        let m = match_input(checkers_moves(), &[sq(7, 7)], label);
        assert_eq!(m.status(), InputStatus::Invalid);
        // Waypoints must be entered in order.
        let m = match_input(checkers_moves(), &[sq(2, 0), sq(6, 4), sq(4, 2)], label);
        assert_eq!(m.status(), InputStatus::Invalid);
    }

    #[test]
    fn promotion_needs_a_choice() {
        let from = sq(4, 6);
        let to = sq(4, 7);
        let moves = vec![
            ("=Q", path(Some(from), &[to])),
            ("=N", path(Some(from), &[to])),
        ];
        let m = match_input(moves, &[from, to], |mv: &&str, _| ChoiceOption {
            label: mv.to_string(),
            piece: None,
        });
        match m.status() {
            InputStatus::NeedsChoice(options) => {
                let labels: Vec<&str> = options.iter().map(|c| c.option.label.as_str()).collect();
                assert_eq!(labels, vec!["=Q", "=N"]);
            }
            other => panic!("expected a choice, got {other:?}"),
        }
    }

    #[test]
    fn two_jump_routes_to_one_square_need_a_choice() {
        let moves = vec![
            ("left", path(Some(sq(2, 0)), &[sq(0, 2), sq(2, 4)])),
            ("right", path(Some(sq(2, 0)), &[sq(4, 2), sq(2, 4)])),
        ];
        let m = match_input(moves.clone(), &[sq(2, 0), sq(2, 4)], label);
        match m.status() {
            InputStatus::NeedsChoice(options) => {
                assert_eq!(options[0].option.label, "c1-a3-c5");
                assert_eq!(options[1].option.label, "c1-e3-c5");
            }
            other => panic!("expected a choice, got {other:?}"),
        }
        // Clicking the intermediate square resolves it without a choice.
        let m = match_input(moves, &[sq(2, 0), sq(4, 2), sq(2, 4)], label);
        assert_eq!(m.status(), InputStatus::Ready(&"right"));
    }

    #[test]
    fn drops_without_origin_start_at_the_landing_square() {
        let moves = vec![
            ("col0", path(None, &[sq(0, 0)])),
            ("col1", path(None, &[sq(1, 2)])),
        ];
        let m = match_input(moves.clone(), &[], label);
        assert_eq!(m.next_squares, vec![sq(0, 0), sq(1, 2)]);
        let m = match_input(moves, &[sq(1, 2)], label);
        assert_eq!(m.status(), InputStatus::Ready(&"col1"));
    }

    #[test]
    fn move_path_helpers() {
        let p = MovePath {
            origin: Some(sq(4, 0)),
            waypoints: vec![sq(6, 0)],
            captured: vec![],
            affected: vec![sq(7, 0), sq(5, 0)],
        };
        assert_eq!(p.destination(), Some(sq(6, 0)));
        assert_eq!(
            p.input_squares().collect::<Vec<_>>(),
            vec![sq(4, 0), sq(6, 0)]
        );
        assert_eq!(MovePath::default().destination(), None);
    }

    #[test]
    fn board_size_helpers() {
        let size = BoardSize::new(3, 2);
        assert!(size.contains(sq(2, 1)));
        assert!(!size.contains(sq(3, 0)));
        assert_eq!(size.index_of(sq(1, 1)), Some(4));
        assert_eq!(size.index_of(sq(0, 2)), None);
        assert_eq!(size.squares().count(), 6);
    }

    #[test]
    fn piece_flags() {
        let flags = PieceFlags::NONE.union(PieceFlags::CROWNED);
        assert!(flags.contains(PieceFlags::CROWNED));
        assert!(!flags.contains(PieceFlags::PROMOTED));
        assert_eq!(flags.bits(), 1);
    }

    #[test]
    fn algebraic_names() {
        assert_eq!(algebraic_name(sq(0, 0)), "a1");
        assert_eq!(algebraic_name(sq(7, 7)), "h8");
        assert_eq!(algebraic_name(sq(30, 4)), "c30r4");
    }
}
