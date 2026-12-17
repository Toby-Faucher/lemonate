use crate::Piece;
use crate::PieceType;
use crate::bitboard::Bitboard;
use crate::types::Color;
use crate::types::Square;
use crate::types::castling::CastlingRights;

mod make_move;
pub use make_move::BoardState;

mod zobrist;
use zobrist::zobrist_piece_hash;

mod fen;

mod moves;
pub use moves::{Move, MoveType};

#[repr(align(64))]
#[derive(Clone, Debug)]
pub struct Board {
    piece_bitboards: [[Bitboard; 6]; 2],
    color_bitboard: [Bitboard; 2],
    all_pieces: Bitboard,

    side_to_move: Color,
    castling_rights: CastlingRights,
    en_passant_square: Option<Square>,
    halfmove_clock: u16,
    fullmove_number: u16,

    position_hash: u64,

    // Move history for make/unmake operations
    move_history: Option<Vec<(Move, BoardState)>>,

    // Saved en passant squares for null move restoration (fixed-size stack
    // supporting nested null moves with zero heap allocation).
    null_move_ep_stack: [Option<Square>; 130],
    null_move_ep_len: u8,

    mailbox: [Option<Piece>; 64],
}

impl Board {
    pub fn new() -> Self {
        Self {
            piece_bitboards: [[Bitboard::EMPTY; 6]; 2],
            color_bitboard: [Bitboard::EMPTY; 2],
            all_pieces: Bitboard::EMPTY,
            side_to_move: Color::White,
            castling_rights: CastlingRights::all(),
            en_passant_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            position_hash: 0,
            move_history: None,
            null_move_ep_stack: [None; 130],
            null_move_ep_len: 0,
            mailbox: [None; 64],
        }
    }

    pub fn starting_position() -> Self {
        Self::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap()
    }

    #[inline(always)]
    pub fn piece_at(&self, square: Square) -> Option<Piece> {
        debug_assert!(
            square.index() < 64,
            "square index out of range: {}",
            square.index()
        );
        // SAFETY: every Square is built from a board index 0..64 (checked above in debug builds).
        unsafe { *self.mailbox.get_unchecked(square.index()) }
    }

    pub fn place_piece(&mut self, square: Square, piece: Piece) {
        self.piece_bitboards[piece.color as usize][piece.piece_type as usize].set(square);

        self.color_bitboard[piece.color as usize].set(square);

        self.all_pieces.set(square);

        self.mailbox[square.index()] = Some(piece);

        self.position_hash ^= zobrist_piece_hash(square, piece);
    }

    pub fn all_pieces(&self) -> Bitboard {
        self.all_pieces
    }

    pub fn position_hash(&self) -> u64 {
        self.position_hash
    }

    /// The Zobrist hash computed from scratch from the board state. Make/unmake keep
    /// [`Board::position_hash`] up to date incrementally; tests compare the two.
    pub fn hash_from_scratch(&self) -> u64 {
        let mut hash = 0;
        for (index, piece) in self.mailbox.iter().enumerate() {
            if let Some(piece) = piece {
                hash ^= zobrist_piece_hash(Square::from_index(index), *piece);
            }
        }
        if self.side_to_move == Color::Black {
            hash ^= zobrist::zobrist_side_to_move_hash();
        }
        hash ^= self.castling_rights_hash();
        if let Some(ep) = self.en_passant_square {
            hash ^= zobrist::zobrist_en_passant_hash(Some(ep.file()));
        }
        hash
    }

    pub fn side_to_move(&self) -> Color {
        self.side_to_move
    }

    pub fn castling_rights(&self) -> CastlingRights {
        self.castling_rights
    }

    /// Plies since the last capture or pawn move (50-move rule counter).
    pub fn halfmove_clock(&self) -> u16 {
        self.halfmove_clock
    }

    /// Plies played since the start of the game, from the fullmove number
    /// and side to move (0 for White's first move).
    pub fn game_ply(&self) -> u32 {
        let black = u32::from(self.side_to_move == Color::Black);
        2 * u32::from(self.fullmove_number.saturating_sub(1)) + black
    }

    pub fn en_passant_square(&self) -> Option<Square> {
        self.en_passant_square
    }

    /// True when a `color` pawn stands on a file next to `sq`, on the same rank: after a double
    /// push to `sq`, that pawn could capture en passant.
    #[inline]
    pub(crate) fn pawn_beside(&self, sq: Square, color: Color) -> bool {
        let pawns = self.piece_bitboard(color, PieceType::Pawn);
        let (file, rank) = (sq.file(), sq.rank());
        (file > 0 && pawns.is_set(Square::from_coords(file - 1, rank)))
            || (file < 7 && pawns.is_set(Square::from_coords(file + 1, rank)))
    }

    pub fn piece_bitboard(&self, color: Color, piece_type: PieceType) -> Bitboard {
        self.piece_bitboards[color as usize][piece_type as usize]
    }

    pub fn color_bitboard(&self, color: Color) -> Bitboard {
        self.color_bitboard[color as usize]
    }

    /// Check if the side to move is in check.
    pub fn is_in_check(&self) -> bool {
        let color = self.side_to_move;
        let king_bb = self.piece_bitboard(color, PieceType::King);

        if king_bb.is_empty() {
            return false;
        }

        let king_square = king_bb.into_iter().next().unwrap();
        self.is_square_attacked(king_square, color.opposite())
    }
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
pub enum FenError {
    InvalidFormat,
    InvalidPiecePlacement,
    InvalidActiveColor,
    InvalidCastlingRights,
    InvalidPiece,
    InvalidHalfMove,
    InvalidFullMove,
    /// Each side must have exactly one king.
    InvalidKingCount,
    /// A pawn on the first or last rank.
    InvalidPawnRank,
    /// The side not to move is in check, so its king could be captured.
    OpponentInCheck,
}
