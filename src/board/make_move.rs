use super::zobrist::{
    zobrist_castling_hash, zobrist_en_passant_hash, zobrist_piece_hash, zobrist_side_to_move_hash,
};
use super::{Board, Move, MoveType};
use crate::Bitboard;
use crate::types::castling::CastlingRights;
use crate::types::{Color, Piece, PieceType, Square};

/// Stores all reversible board state that needs to be saved before making a move
#[derive(Clone, Copy, Debug)]
pub struct BoardState {
    /// Castling rights before the move
    pub castling_rights: CastlingRights,
    /// En passant square before the move
    pub en_passant_square: Option<Square>,
    /// Halfmove clock before the move
    pub halfmove_clock: u16,
    /// Position hash before the move
    pub position_hash: u64,
    /// Captured piece (if any)
    pub captured_piece: Option<Piece>,
}

impl Board {
    /// Makes a move on the board, updating all state and Zobrist hash
    /// Returns true if the move was legal and executed, false otherwise
    pub fn make_move(&mut self, mv: Move) -> bool {
        // Check if move is legal
        if !self.is_legal_move(mv) {
            return false;
        }

        // Save current state
        let state = BoardState {
            castling_rights: self.castling_rights,
            en_passant_square: self.en_passant_square,
            halfmove_clock: self.halfmove_clock,
            position_hash: self.position_hash,
            captured_piece: mv.captured,
        };

        // Execute the move with state updates
        self.execute_move(mv);

        // Store move and state in history
        if !self.move_history.is_some() {
            self.move_history = Some(Vec::new());
        }
        if let Some(ref mut history) = self.move_history {
            history.push((mv, state));
        }

        true
    }

    /// Unmakes the last move, restoring the previous board state
    /// Returns true if successful, false if no moves to unmake
    pub fn unmake_move(&mut self) -> bool {
        // Get the last move and state from history
        let (mv, state) = match &mut self.move_history {
            Some(history) if !history.is_empty() => history.pop().unwrap(),
            _ => return false,
        };

        // Reverse the move execution
        self.reverse_move(mv, &state);

        // Restore the saved state
        self.castling_rights = state.castling_rights;
        self.en_passant_square = state.en_passant_square;
        self.halfmove_clock = state.halfmove_clock;
        self.position_hash = state.position_hash;

        true
    }

    /// Execute a move without legality checking, returning the undo state.
    ///
    /// For search use only: the move must be legal for the current position.
    /// Pair every call with [`Board::undo_move`]. Unlike [`Board::make_move`],
    /// this never touches the move history and performs no allocation.
    pub fn do_move(&mut self, mv: Move) -> BoardState {
        let state = BoardState {
            castling_rights: self.castling_rights,
            en_passant_square: self.en_passant_square,
            halfmove_clock: self.halfmove_clock,
            position_hash: self.position_hash,
            captured_piece: mv.captured,
        };
        self.execute_move(mv);
        state
    }

    /// The position hash after `mv`, worked out from the current hash alone (mover, victim and
    /// side keys) so a caller can prefetch the child's transposition slot before the board is
    /// written. Only for the ordinary case: a plain move or capture that leaves the castling
    /// rights unchanged, with no en passant square pending and none set by the move. Castling,
    /// en passant, promotions, double pawn pushes, rights changes and a pending en passant
    /// square return `None` (the caller hints after the move instead). `mv` must be legal.
    #[inline]
    pub fn predicted_hash_after(&self, mv: Move) -> Option<u64> {
        if self.en_passant_square.is_some()
            || !matches!(mv.move_type, MoveType::Normal | MoveType::Capture)
            || (mv.piece.piece_type == PieceType::Pawn
                && mv.from.rank().abs_diff(mv.to.rank()) == 2)
            || self.castling_rights_after(mv) != self.castling_rights
        {
            return None;
        }
        let mut hash = self.position_hash
            ^ zobrist_piece_hash(mv.from, mv.piece)
            ^ zobrist_piece_hash(mv.to, mv.piece)
            ^ zobrist_side_to_move_hash();
        if let Some(captured) = mv.captured {
            hash ^= zobrist_piece_hash(mv.to, captured);
        }
        Some(hash)
    }

    /// Undo a move previously applied with [`Board::do_move`].
    pub fn undo_move(&mut self, mv: Move, state: BoardState) {
        self.reverse_move(mv, &state);
        self.castling_rights = state.castling_rights;
        self.en_passant_square = state.en_passant_square;
        self.halfmove_clock = state.halfmove_clock;
        self.position_hash = state.position_hash;
    }

    /// Execute a move, updating board state and hash (internal use only)
    fn execute_move(&mut self, mv: Move) {
        let color = mv.piece.color;

        // Remove piece from source and update hash
        self.remove_piece(mv.from, mv.piece);

        // Handle captures
        if let Some(captured) = mv.captured {
            let capture_square = if mv.move_type == MoveType::EnPassant {
                // En passant captures on a different square
                let direction = if color == Color::White { -1i8 } else { 1i8 };
                let capture_rank = (mv.to.rank() as i8 + direction) as u8;
                Square::from_coords(mv.to.file(), capture_rank)
            } else {
                mv.to
            };

            // Remove captured piece and update hash
            self.remove_piece(capture_square, captured);
        }

        // Place piece on destination
        let final_piece = match mv.move_type {
            MoveType::Promotion(promo_type) => Piece {
                piece_type: promo_type,
                color,
            },
            _ => mv.piece,
        };
        self.place_piece_no_hash(mv.to, final_piece);
        self.position_hash ^= zobrist_piece_hash(mv.to, final_piece);

        // Handle castling - move the rook
        if mv.move_type == MoveType::Castle {
            let (rook_from, rook_to) = self.get_castling_rook_squares(color, mv.to);
            let rook = Piece {
                piece_type: PieceType::Rook,
                color,
            };

            self.remove_piece(rook_from, rook);
            self.place_piece_no_hash(rook_to, rook);
            self.position_hash ^= zobrist_piece_hash(rook_to, rook);
        }

        // Update castling rights and hash
        self.update_castling_rights(mv);

        // Update en passant square and hash
        self.update_en_passant_square(mv);

        // Update halfmove clock
        self.update_halfmove_clock(mv);

        // Update fullmove number
        if color == Color::Black {
            self.fullmove_number += 1;
        }

        // Switch side to move and update hash
        self.side_to_move = color.opposite();
        self.position_hash ^= zobrist_side_to_move_hash();

        // The square set by a double push stays (and stays hashed) only if the capture is
        // legal, so the position hashes as when reached without the double push.
        if let Some(ep) = self.en_passant_square
            && !self.en_passant_is_legal()
        {
            self.en_passant_square = None;
            self.position_hash ^= zobrist_en_passant_hash(Some(ep.file()));
        }
    }

    /// Reverse a move, restoring piece positions (internal use only)
    fn reverse_move(&mut self, mv: Move, state: &BoardState) {
        let color = mv.piece.color;

        // Switch side back
        self.side_to_move = color;

        // Restore fullmove number
        if color == Color::Black {
            self.fullmove_number -= 1;
        }

        // Remove piece from destination
        let final_piece = match mv.move_type {
            MoveType::Promotion(promo_type) => Piece {
                piece_type: promo_type,
                color,
            },
            _ => mv.piece,
        };
        self.remove_piece_no_hash(mv.to, final_piece);

        // Restore captured piece if any
        if let Some(captured) = state.captured_piece {
            let capture_square = if mv.move_type == MoveType::EnPassant {
                // En passant captures on a different square
                let direction = if color == Color::White { -1i8 } else { 1i8 };
                let capture_rank = (mv.to.rank() as i8 + direction) as u8;
                Square::from_coords(mv.to.file(), capture_rank)
            } else {
                mv.to
            };

            self.place_piece_no_hash(capture_square, captured);
        }

        // Place piece back on source square
        self.place_piece_no_hash(mv.from, mv.piece);

        // Handle castling - move rook back
        if mv.move_type == MoveType::Castle {
            let (rook_from, rook_to) = self.get_castling_rook_squares(color, mv.to);
            let rook = Piece {
                piece_type: PieceType::Rook,
                color,
            };

            self.remove_piece_no_hash(rook_to, rook);
            self.place_piece_no_hash(rook_from, rook);
        }
    }

    /// Remove a piece from a square, updating bitboards and hash
    fn remove_piece(&mut self, square: Square, piece: Piece) {
        self.piece_bitboards[piece.color as usize][piece.piece_type as usize].clear(square);
        self.color_bitboard[piece.color as usize].clear(square);
        self.all_pieces.clear(square);
        self.mailbox[square.index()] = None;
        self.position_hash ^= zobrist_piece_hash(square, piece);
    }

    /// Place a piece without updating hash (used in move reversal)
    #[inline(always)]
    fn place_piece_no_hash(&mut self, square: Square, piece: Piece) {
        let mask = Bitboard(1u64 << square.index());
        self.piece_bitboards[piece.color as usize][piece.piece_type as usize] |= mask;
        self.color_bitboard[piece.color as usize] |= mask;
        self.all_pieces |= mask;
        self.mailbox[square.index()] = Some(piece);
    }

    /// Remove a piece without updating hash (used in move reversal)
    #[inline(always)]
    fn remove_piece_no_hash(&mut self, square: Square, piece: Piece) {
        let mask = !(Bitboard(1u64 << square.index()));
        self.piece_bitboards[piece.color as usize][piece.piece_type as usize] &= mask;
        self.color_bitboard[piece.color as usize] &= mask;
        self.all_pieces &= mask;
        self.mailbox[square.index()] = None;
    }

    /// Get rook squares for castling move
    fn get_castling_rook_squares(&self, color: Color, king_to: Square) -> (Square, Square) {
        match (color, king_to.file()) {
            (Color::White, 6) => {
                // White kingside
                (Square::from_coords(7, 0), Square::from_coords(5, 0))
            }
            (Color::White, 2) => {
                // White queenside
                (Square::from_coords(0, 0), Square::from_coords(3, 0))
            }
            (Color::Black, 6) => {
                // Black kingside
                (Square::from_coords(7, 7), Square::from_coords(5, 7))
            }
            (Color::Black, 2) => {
                // Black queenside
                (Square::from_coords(0, 7), Square::from_coords(3, 7))
            }
            _ => panic!("Invalid castling move"),
        }
    }

    /// The castling rights after `mv`: a king move removes both of its side's, a rook leaving
    /// (or being captured on) its corner removes that corner's.
    fn castling_rights_after(&self, mv: Move) -> CastlingRights {
        let color = mv.piece.color;
        let mut rights = self.castling_rights;

        // King move removes all castling rights for that color
        if mv.piece.piece_type == PieceType::King {
            match color {
                Color::White => {
                    rights.white_kingside = false;
                    rights.white_queenside = false;
                }
                Color::Black => {
                    rights.black_kingside = false;
                    rights.black_queenside = false;
                }
            }
        }

        // Rook move from starting square removes that side's castling
        if mv.piece.piece_type == PieceType::Rook {
            match (color, mv.from.file(), mv.from.rank()) {
                (Color::White, 0, 0) => rights.white_queenside = false,
                (Color::White, 7, 0) => rights.white_kingside = false,
                (Color::Black, 0, 7) => rights.black_queenside = false,
                (Color::Black, 7, 7) => rights.black_kingside = false,
                _ => {}
            }
        }

        // Rook captured on starting square removes that side's castling
        if let Some(captured) = mv.captured
            && captured.piece_type == PieceType::Rook
        {
            match (captured.color, mv.to.file(), mv.to.rank()) {
                (Color::White, 0, 0) => rights.white_queenside = false,
                (Color::White, 7, 0) => rights.white_kingside = false,
                (Color::Black, 0, 7) => rights.black_queenside = false,
                (Color::Black, 7, 7) => rights.black_kingside = false,
                _ => {}
            }
        }

        rights
    }

    /// Update castling rights based on the move. Most moves leave the
    /// rights unchanged; only then is the hash touched.
    fn update_castling_rights(&mut self, mv: Move) {
        let rights = self.castling_rights_after(mv);
        if rights != self.castling_rights {
            self.position_hash ^= Self::hash_of_castling_rights(self.castling_rights);
            self.position_hash ^= Self::hash_of_castling_rights(rights);
            self.castling_rights = rights;
        }
    }

    /// Update en passant square based on the move
    fn update_en_passant_square(&mut self, mv: Move) {
        // XOR out old en passant from hash
        if let Some(old_ep) = self.en_passant_square {
            self.position_hash ^= zobrist_en_passant_hash(Some(old_ep.file()));
        }

        // Set new en passant square if pawn double push
        if mv.piece.piece_type == PieceType::Pawn {
            let rank_diff = (mv.to.rank() as i8 - mv.from.rank() as i8).abs();
            if rank_diff == 2 {
                // Pawn double push
                let ep_rank = if mv.piece.color == Color::White {
                    mv.from.rank() + 1
                } else {
                    mv.from.rank() - 1
                };
                // Only record (and hash) the square when an enemy pawn can actually capture
                // there (and legally: checked once the move is complete). Otherwise the same
                // position reached without the double push would get a different hash:
                // transpositions miss the TT and repetitions go unseen.
                if self.pawn_beside(mv.to, mv.piece.color.opposite()) {
                    self.en_passant_square = Some(Square::from_coords(mv.from.file(), ep_rank));
                    self.position_hash ^= zobrist_en_passant_hash(Some(mv.from.file()));
                } else {
                    self.en_passant_square = None;
                }
            } else {
                self.en_passant_square = None;
            }
        } else {
            self.en_passant_square = None;
        }
    }

    /// Update halfmove clock (50-move rule)
    fn update_halfmove_clock(&mut self, mv: Move) {
        // Reset on pawn move or capture
        if mv.piece.piece_type == PieceType::Pawn || mv.captured.is_some() {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }
    }

    /// Get hash for current castling rights
    pub(crate) fn castling_rights_hash(&self) -> u64 {
        Self::hash_of_castling_rights(self.castling_rights)
    }

    fn hash_of_castling_rights(rights: CastlingRights) -> u64 {
        let mut bits = 0u8;
        if rights.white_kingside {
            bits |= 1 << 0;
        }
        if rights.white_queenside {
            bits |= 1 << 1;
        }
        if rights.black_kingside {
            bits |= 1 << 2;
        }
        if rights.black_queenside {
            bits |= 1 << 3;
        }
        zobrist_castling_hash(bits)
    }

    /// Hashes of the positions that occurred before each move in the game history
    /// (oldest first), excluding the current position. Empty when history is not
    /// being tracked. Used to seed repetition detection for a search.
    pub fn game_history_hashes(&self) -> Vec<u64> {
        match &self.move_history {
            Some(history) => history
                .iter()
                .map(|(_, state)| state.position_hash)
                .collect(),
            None => Vec::new(),
        }
    }

    /// Enable move history tracking for make/unmake operations.
    pub fn enable_history(&mut self) {
        if self.move_history.is_none() {
            self.move_history = Some(Vec::new());
        }
    }

    /// Make a null move (pass the turn without moving).
    ///
    /// Used for null move pruning in the search. Saves minimal state
    /// needed to restore the position.
    ///
    /// # Important
    /// This is NOT a legal chess move - only use for search purposes.
    pub fn make_null_move(&mut self) {
        // Save en passant square for restoration (stack supports nesting).
        debug_assert!(self.null_move_ep_len < 130);
        self.null_move_ep_stack[self.null_move_ep_len as usize] = self.en_passant_square;
        self.null_move_ep_len += 1;

        // XOR out old en passant from hash
        if let Some(old_ep) = self.en_passant_square {
            self.position_hash ^= zobrist_en_passant_hash(Some(old_ep.file()));
        }

        // Clear en passant
        self.en_passant_square = None;

        // Switch side to move
        self.side_to_move = self.side_to_move.opposite();
        self.position_hash ^= zobrist_side_to_move_hash();
    }

    /// Unmake a null move (restore the position after a null move).
    ///
    /// Restores the en passant square and position hash to their
    /// pre-null-move state.
    pub fn unmake_null_move(&mut self) {
        // Switch side back
        self.side_to_move = self.side_to_move.opposite();
        self.position_hash ^= zobrist_side_to_move_hash();

        // Restore en passant square and update hash.
        // If the stack is empty (unbalanced unmake) or the saved value was
        // None, EP correctly stays cleared.
        let saved_ep = if self.null_move_ep_len > 0 {
            self.null_move_ep_len -= 1;
            self.null_move_ep_stack[self.null_move_ep_len as usize]
        } else {
            None
        };
        if let Some(saved_ep) = saved_ep {
            self.en_passant_square = Some(saved_ep);
            self.position_hash ^= zobrist_en_passant_hash(Some(saved_ep.file()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_make_unmake_simple_move() {
        let mut board =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();

        let initial_hash = board.position_hash;

        // Generate a legal move
        let moves = board.generate_legal_moves();
        assert!(!moves.is_empty());

        let mv = moves[0];

        // Make the move
        assert!(board.make_move(mv));

        // Hash should have changed
        assert_ne!(board.position_hash, initial_hash);

        // Unmake the move
        assert!(board.unmake_move());

        // Hash should be back to initial
        assert_eq!(board.position_hash, initial_hash);
    }

    fn play(fen: &str, moves: &[&str]) -> Board {
        let mut board = Board::from_fen(fen).unwrap();
        for m in moves {
            let mv = board
                .generate_legal_moves()
                .into_iter()
                .find(|mv| crate::uci::move_to_uci(mv) == *m)
                .unwrap_or_else(|| panic!("no legal move {m}"));
            assert!(board.make_move(mv));
        }
        board
    }

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    #[test]
    fn double_push_nobody_can_capture_sets_no_en_passant() {
        // 1.e4 Nf6 2.Nf3 and 1.Nf3 Nf6 2.e4 reach the same position.
        let a = play(START, &["e2e4", "g8f6", "g1f3"]);
        let b = play(START, &["g1f3", "g8f6", "e2e4"]);
        assert_eq!(b.en_passant_square(), None);
        assert_eq!(a.position_hash(), b.position_hash());
        let fen = Board::from_fen("rnbqkb1r/pppppppp/5n2/8/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2");
        assert_eq!(b.position_hash(), fen.unwrap().position_hash());
    }

    #[test]
    fn double_push_beside_an_enemy_pawn_sets_en_passant() {
        // 1.e4 d5 2.e5 f5: the e5 pawn can take on f6.
        let board = play(START, &["e2e4", "d7d5", "e4e5", "f7f5"]);
        let ep = board
            .en_passant_square()
            .expect("f6 should be the en passant square");
        assert_eq!((ep.file(), ep.rank()), (5, 5));
        assert!(
            board
                .generate_legal_moves()
                .iter()
                .any(|m| m.move_type == MoveType::EnPassant)
        );
        let no_ep = Board::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3");
        assert_ne!(board.position_hash(), no_ep.unwrap().position_hash());
    }

    #[test]
    fn en_passant_that_exposes_the_king_is_not_hashed() {
        // e5 is pinned to b2 by h8, and after ...c5 a capture b5xc6 would open the fifth rank
        // between a5 and h5: neither en passant capture is legal, so each position hashes as
        // when reached without the double push.
        for (before, push, without) in [
            (
                "4k2b/3p4/8/4P3/8/8/1K6/8 b - - 0 1",
                "d7d5",
                "4k2b/8/8/3pP3/8/8/1K6/8 w - - 0 2",
            ),
            (
                "7k/2p5/8/KP5r/8/8/8/8 b - - 0 1",
                "c7c5",
                "7k/8/8/KPp4r/8/8/8/8 w - - 0 2",
            ),
        ] {
            let board = play(before, &[push]);
            let without = Board::from_fen(without).unwrap();
            assert_eq!(board.en_passant_square(), None, "{before} {push}");
            assert_eq!(
                board.position_hash(),
                without.position_hash(),
                "{before} {push}"
            );
            assert_eq!(board.position_hash(), board.hash_from_scratch());
        }
    }

    #[test]
    fn test_unmake_empty_history() {
        let mut board = Board::new();
        assert!(!board.unmake_move());
    }

    /// Snapshot every mutable field for full-fidelity comparison.
    #[derive(Clone, Debug)]
    struct FullState {
        piece_bitboards: [[crate::Bitboard; 6]; 2],
        color_bitboard: [crate::Bitboard; 2],
        all_pieces: crate::Bitboard,
        side_to_move: crate::Color,
        castling_rights: (bool, bool, bool, bool),
        en_passant_square: Option<crate::Square>,
        halfmove_clock: u16,
        fullmove_number: u16,
        position_hash: u64,
        mailbox: [Option<crate::Piece>; 64],
    }

    impl Board {
        fn full_state(&self) -> FullState {
            FullState {
                piece_bitboards: self.piece_bitboards,
                color_bitboard: self.color_bitboard,
                all_pieces: self.all_pieces,
                side_to_move: self.side_to_move,
                castling_rights: (
                    self.castling_rights.white_kingside,
                    self.castling_rights.white_queenside,
                    self.castling_rights.black_kingside,
                    self.castling_rights.black_queenside,
                ),
                en_passant_square: self.en_passant_square,
                halfmove_clock: self.halfmove_clock,
                fullmove_number: self.fullmove_number,
                position_hash: self.position_hash,
                mailbox: self.mailbox,
            }
        }

        fn assert_full_eq(&self, s: &FullState, ctx: &str) {
            let cur = self.full_state();
            assert_eq!(cur.piece_bitboards, s.piece_bitboards, "pieces {}", ctx);
            assert_eq!(cur.color_bitboard, s.color_bitboard, "color {}", ctx);
            assert_eq!(cur.all_pieces, s.all_pieces, "all {}", ctx);
            assert_eq!(cur.side_to_move, s.side_to_move, "side {}", ctx);
            assert_eq!(cur.castling_rights, s.castling_rights, "rights {}", ctx);
            assert_eq!(cur.en_passant_square, s.en_passant_square, "ep {}", ctx);
            assert_eq!(cur.halfmove_clock, s.halfmove_clock, "clock {}", ctx);
            assert_eq!(cur.fullmove_number, s.fullmove_number, "fullmove {}", ctx);
            assert_eq!(cur.position_hash, s.position_hash, "hash {}", ctx);
            assert_eq!(cur.mailbox, s.mailbox, "mailbox {}", ctx);
        }
    }

    /// Every legal move must do/undo back to bit-identical state
    /// (pieces AND metadata — hash alone is restored by assignment and
    /// would mask piece corruption).
    #[test]
    fn test_do_undo_full_fidelity() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 1",
            "rnbqkbnr/ppp1pppp/8/8/3Pp3/8/PPPP1PPP/RNBQKBNR b KQkq d3 0 1",
            "2k5/3rP3/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/3Rp3/4K3 b - - 0 1",
            "4k3/8/8/2q5/4N3/8/8/4K3 w - - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
        ];
        for fen in fens {
            let mut board = Board::from_fen(fen).unwrap();
            board.enable_history();
            let before = board.full_state();
            let moves = board.generate_legal_moves();
            assert!(!moves.is_empty(), "no moves for {}", fen);
            for mv in moves {
                let st = board.do_move(mv);
                board.undo_move(mv, st);
                board.assert_full_eq(&before, &format!("drift for {:?} in {}", mv, fen));
            }
            board.assert_full_eq(&before, &format!("end {}", fen));
        }
    }

    /// Simple deterministic PRNG for the walk test (xorshift64).
    fn walk_next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// The incrementally updated hash must always equal the hash computed from scratch, through
    /// random sequences of make_move/unmake_move, do_move/undo_move and null moves.
    #[test]
    fn incremental_hash_matches_hash_from_scratch() {
        let starts = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ];
        for (si, fen) in starts.iter().enumerate() {
            let mut rng = 0x2545f4914f6cdd1du64 ^ (si as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
            for game in 0..20 {
                let mut board = Board::from_fen(fen).unwrap();
                board.enable_history();
                let mut undo: Vec<(super::Move, BoardState)> = Vec::new();
                let ctx =
                    |board: &Board, ply: usize| format!("{fen} game {game} ply {ply}: {board:?}");
                assert_eq!(
                    board.position_hash,
                    board.hash_from_scratch(),
                    "{}",
                    ctx(&board, 0)
                );
                for ply in 1..=120 {
                    let moves = board.generate_legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    let mv = moves[(walk_next(&mut rng) as usize) % moves.len()];
                    match walk_next(&mut rng) % 8 {
                        // Search-style do/undo, kept on a stack and unwound later.
                        0..=2 => undo.push((mv, board.do_move(mv))),
                        // A null move and back, when legal for the search (not in check).
                        3 if !board.is_in_check() => {
                            board.make_null_move();
                            assert_eq!(
                                board.position_hash,
                                board.hash_from_scratch(),
                                "null {}",
                                ctx(&board, ply)
                            );
                            board.unmake_null_move();
                            continue;
                        }
                        // Game-style make; sometimes take it straight back.
                        _ => {
                            if !undo.is_empty() {
                                // make_move/unmake_move must not interleave with a do_move stack.
                                while let Some((m, st)) = undo.pop() {
                                    board.undo_move(m, st);
                                    assert_eq!(
                                        board.position_hash,
                                        board.hash_from_scratch(),
                                        "undo {}",
                                        ctx(&board, ply)
                                    );
                                }
                                continue;
                            }
                            assert!(board.make_move(mv));
                            if walk_next(&mut rng).is_multiple_of(4) {
                                assert_eq!(
                                    board.position_hash,
                                    board.hash_from_scratch(),
                                    "make {}",
                                    ctx(&board, ply)
                                );
                                assert!(board.unmake_move());
                            }
                        }
                    }
                    assert_eq!(
                        board.position_hash,
                        board.hash_from_scratch(),
                        "{}",
                        ctx(&board, ply)
                    );
                }
                while let Some((m, st)) = undo.pop() {
                    board.undo_move(m, st);
                    assert_eq!(
                        board.position_hash,
                        board.hash_from_scratch(),
                        "unwind {}",
                        ctx(&board, 0)
                    );
                }
            }
        }
    }

    /// Deep random walks (both colors, all move types incl. Black castles,
    /// EP captures and promotions): full-state equality after EVERY undo.
    /// Catches sequence-dependent corruption single roundtrips miss.
    #[test]
    fn test_do_undo_walk_fidelity() {
        // Castle-heavy, EP-rich and promotion-adjacent openings.
        let starts = [
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "4k3/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        ];
        for (si, fen) in starts.iter().enumerate() {
            let mut rng = 0x9e3779b97f4a7c15u64 ^ (si as u64).wrapping_mul(0xbf58476d1ce4e5b9);
            let mut board = Board::from_fen(fen).unwrap();
            board.enable_history();
            // Stack of states mirroring search usage; assert after EVERY undo.
            let mut stack: Vec<(super::Move, BoardState, FullState)> = Vec::new();
            for step in 0..400 {
                let moves = board.generate_legal_moves();
                if moves.is_empty() {
                    break;
                }
                // Prefer special moves to stress them.
                let mv = *moves
                    .iter()
                    .find(|m| {
                        !matches!(
                            m.move_type,
                            super::MoveType::Normal | super::MoveType::Capture
                        )
                    })
                    .unwrap_or(&moves[(walk_next(&mut rng) as usize) % moves.len()]);
                let before = board.full_state();
                let st = board.do_move(mv);
                stack.push((mv, st, before));
                // Randomly unwind 1-3 plies, asserting after every undo.
                let unwind = 1 + (walk_next(&mut rng) % 3) as usize;
                for _ in 0..unwind {
                    if let Some((m, s, expect)) = stack.pop() {
                        board.undo_move(m, s);
                        board.assert_full_eq(
                            &expect,
                            &format!("walk {} step {} undo {:?}", fen, step, m),
                        );
                    }
                }
            }
            // Unwind everything: must return to the exact start.
            while let Some((m, s, expect)) = stack.pop() {
                board.undo_move(m, s);
                board.assert_full_eq(&expect, &format!("walk unwind {}", fen));
            }
        }
    }

    /// `predicted_hash_after` must equal the hash the move really produces, for every legal move
    /// it answers for, along random games from positions rich in castling, en passant and
    /// promotions; and it must answer for the bulk of ordinary moves.
    #[test]
    fn predicted_hash_matches_the_child_hash() {
        let starts = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ];
        let (mut predicted, mut total) = (0usize, 0usize);
        for (si, fen) in starts.iter().enumerate() {
            let mut rng = 0x5851f42d4c957f2du64 ^ (si as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
            for _ in 0..40 {
                let mut board = Board::from_fen(fen).unwrap();
                for _ in 0..100 {
                    let moves = board.generate_legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    for &mv in moves.iter() {
                        total += 1;
                        if let Some(h) = board.predicted_hash_after(mv) {
                            predicted += 1;
                            let state = board.do_move(mv);
                            assert_eq!(h, board.position_hash, "{mv:?} from {fen}");
                            assert_eq!(h, board.hash_from_scratch(), "{mv:?} from {fen}");
                            board.undo_move(mv, state);
                        }
                    }
                    let mv = moves[(walk_next(&mut rng) as usize) % moves.len()];
                    board.do_move(mv);
                }
            }
        }
        assert!(
            predicted * 10 > total * 8,
            "predicted only {predicted} of {total} moves"
        );
    }
}
