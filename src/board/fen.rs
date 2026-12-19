use super::NO_ROOK;
use super::zobrist::{zobrist_en_passant_hash, zobrist_side_to_move_hash};
use crate::types::piece::PieceType;
use crate::{Board, CastlingRights, Color, FenError, Piece, Square};
impl Board {
    /// Parse a FEN (four to six fields) and check that the position is playable: one king per
    /// side, no pawns on the back ranks, and the side not to move not in check.
    pub fn from_fen(fen: &str) -> Result<Self, FenError> {
        Self::parse_fen(fen, true)
    }

    /// Parse a FEN without the playability checks of [`Board::from_fen`]. For unit tests and
    /// tools that look at partial boards (pawns only, no kings); never search such a board.
    pub fn from_fen_unchecked(fen: &str) -> Result<Self, FenError> {
        Self::parse_fen(fen, false)
    }

    fn parse_fen(fen: &str, check: bool) -> Result<Self, FenError> {
        // Collect the fields into a fixed stack array (no allocation):
        // FEN parsing sits on the UCI `position` path.
        let mut parts = [""; 6];
        let mut nparts = 0;
        for part in fen.split_whitespace() {
            if nparts == 6 {
                return Err(FenError::InvalidFormat);
            }
            parts[nparts] = part;
            nparts += 1;
        }
        // The halfmove clock and fullmove number are optional: EPD-style records and many
        // book and puzzle files stop after the en passant field.
        // A FEN with only the halfmove clock (five fields) is accepted too, as other engines do.
        if !(4..=6).contains(&nparts) {
            return Err(FenError::InvalidFormat);
        }

        let mut board = Board::new();

        board.parse_piece_placement(parts[0])?;

        board.side_to_move = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err(FenError::InvalidActiveColor),
        };

        board.parse_castling_field(parts[2])?;

        board.en_passant_square = if parts[3] == "-" {
            None
        } else {
            Some(Square::from_algebraic(parts[3])?)
        };

        board.halfmove_clock = if nparts > 4 {
            parts[4].parse().map_err(|_| FenError::InvalidHalfMove)?
        } else {
            0
        };
        board.fullmove_number = if nparts > 5 {
            parts[5].parse().map_err(|_| FenError::InvalidFullMove)?
        } else {
            1
        };

        if check {
            board.validate_position()?;
        }

        // An en passant square only means something when the pawn that just made the double
        // step is really behind it. Move generation trusts the field, so a bogus square would
        // let a pawn "capture" a pawn that is not there and corrupt the board on unmake.
        if let Some(ep) = board.en_passant_square {
            let (ep_rank, behind, pawn_color) = match board.side_to_move {
                Color::White => (5, ep.index().wrapping_sub(8), Color::Black),
                Color::Black => (2, ep.index() + 8, Color::White),
            };
            let valid = ep.rank() == ep_rank
                && board.piece_at(ep).is_none()
                && behind < 64
                && matches!(
                    board.piece_at(Square::from_index(behind)),
                    Some(Piece { piece_type: PieceType::Pawn, color }) if color == pawn_color
                );
            // Like make_move, keep the square only when a pawn of the side to move can capture
            // onto it, so the hash matches the same position reached by moves.
            let capturable = valid
                && board.pawn_beside(Square::from_index(behind), board.side_to_move)
                && board.en_passant_is_legal();
            if !capturable {
                board.en_passant_square = None;
            }
        }

        // Fold side-to-move, castling rights, and en passant square into the
        // Zobrist hash so positions differing only in these fields hash
        // differently (matching the incremental updates in make/unmake).
        if board.side_to_move == Color::Black {
            board.position_hash ^= zobrist_side_to_move_hash();
        }
        board.position_hash ^= board.castling_rights_hash();
        if let Some(ep) = board.en_passant_square {
            board.position_hash ^= zobrist_en_passant_hash(Some(ep.file()));
        }

        Ok(board)
    }

    /// Reject boards the search cannot play from: a side without exactly one king (the engine
    /// would answer `bestmove 0000` or crash), pawns on the back ranks, or a king that could be
    /// captured.
    fn validate_position(&mut self) -> Result<(), FenError> {
        for color in [Color::White, Color::Black] {
            if self.piece_bitboard(color, PieceType::King).count_pieces() != 1 {
                return Err(FenError::InvalidKingCount);
            }
            let back_ranks = self
                .piece_bitboard(color, PieceType::Pawn)
                .into_iter()
                .any(|sq| sq.rank() == 0 || sq.rank() == 7);
            if back_ranks {
                return Err(FenError::InvalidPawnRank);
            }
        }

        let them = self.side_to_move.opposite();
        let their_king = self
            .piece_bitboard(them, PieceType::King)
            .into_iter()
            .next()
            .unwrap();
        if self.is_square_attacked(their_king, self.side_to_move) {
            return Err(FenError::OpponentInCheck);
        }
        Ok(())
    }

    /// The castling field of a FEN: `-`, or letters for the rooks that may castle. `K`, `Q`,
    /// `k` and `q` name the outermost rook on the king or queen side of the king (X-FEN, and
    /// the standard `KQkq`); a file letter, `A`-`H` for White and `a`-`h` for Black, names the
    /// rook on that file (Shredder-FEN). A right whose king or rook is not on the back rank is
    /// dropped, so the hash matches the same position reached by moves.
    fn parse_castling_field(&mut self, field: &str) -> Result<(), FenError> {
        self.castling_rights = CastlingRights::none();
        self.castle_rook_files = [[NO_ROOK; 2]; 2];
        if field == "-" {
            return Ok(());
        }
        for ch in field.chars() {
            let color = if ch.is_ascii_uppercase() {
                Color::White
            } else if ch.is_ascii_lowercase() {
                Color::Black
            } else {
                return Err(FenError::InvalidCastlingRights);
            };
            let letter = ch.to_ascii_lowercase();
            if !matches!(letter, 'k' | 'q' | 'a'..='h') {
                return Err(FenError::InvalidCastlingRights);
            }
            let rank = if color == Color::White { 0 } else { 7 };
            let king_file = self
                .piece_bitboard(color, PieceType::King)
                .into_iter()
                .find(|sq| sq.rank() == rank)
                .map(|sq| sq.file());
            let rook = Piece {
                piece_type: PieceType::Rook,
                color,
            };
            let has_rook = |board: &Board, file: u8| {
                board.piece_at(Square::from_coords(file, rank)) == Some(rook)
            };
            let Some(king_file) = king_file else {
                continue;
            };
            let (kingside, rook_file) = match letter {
                'k' => (true, (king_file + 1..8).rev().find(|&f| has_rook(self, f))),
                'q' => (false, (0..king_file).find(|&f| has_rook(self, f))),
                _ => {
                    let file = letter as u8 - b'a';
                    if file == king_file {
                        return Err(FenError::InvalidCastlingRights);
                    }
                    (file > king_file, has_rook(self, file).then_some(file))
                }
            };
            let Some(rook_file) = rook_file else {
                continue;
            };
            let side = usize::from(!kingside);
            self.castle_rook_files[color as usize][side] = rook_file;
            match (color, kingside) {
                (Color::White, true) => self.castling_rights.white_kingside = true,
                (Color::White, false) => self.castling_rights.white_queenside = true,
                (Color::Black, true) => self.castling_rights.black_kingside = true,
                (Color::Black, false) => self.castling_rights.black_queenside = true,
            }
        }
        Ok(())
    }

    fn parse_piece_placement(&mut self, placement: &str) -> Result<(), FenError> {
        // Eight ranks means exactly seven separators; counting them first
        // keeps the rank-count error ahead of any piece error, as before,
        // without collecting the ranks into a Vec.
        if placement.bytes().filter(|&b| b == b'/').count() != 7 {
            return Err(FenError::InvalidPiecePlacement);
        }

        for (rank_idx, rank_str) in placement.split('/').enumerate() {
            let rank = 7 - rank_idx;
            let mut file = 0;

            for ch in rank_str.chars() {
                if ch.is_ascii_digit() {
                    let empty_count = ch.to_digit(10).unwrap() as u8;
                    file += empty_count;
                } else {
                    let piece = Piece::from_fen_char(ch)?;

                    let square = Square::from_coords(file, rank as u8);

                    self.place_piece(square, piece);

                    file += 1;
                }

                if file > 8 {
                    return Err(FenError::InvalidPiecePlacement);
                }
            }
            if file != 8 {
                return Err(FenError::InvalidPiecePlacement);
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fen_without_move_counters_is_accepted() {
        let board =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -").unwrap();
        assert_eq!(board.halfmove_clock(), 0);
        let five =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 7").unwrap();
        assert_eq!(five.halfmove_clock(), 7);
        assert_eq!(five.fullmove_number, 1);
        assert!(matches!(
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - x"),
            Err(FenError::InvalidHalfMove)
        ));
        assert!(matches!(
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 9"),
            Err(FenError::InvalidFormat)
        ));
        assert!(matches!(
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w"),
            Err(FenError::InvalidFormat)
        ));
    }

    #[test]
    fn boards_without_exactly_one_king_per_side_are_rejected() {
        for fen in [
            "8/8/8/8/8/8/8/8 w - - 0 1",      // no kings
            "8/8/8/4k3/8/8/8/8 w - - 0 1",    // no white king
            "4k3/8/8/8/8/8/8/8 b - - 0 1",    // no white king, black to move
            "4k3/8/8/8/8/8/8/K3K3 w - - 0 1", // two white kings
            "k3k3/8/8/8/8/8/8/4K3 w - - 0 1", // two black kings
        ] {
            assert!(
                matches!(Board::from_fen(fen), Err(FenError::InvalidKingCount)),
                "{fen} should be rejected"
            );
        }
    }

    #[test]
    fn pawns_on_the_back_ranks_are_rejected() {
        assert!(matches!(
            Board::from_fen("4k3/8/8/8/8/8/8/P3K3 w - - 0 1"),
            Err(FenError::InvalidPawnRank)
        ));
        assert!(matches!(
            Board::from_fen("p3k3/8/8/8/8/8/8/4K3 w - - 0 1"),
            Err(FenError::InvalidPawnRank)
        ));
    }

    #[test]
    fn side_not_to_move_in_check_is_rejected() {
        // White to move with the black king attacked by the rook: the king could be taken.
        assert!(matches!(
            Board::from_fen("4k3/8/8/8/8/8/8/4RK2 w - - 0 1"),
            Err(FenError::OpponentInCheck)
        ));
        // The same board with black to move is an ordinary check.
        let board = Board::from_fen("4k3/8/8/8/8/8/8/4RK2 b - - 0 1").unwrap();
        assert!(board.is_in_check());
    }

    #[test]
    fn castling_rights_without_king_and_rook_at_home_are_dropped() {
        let bogus = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1").unwrap();
        let plain = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(bogus.castling_rights(), CastlingRights::none());
        assert_eq!(bogus.position_hash, plain.position_hash);
        // Only the h1 rook is home: only white kingside survives.
        let one = Board::from_fen("r3k3/8/8/8/8/8/8/4K2R w KQkq - 0 1").unwrap();
        let cr = one.castling_rights();
        assert!(
            cr.white_kingside && !cr.white_queenside && !cr.black_kingside && cr.black_queenside
        );
    }

    #[test]
    fn en_passant_square_without_a_pawn_behind_it_is_dropped() {
        // Black pawn on d4, but no white pawn on e4: e3 cannot be a real en passant target.
        let bogus = Board::from_fen("4k3/8/8/8/3p4/8/8/4K3 b - e3 0 1").unwrap();
        let plain = Board::from_fen("4k3/8/8/8/3p4/8/8/4K3 b - - 0 1").unwrap();
        assert_eq!(bogus.position_hash, plain.position_hash);
        // Wrong rank for the side to move.
        let wrong_rank = Board::from_fen("4k3/8/8/8/3pP3/8/8/4K3 b - e6 0 1").unwrap();
        assert_eq!(
            wrong_rank.position_hash,
            Board::from_fen("4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1")
                .unwrap()
                .position_hash
        );
        // A genuine square survives.
        let real = Board::from_fen("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1").unwrap();
        assert_ne!(
            real.position_hash,
            Board::from_fen("4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1")
                .unwrap()
                .position_hash
        );
    }

    #[test]
    fn test_fen_hash_distinguishes_side_to_move() {
        let w =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
        let b =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_ne!(w.position_hash, b.position_hash);
    }

    #[test]
    fn test_fen_hash_distinguishes_castling_rights() {
        let full =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
        let none =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1").unwrap();
        assert_ne!(full.position_hash, none.position_hash);
    }

    #[test]
    fn test_fen_hash_distinguishes_en_passant() {
        // Black's d4 pawn can take on e3, so the square is part of the position.
        let with_ep =
            Board::from_fen("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
                .unwrap();
        let without_ep =
            Board::from_fen("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_ne!(with_ep.position_hash, without_ep.position_hash);
    }

    #[test]
    fn en_passant_square_with_only_an_illegal_capture_is_dropped() {
        // exd6 would expose b2 to the h8 bishop.
        let with_ep = Board::from_fen("4k2b/8/8/3pP3/8/8/1K6/8 w - d6 0 2").unwrap();
        let without_ep = Board::from_fen("4k2b/8/8/3pP3/8/8/1K6/8 w - - 0 2").unwrap();
        assert_eq!(with_ep.en_passant_square(), None);
        assert_eq!(with_ep.position_hash, without_ep.position_hash);
    }

    #[test]
    fn en_passant_square_nobody_can_capture_is_dropped() {
        // After 1.e4 no black pawn stands beside e4: e3 is not part of the position.
        let with_ep =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
        let without_ep =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_eq!(with_ep.en_passant_square(), None);
        assert_eq!(with_ep.position_hash, without_ep.position_hash);
    }
}
