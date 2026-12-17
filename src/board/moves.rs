use crate::magic::ATTACK_TABLE;
use crate::{Bitboard, Board, CastlingRights, Color, Piece, PieceType, Square};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub from: Square,
    pub to: Square,
    pub move_type: MoveType,
    pub piece: Piece,
    pub captured: Option<Piece>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveType {
    Normal,
    Capture,
    EnPassant,
    Castle,
    Promotion(PieceType), // Queen, Rook, Bishop, Knight
}

/// Per-position facts for the legality filter, see [`Board::legality_context`].
#[derive(Clone, Copy)]
struct LegalityContext {
    /// Every move must be tested by making it: the side to move is in check or has no king.
    test_all: bool,
    /// Own pieces pinned to the king (empty without a king).
    pinned: Bitboard,
    /// The king's square (meaningless without a king, where `test_all` is set).
    king_sq: Square,
    /// The enemy pieces giving check, found once here and reused by the evasion generator.
    checkers: Bitboard,
}

impl Move {
    /// Sentinel placeholder move (never a legal move).
    /// Used to pre-fill fixed-size move buffers.
    pub const NONE: Move = Move {
        from: Square::from_index(0),
        to: Square::from_index(0),
        move_type: MoveType::Normal,
        piece: Piece {
            piece_type: PieceType::Pawn,
            color: Color::White,
        },
        captured: None,
    };

    /// Tactical moves (captures and promotions) — the only moves searched
    /// outside check evasion in quiescence.
    pub const fn is_tactical(self) -> bool {
        self.captured.is_some() || matches!(self.move_type, MoveType::Promotion(_))
    }
}

/// Square whose piece `mv` removes, mirroring `execute_move`: the captured
/// pawn's square for en passant, the destination for other captures.
fn capture_square_of(mv: &Move) -> Option<Square> {
    mv.captured?;
    Some(if mv.move_type == MoveType::EnPassant {
        let direction: i8 = if mv.piece.color == Color::White {
            -1
        } else {
            1
        };
        Square::from_coords(mv.to.file(), (mv.to.rank() as i8 + direction) as u8)
    } else {
        mv.to
    })
}

/// True if `to` lies on the line (rank, file or diagonal) through `a` and `b`.
#[inline]
fn on_line_through(a: Square, b: Square, to: Square) -> bool {
    let (ax, ay) = (i32::from(a.file()), i32::from(a.rank()));
    let (bx, by) = (i32::from(b.file()), i32::from(b.rank()));
    let (tx, ty) = (i32::from(to.file()), i32::from(to.rank()));
    (bx - ax) * (ty - ay) == (by - ay) * (tx - ax)
}

impl Board {
    pub fn is_game_over(&self) -> bool {
        self.generate_legal_moves().is_empty()
    }

    pub fn is_checkmate(&self) -> bool {
        if !self.is_game_over() {
            return false;
        }

        let king_bb = self.piece_bitboards[self.side_to_move as usize][PieceType::King as usize];
        let king_square = king_bb.into_iter().next().unwrap();

        self.is_square_attacked(king_square, self.side_to_move.opposite())
    }

    pub fn is_stalemate(&self) -> bool {
        self.is_game_over() && !self.is_checkmate()
    }

    pub fn generate_legal_moves(&self) -> Vec<Move> {
        let mut legal_moves = Vec::with_capacity(218); // 218 is the max amount of moves

        let pseudo_legal = self.generate_pseudo_legal_moves();

        for mv in pseudo_legal {
            if self.is_legal_move(mv) {
                legal_moves.push(mv);
            }
        }
        legal_moves
    }

    /// Generate legal moves into a caller-owned buffer (no allocation beyond
    /// the buffer's own capacity). Uses make/unmake on `self` for the
    /// legality test instead of cloning the board. The buffer is first used
    /// as scratch for pseudo-legal moves, then compacted in place. In check only the evasions
    /// are generated, see [`Board::generate_evasions_into`].
    pub fn generate_legal_moves_into(&mut self, buf: &mut Vec<Move>) {
        let ctx = self.legality_context();
        if ctx.test_all && self.generate_evasions_into(buf, ctx) {
            return;
        }
        self.generate_pseudo_legal_moves_into(buf);

        let mut w = 0;
        if !ctx.test_all && ctx.pinned.is_empty() {
            // Common case: not in check and nothing pinned, so only king
            // moves and en passant can be illegal. Testing mv.from against
            // an empty pinned set per move would be pure overhead.
            for r in 0..buf.len() {
                let mv = buf[r];
                let needs_test =
                    mv.piece.piece_type == PieceType::King || mv.move_type == MoveType::EnPassant;
                if !needs_test || self.is_legal_move_fast(mv) {
                    buf[w] = mv;
                    w += 1;
                }
            }
        } else {
            for r in 0..buf.len() {
                let mv = buf[r];
                if self.is_legal_with(mv, ctx) {
                    buf[w] = mv;
                    w += 1;
                }
            }
        }
        buf.truncate(w);
    }

    /// Generate legal tactical moves (captures and promotions) into a
    /// caller-owned buffer. Exactly the set quiescence searches outside
    /// check evasion, in the same order as filtering
    /// [`Board::generate_legal_moves_into`]: only captures and promotions are generated
    /// (quiets never are), and each gets the same legality test as in the full list.
    pub fn generate_legal_tacticals_into(&mut self, buf: &mut Vec<Move>) {
        self.generate_pseudo_legal_tacticals_into(buf);
        let ctx = self.legality_context();

        let mut w = 0;
        for r in 0..buf.len() {
            let mv = buf[r];
            if self.is_legal_with(mv, ctx) {
                buf[w] = mv;
                w += 1;
            }
        }
        buf.truncate(w);
    }

    /// True if any legal quiet (non-tactical) move exists.
    ///
    /// Early-exit scan: generates one piece's moves at a time (pawns first, the king last,
    /// as in the full list) and stops at the first legal quiet, so a position with a quiet
    /// pawn move never generates the other pieces' moves. Used by quiescence to tell a quiet
    /// position (stand pat) from stalemate (no legal moves at all). `buf` is scratch and is
    /// left empty.
    pub fn has_legal_quiet(&mut self, buf: &mut Vec<Move>) -> bool {
        let ctx = self.legality_context();
        let color_idx = self.side_to_move as usize;
        let friendly = self.color_bitboard[color_idx];
        let enemy = self.color_bitboard[self.side_to_move.opposite() as usize];
        for piece_type in [
            PieceType::Pawn,
            PieceType::Knight,
            PieceType::Bishop,
            PieceType::Rook,
            PieceType::Queen,
            PieceType::King,
        ] {
            for from in self.piece_bitboards[color_idx][piece_type as usize] {
                buf.clear();
                self.generate_piece_moves(piece_type, from, friendly, enemy, buf);
                for r in 0..buf.len() {
                    let mv = buf[r];
                    if !mv.is_tactical() && self.is_legal_with(mv, ctx) {
                        buf.clear();
                        return true;
                    }
                }
            }
        }
        buf.clear();
        false
    }

    /// The legal moves when the side to move is in check, generated directly instead of by
    /// filtering every pseudo-legal move with a make and unmake each. Returns false, leaving
    /// `buf` alone, when there is no king in check to evade (no king, or a check the attack
    /// tables cannot name), and the caller falls back to the general filter.
    ///
    /// In the same order as [`Board::generate_legal_moves_into`] always produced them. With
    /// two checkers only the king can move. With one, any other piece must capture the checker
    /// or block its ray (the `targets`), and a pinned piece never can; the king moves to
    /// squares the enemy does not attack once it has left its own.
    fn generate_evasions_into(&mut self, buf: &mut Vec<Move>, ctx: LegalityContext) -> bool {
        let color = self.side_to_move;
        let enemy_color = color.opposite();
        let (king_sq, checkers) = (ctx.king_sq, ctx.checkers);
        if checkers.is_empty() {
            return false;
        }

        buf.clear();
        let friendly = self.color_bitboard[color as usize];
        let enemy = self.color_bitboard[enemy_color as usize];

        if checkers.count_pieces() == 1 {
            let checker_sq = checkers.first_square().unwrap();
            let king_bit = Bitboard(1u64 << king_sq.index());
            let checker_bit = Bitboard(1u64 << checker_sq.index());
            // The squares between a sliding checker and the king (empty for a knight or pawn,
            // which cannot be blocked).
            let between = if ATTACK_TABLE
                .rook_attacks(king_sq, Bitboard::EMPTY)
                .is_set(checker_sq)
            {
                ATTACK_TABLE.rook_attacks(king_sq, checker_bit)
                    & ATTACK_TABLE.rook_attacks(checker_sq, king_bit)
            } else if ATTACK_TABLE
                .bishop_attacks(king_sq, Bitboard::EMPTY)
                .is_set(checker_sq)
            {
                ATTACK_TABLE.bishop_attacks(king_sq, checker_bit)
                    & ATTACK_TABLE.bishop_attacks(checker_sq, king_bit)
            } else {
                Bitboard::EMPTY
            };
            let targets = checkers | between;
            // The ordinary generators skip squares held by `friendly` and only mark a move as
            // a capture when `enemy` holds its target: restricting both to `targets` leaves
            // exactly the moves that capture the checker or block.
            let friendly_in_targets = friendly | !targets;
            let enemy_in_targets = enemy & targets;
            // En passant removes a pawn from a square other than the one it lands on: it
            // evades when that pawn is the checker, or when it lands on a blocking square.
            let ep_allowed = self.en_passant_square.is_some_and(|ep| {
                let captured_rank = if color == Color::White {
                    ep.rank().wrapping_sub(1)
                } else {
                    ep.rank() + 1
                };
                targets.is_set(ep)
                    || captured_rank < 8
                        && checkers.is_set(Square::from_coords(ep.file(), captured_rank))
            });

            let movable = !ctx.pinned;
            let by_type = self.piece_bitboards[color as usize];
            for square in by_type[PieceType::Pawn as usize] & movable {
                self.generate_pawn_moves_in::<true>(
                    square,
                    enemy_in_targets,
                    targets,
                    ep_allowed,
                    &mut *buf,
                );
            }
            for square in by_type[PieceType::Knight as usize] & movable {
                self.generate_knight_moves(square, friendly_in_targets, enemy_in_targets, buf);
            }
            for square in by_type[PieceType::Bishop as usize] & movable {
                self.generate_bishop_moves(square, friendly_in_targets, enemy_in_targets, buf);
            }
            for square in by_type[PieceType::Rook as usize] & movable {
                self.generate_rook_moves(square, friendly_in_targets, enemy_in_targets, buf);
            }
            for square in by_type[PieceType::Queen as usize] & movable {
                self.generate_queen_moves(square, friendly_in_targets, enemy_in_targets, buf);
            }

            if ep_allowed {
                // Taking en passant can still uncover a rank or diagonal onto the king.
                let mut w = 0;
                for r in 0..buf.len() {
                    let mv = buf[r];
                    if mv.move_type != MoveType::EnPassant || self.is_legal_move_fast(mv) {
                        buf[w] = mv;
                        w += 1;
                    }
                }
                buf.truncate(w);
            }
        }

        // The king, last as in the full list; it cannot castle out of check.
        let king = Piece {
            piece_type: PieceType::King,
            color,
        };
        let mut without_king = self.all_pieces;
        without_king.clear(king_sq);
        for to in ATTACK_TABLE.king_attacks(king_sq) & !friendly {
            if self.is_square_attacked_with_occupancy(to, enemy_color, without_king) {
                continue;
            }
            let (move_type, captured) = if enemy.is_set(to) {
                (MoveType::Capture, self.piece_at(to))
            } else {
                (MoveType::Normal, None)
            };
            buf.push(Move {
                from: king_sq,
                to,
                move_type,
                piece: king,
                captured,
            });
        }
        true
    }

    /// The enemy pieces of `by_color` that attack `square`.
    fn checkers_of(&self, square: Square, by_color: Color) -> Bitboard {
        let enemy = &self.piece_bitboards[by_color as usize];
        let diagonal = enemy[PieceType::Bishop as usize] | enemy[PieceType::Queen as usize];
        let straight = enemy[PieceType::Rook as usize] | enemy[PieceType::Queen as usize];
        (ATTACK_TABLE.pawn_attacks(square, by_color.opposite()) & enemy[PieceType::Pawn as usize])
            | (ATTACK_TABLE.knight_attacks(square) & enemy[PieceType::Knight as usize])
            | (ATTACK_TABLE.bishop_attacks(square, self.all_pieces) & diagonal)
            | (ATTACK_TABLE.rook_attacks(square, self.all_pieces) & straight)
    }

    /// What the legality filter needs to know about the position, computed once per node: the
    /// checkers and the pinned pieces, which the evasion generator and every move test share.
    fn legality_context(&self) -> LegalityContext {
        let color = self.side_to_move;
        let enemy = color.opposite();
        let king_bb = self.piece_bitboards[color as usize][PieceType::King as usize];
        let Some(king_sq) = king_bb.into_iter().next() else {
            return LegalityContext {
                test_all: true,
                pinned: Bitboard::EMPTY,
                king_sq: Square::from_index(0),
                checkers: Bitboard::EMPTY,
            };
        };
        let checkers = self.checkers_of(king_sq, enemy);
        // An enemy king next to ours (an impossible position, but a FEN can say it) also
        // attacks the square, though it is not a checker the evasion generator can name.
        let king_touches = !(ATTACK_TABLE.king_attacks(king_sq)
            & self.piece_bitboards[enemy as usize][PieceType::King as usize])
            .is_empty();

        LegalityContext {
            test_all: !checkers.is_empty() || king_touches,
            pinned: self.pinned_pieces(king_sq),
            king_sq,
            checkers,
        }
    }

    /// The side to move's pieces that are pinned to its king on `king_sq`.
    ///
    /// By ray: the own pieces first on a ray from the king are the candidates; with them taken
    /// off the board, an enemy slider of that kind on the ray pins the candidate it sees from
    /// the other side (nothing else lies between), so one more lookup per slider finds it.
    fn pinned_pieces(&self, king_sq: Square) -> Bitboard {
        let color = self.side_to_move;
        let e = color.opposite() as usize;
        let own = self.color_bitboard[color as usize];
        let queens = self.piece_bitboards[e][PieceType::Queen as usize];
        let occupancy = self.all_pieces;

        let mut pinned = Bitboard::EMPTY;
        let rooks_queens = self.piece_bitboards[e][PieceType::Rook as usize] | queens;
        if !(ATTACK_TABLE.rook_attacks(king_sq, Bitboard::EMPTY) & rooks_queens).is_empty() {
            let blockers = ATTACK_TABLE.rook_attacks(king_sq, occupancy) & own;
            let snipers = ATTACK_TABLE.rook_attacks(king_sq, occupancy ^ blockers) & rooks_queens;
            for sniper in snipers {
                pinned |= ATTACK_TABLE.rook_attacks(sniper, occupancy) & blockers;
            }
        }
        let bishops_queens = self.piece_bitboards[e][PieceType::Bishop as usize] | queens;
        if !(ATTACK_TABLE.bishop_attacks(king_sq, Bitboard::EMPTY) & bishops_queens).is_empty() {
            let blockers = ATTACK_TABLE.bishop_attacks(king_sq, occupancy) & own;
            let snipers =
                ATTACK_TABLE.bishop_attacks(king_sq, occupancy ^ blockers) & bishops_queens;
            for sniper in snipers {
                pinned |= ATTACK_TABLE.bishop_attacks(sniper, occupancy) & blockers;
            }
        }

        pinned
    }

    /// Legality of a pseudo-legal move given the per-position `ctx`.
    ///
    /// With the king not in check, a move by a piece that is neither the king nor pinned cannot
    /// expose it, so it needs no test. A pinned piece (one slider's ray lies between it and the
    /// king) is legal exactly when it stays on the line through the king and itself, which also
    /// covers capturing the pinner: no make needed. King moves and en passant (which removes
    /// two pawns from a rank at once) are made and checked; so is every move when in check.
    #[inline]
    fn is_legal_with(&mut self, mv: Move, ctx: LegalityContext) -> bool {
        if ctx.test_all
            || mv.piece.piece_type == PieceType::King
            || mv.move_type == MoveType::EnPassant
        {
            return self.is_legal_move_fast(mv);
        }
        !ctx.pinned.is_set(mv.from) || on_line_through(ctx.king_sq, mv.from, mv.to)
    }

    /// True if `mv` is exactly one of the moves [`Board::generate_legal_moves_into`] would
    /// produce here (same squares, type, piece and captured piece), without generating them
    /// all: only the moving piece's moves are generated, into `scratch`.
    ///
    /// For a move from somewhere else (a transposition-table hash move, which may come from a
    /// colliding position), so anything at all may be passed in.
    pub fn is_legal_generated(&mut self, mv: Move, scratch: &mut Vec<Move>) -> bool {
        if mv.piece.color != self.side_to_move || self.piece_at(mv.from) != Some(mv.piece) {
            return false;
        }
        scratch.clear();
        let friendly = self.color_bitboard[self.side_to_move as usize];
        let enemy = self.color_bitboard[self.side_to_move.opposite() as usize];
        self.generate_piece_moves(mv.piece.piece_type, mv.from, friendly, enemy, scratch);
        if !scratch.contains(&mv) {
            return false;
        }
        let ctx = self.legality_context();
        self.is_legal_with(mv, ctx)
    }

    /// True if the side to move has a legal en passant capture. A pawn beside the double-pushed
    /// one is not enough: the capture may expose its king (a pinned pawn, or both pawns leaving
    /// the king's rank).
    pub(crate) fn en_passant_is_legal(&mut self) -> bool {
        let Some(ep) = self.en_passant_square else {
            return false;
        };
        let us = self.side_to_move;
        // The double-pushed pawn stands behind the square, on the capturers' rank.
        let rank = if us == Color::White {
            ep.rank() - 1
        } else {
            ep.rank() + 1
        };
        let pawn = Piece {
            piece_type: PieceType::Pawn,
            color: us,
        };
        let captured = Piece {
            piece_type: PieceType::Pawn,
            color: us.opposite(),
        };
        let files = [
            ep.file().checked_sub(1),
            (ep.file() < 7).then(|| ep.file() + 1),
        ];
        for from in files
            .into_iter()
            .flatten()
            .map(|f| Square::from_coords(f, rank))
        {
            if self.piece_at(from) == Some(pawn)
                && self.is_legal_move_fast(Move {
                    from,
                    to: ep,
                    move_type: MoveType::EnPassant,
                    piece: pawn,
                    captured: Some(captured),
                })
            {
                return true;
            }
        }
        false
    }

    /// Legality test via do/undo on `self` (no clone). Must agree exactly
    /// with [`Board::is_legal_move`].
    fn is_legal_move_fast(&mut self, mv: Move) -> bool {
        if mv.piece.piece_type == PieceType::King && mv.move_type != MoveType::Castle {
            // A king move is legal when the destination is not attacked once the king has left
            // its square (it must not hide a slider's ray); nothing else moves, so the move
            // needs no make/unmake. Castling (the rook moves too) still takes the general path.
            let mut occupancy = self.all_pieces;
            occupancy.clear(mv.from);
            return !self.is_square_attacked_with_occupancy(
                mv.to,
                mv.piece.color.opposite(),
                occupancy,
            );
        }
        let state = self.do_move(mv);

        let our_color = mv.piece.color;
        let king_bb = self.piece_bitboards[our_color as usize][PieceType::King as usize];

        let ok = if king_bb.is_empty() {
            false
        } else {
            let king_square = king_bb.into_iter().next().unwrap();
            !self.is_square_attacked(king_square, our_color.opposite())
        };

        self.undo_move(mv, state);
        ok
    }

    pub fn winner(&self) -> Option<Color> {
        if self.is_checkmate() {
            Some(self.side_to_move.opposite()) // Op wins
        } else {
            None
        }
    }

    pub fn is_draw_by_fifty_moves(&self) -> bool {
        self.halfmove_clock >= 100
    }

    /// Dead position per FIDE: no sequence of legal moves can produce checkmate.
    ///
    /// K v K, K+minor v K, and any number of bishops that all stand on squares of the same
    /// colour (K+B v K+B with same-coloured bishops included). K+N v K+N, K+N v K+B and
    /// opposite-coloured bishops are NOT dead: mate is possible, if only by a blunder.
    pub fn is_insufficient_material(&self) -> bool {
        let (knights, bishops) = match self.minors_only() {
            Some(m) => m,
            None => return false,
        };
        match (knights.count_pieces(), bishops.count_pieces()) {
            (0, _) => self.same_colour_squares(bishops),
            (1, 0) => true,
            _ => false,
        }
    }

    /// Material that cannot force checkmate against correct defence: the dead positions
    /// above plus K+N+N v K and pawnless opposite-coloured K+B v K+B. The evaluator
    /// scores these as draws.
    pub fn is_drawn_material(&self) -> bool {
        let (knights, bishops) = match self.minors_only() {
            Some(m) => m,
            None => return false,
        };
        let (n, b) = (knights.count_pieces(), bishops.count_pieces());
        match (n, b) {
            (0, _) => {
                if self.same_colour_squares(bishops) {
                    return true;
                }
                // Opposite-coloured bishops, one each and nothing else.
                b == 2
                    && self
                        .piece_bitboard(Color::White, PieceType::Bishop)
                        .count_pieces()
                        == 1
                    && self
                        .piece_bitboard(Color::Black, PieceType::Bishop)
                        .count_pieces()
                        == 1
            }
            (1, 0) => true,
            // K+N+N v K: both knights belong to one side.
            (2, 0) => {
                self.piece_bitboard(Color::White, PieceType::Knight)
                    .count_pieces()
                    != 1
            }
            _ => false,
        }
    }

    /// (knights, bishops) of both colours if the board holds nothing but kings and minor
    /// pieces, otherwise None.
    fn minors_only(&self) -> Option<(crate::Bitboard, crate::Bitboard)> {
        let mut heavy = crate::Bitboard::EMPTY;
        let mut knights = crate::Bitboard::EMPTY;
        let mut bishops = crate::Bitboard::EMPTY;
        for color in [Color::White, Color::Black] {
            heavy = heavy
                | self.piece_bitboard(color, PieceType::Pawn)
                | self.piece_bitboard(color, PieceType::Rook)
                | self.piece_bitboard(color, PieceType::Queen);
            knights |= self.piece_bitboard(color, PieceType::Knight);
            bishops |= self.piece_bitboard(color, PieceType::Bishop);
        }
        if heavy.is_empty() {
            Some((knights, bishops))
        } else {
            None
        }
    }

    /// True if every square in `bb` has the same colour (vacuously true when empty).
    fn same_colour_squares(&self, bb: crate::Bitboard) -> bool {
        let mut light = false;
        let mut dark = false;
        for sq in bb {
            if (sq.file() + sq.rank()) % 2 == 1 {
                light = true;
            } else {
                dark = true;
            }
        }
        !(light && dark)
    }

    pub fn generate_pseudo_legal_moves(&self) -> Vec<Move> {
        let mut moves = Vec::with_capacity(256);
        self.generate_pseudo_legal_moves_into(&mut moves);
        moves
    }

    /// Generate pseudo-legal moves into a caller-owned buffer.
    pub fn generate_pseudo_legal_moves_into(&self, moves: &mut Vec<Move>) {
        moves.clear();
        let color = self.side_to_move;
        let color_idx = color as usize;
        // Loaded once per node instead of once per piece.
        let friendly = self.color_bitboard[color_idx];
        let enemy = self.color_bitboard[color.opposite() as usize];
        let by_type = &self.piece_bitboards[color_idx];

        for square in by_type[PieceType::Pawn as usize] {
            self.generate_pawn_moves(square, enemy, &mut *moves);
        }
        for square in by_type[PieceType::Knight as usize] {
            self.generate_knight_moves(square, friendly, enemy, &mut *moves);
        }
        for square in by_type[PieceType::Bishop as usize] {
            self.generate_bishop_moves(square, friendly, enemy, &mut *moves);
        }
        for square in by_type[PieceType::Rook as usize] {
            self.generate_rook_moves(square, friendly, enemy, &mut *moves);
        }
        for square in by_type[PieceType::Queen as usize] {
            self.generate_queen_moves(square, friendly, enemy, &mut *moves);
        }
        for square in by_type[PieceType::King as usize] {
            self.generate_king_moves(square, friendly, enemy, &mut *moves);
        }
    }

    /// Pseudo-legal moves of the one piece of type `piece_type` on `from`.
    fn generate_piece_moves(
        &self,
        piece_type: PieceType,
        from: Square,
        friendly: Bitboard,
        enemy: Bitboard,
        moves: &mut Vec<Move>,
    ) {
        match piece_type {
            PieceType::Pawn => self.generate_pawn_moves(from, enemy, moves),
            PieceType::Knight => self.generate_knight_moves(from, friendly, enemy, moves),
            PieceType::Bishop => self.generate_bishop_moves(from, friendly, enemy, moves),
            PieceType::Rook => self.generate_rook_moves(from, friendly, enemy, moves),
            PieceType::Queen => self.generate_queen_moves(from, friendly, enemy, moves),
            PieceType::King => self.generate_king_moves(from, friendly, enemy, moves),
        }
    }

    /// The captures and promotions among [`Board::generate_pseudo_legal_moves_into`]'s moves,
    /// in the same order, without generating the quiet moves (or castling) at all.
    pub fn generate_pseudo_legal_tacticals_into(&self, moves: &mut Vec<Move>) {
        moves.clear();
        let color = self.side_to_move;
        let color_idx = color as usize;
        let friendly = self.color_bitboard[color_idx];
        let enemy = self.color_bitboard[color.opposite() as usize];
        let by_type = &self.piece_bitboards[color_idx];
        // The ordinary piece generators skip squares held by `friendly`. Counting every square
        // that is not an enemy piece as friendly leaves them only the captures.
        let not_capturable = friendly | !enemy;

        for square in by_type[PieceType::Pawn as usize] {
            self.generate_pawn_tacticals(square, enemy, &mut *moves);
        }
        for square in by_type[PieceType::Knight as usize] {
            self.generate_knight_moves(square, not_capturable, enemy, &mut *moves);
        }
        for square in by_type[PieceType::Bishop as usize] {
            self.generate_bishop_moves(square, not_capturable, enemy, &mut *moves);
        }
        for square in by_type[PieceType::Rook as usize] {
            self.generate_rook_moves(square, not_capturable, enemy, &mut *moves);
        }
        for square in by_type[PieceType::Queen as usize] {
            self.generate_queen_moves(square, not_capturable, enemy, &mut *moves);
        }
        for from in by_type[PieceType::King as usize] {
            let piece = Piece {
                piece_type: PieceType::King,
                color,
            };
            for to in ATTACK_TABLE.king_attacks(from) & enemy {
                moves.push(Move {
                    from,
                    to,
                    move_type: MoveType::Capture,
                    piece,
                    captured: self.piece_at(to),
                });
            }
        }
    }

    /// A pawn's captures (with promotion), en passant and promotion pushes: the tactical part
    /// of [`Board::generate_pawn_moves`], in the same order.
    fn generate_pawn_tacticals(&self, from: Square, enemy: Bitboard, moves: &mut Vec<Move>) {
        let color = self.side_to_move;
        let piece = Piece {
            piece_type: PieceType::Pawn,
            color,
        };
        let (direction, promotion_rank) = match color {
            Color::White => (1i8, 7u8),
            Color::Black => (-1i8, 0u8),
        };
        const PROMOTIONS: [PieceType; 4] = [
            PieceType::Queen,
            PieceType::Rook,
            PieceType::Bishop,
            PieceType::Knight,
        ];

        let attacks = ATTACK_TABLE.pawn_attacks(from, color);
        for to in attacks & enemy {
            let captured = self.piece_at(to);
            if to.rank() == promotion_rank {
                for promo_piece in PROMOTIONS {
                    moves.push(Move {
                        from,
                        to,
                        move_type: MoveType::Promotion(promo_piece),
                        piece,
                        captured,
                    });
                }
            } else {
                moves.push(Move {
                    from,
                    to,
                    move_type: MoveType::Capture,
                    piece,
                    captured,
                });
            }
        }

        if let Some(ep_square) = self.en_passant_square
            && attacks.is_set(ep_square)
        {
            moves.push(Move {
                from,
                to: ep_square,
                move_type: MoveType::EnPassant,
                piece,
                captured: Some(Piece {
                    piece_type: PieceType::Pawn,
                    color: color.opposite(),
                }),
            });
        }

        // A push is tactical only when it promotes.
        let new_rank = (from.rank() as i8 + direction) as u8;
        if new_rank == promotion_rank {
            let to = Square::from_coords(from.file(), new_rank);
            if !self.all_pieces.is_set(to) {
                for promo_piece in PROMOTIONS {
                    moves.push(Move {
                        from,
                        to,
                        move_type: MoveType::Promotion(promo_piece),
                        piece,
                        captured: None,
                    });
                }
            }
        }
    }

    fn generate_knight_moves(
        &self,
        from: Square,
        friendly: Bitboard,
        enemy: Bitboard,
        moves: &mut Vec<Move>,
    ) {
        let color = self.side_to_move;
        let piece = Piece {
            piece_type: PieceType::Knight,
            color,
        };

        let attacks = ATTACK_TABLE.knight_attacks(from);

        let quiet_targets = attacks & !friendly & !enemy;

        for to in quiet_targets {
            moves.push(Move {
                from,
                to,
                move_type: MoveType::Normal,
                piece,
                captured: None,
            });
        }

        let capture_targets = attacks & enemy;
        for to in capture_targets {
            let captured = unsafe { self.mailbox.get_unchecked(to.index()) };
            moves.push(Move {
                from,
                to,
                move_type: MoveType::Capture,
                piece,
                captured: *captured,
            });
        }
    }

    fn generate_bishop_moves(
        &self,
        from: Square,
        friendly: Bitboard,
        enemy: Bitboard,
        moves: &mut Vec<Move>,
    ) {
        let color = self.side_to_move;
        let piece = Piece {
            piece_type: PieceType::Bishop,
            color,
        };

        // Get bishop attacks considering blockers
        let attacks = ATTACK_TABLE.bishop_attacks(from, self.all_pieces);

        // Filter out squares with friendly pieces
        let valid_targets = attacks & !friendly;

        // In square order (the search's move ordering breaks ties by generation order), but
        // only a capture needs the mailbox lookup: the enemy bitboard says which ones are.
        for to in valid_targets {
            let (move_type, captured) = if enemy.is_set(to) {
                (MoveType::Capture, self.piece_at(to))
            } else {
                (MoveType::Normal, None)
            };
            moves.push(Move {
                from,
                to,
                move_type,
                piece,
                captured,
            });
        }
    }

    fn generate_rook_moves(
        &self,
        from: Square,
        friendly: Bitboard,
        enemy: Bitboard,
        moves: &mut Vec<Move>,
    ) {
        let color = self.side_to_move;
        let piece = Piece {
            piece_type: PieceType::Rook,
            color,
        };

        // Get rook attacks considering blockers
        let attacks = ATTACK_TABLE.rook_attacks(from, self.all_pieces);

        // Filter out squares with friendly pieces
        let valid_targets = attacks & !friendly;

        // In square order (the search's move ordering breaks ties by generation order), but
        // only a capture needs the mailbox lookup: the enemy bitboard says which ones are.
        for to in valid_targets {
            let (move_type, captured) = if enemy.is_set(to) {
                (MoveType::Capture, self.piece_at(to))
            } else {
                (MoveType::Normal, None)
            };
            moves.push(Move {
                from,
                to,
                move_type,
                piece,
                captured,
            });
        }
    }

    fn generate_queen_moves(
        &self,
        from: Square,
        friendly: Bitboard,
        enemy: Bitboard,
        moves: &mut Vec<Move>,
    ) {
        let color = self.side_to_move;
        let piece = Piece {
            piece_type: PieceType::Queen,
            color,
        };

        // Queen moves = rook moves + bishop moves
        let attacks = ATTACK_TABLE.queen_attacks(from, self.all_pieces);

        // Filter out squares with friendly pieces
        let valid_targets = attacks & !friendly;

        // In square order (the search's move ordering breaks ties by generation order), but
        // only a capture needs the mailbox lookup: the enemy bitboard says which ones are.
        for to in valid_targets {
            let (move_type, captured) = if enemy.is_set(to) {
                (MoveType::Capture, self.piece_at(to))
            } else {
                (MoveType::Normal, None)
            };
            moves.push(Move {
                from,
                to,
                move_type,
                piece,
                captured,
            });
        }
    }

    fn generate_king_moves(
        &self,
        from: Square,
        friendly: Bitboard,
        enemy: Bitboard,
        moves: &mut Vec<Move>,
    ) {
        let color = self.side_to_move;
        let piece = Piece {
            piece_type: PieceType::King,
            color,
        };

        // Get all king attacks from the attack table
        let attacks = ATTACK_TABLE.king_attacks(from);

        // Filter out squares with friendly pieces
        let valid_targets = attacks & !friendly;

        // In square order (the search's move ordering breaks ties by generation order), but
        // only a capture needs the mailbox lookup: the enemy bitboard says which ones are.
        for to in valid_targets {
            let (move_type, captured) = if enemy.is_set(to) {
                (MoveType::Capture, self.piece_at(to))
            } else {
                (MoveType::Normal, None)
            };
            moves.push(Move {
                from,
                to,
                move_type,
                piece,
                captured,
            });
        }

        // Generate castling moves
        self.generate_castling_moves(from, moves);
    }

    fn generate_castling_moves(&self, from: Square, moves: &mut Vec<Move>) {
        let color = self.side_to_move;
        let piece = Piece {
            piece_type: PieceType::King,
            color,
        };

        // Fast path: no rights at all (common case). Checked before the
        // attack tests below so nodes that cannot castle pay nothing.
        if self.castling_rights == CastlingRights::none() {
            return;
        }

        // The king must be on its home square and the corresponding rook
        // must be on its home square; otherwise the rights are stale
        // (reachable only from an inconsistent FEN).
        let (king_home, ks_rook_sq, qs_rook_sq) = match color {
            Color::White => (
                Square::from_coords(4, 0),
                Square::from_coords(7, 0),
                Square::from_coords(0, 0),
            ),
            Color::Black => (
                Square::from_coords(4, 7),
                Square::from_coords(7, 7),
                Square::from_coords(0, 7),
            ),
        };
        if from != king_home {
            return;
        }
        let rook_home = |sq: Square| {
            self.piece_at(sq)
                == Some(Piece {
                    piece_type: PieceType::Rook,
                    color,
                })
        };
        // Cheap structural preconditions for either side (right held, rook
        // home, transit squares empty, ignoring attacks). When neither side
        // is structurally clear -- the usual case, pieces still stand
        // between king and rook -- skip every attack test.
        let home_rank = king_home.rank();
        let empty = |file: u8| !self.all_pieces.is_set(Square::from_coords(file, home_rank));
        let (ks_right, qs_right) = match color {
            Color::White => (
                self.castling_rights.white_kingside(),
                self.castling_rights.white_queenside(),
            ),
            Color::Black => (
                self.castling_rights.black_kingside(),
                self.castling_rights.black_queenside(),
            ),
        };
        let ks_clear = ks_right && rook_home(ks_rook_sq) && empty(5) && empty(6);
        let qs_clear = qs_right && rook_home(qs_rook_sq) && empty(3) && empty(2) && empty(1);
        if !ks_clear && !qs_clear {
            return;
        }
        // Can't castle out of check.
        if self.is_square_attacked(from, color.opposite()) {
            return;
        }

        match color {
            Color::White => {
                // White kingside castling
                if self.castling_rights.white_kingside() && rook_home(ks_rook_sq) {
                    let f1 = Square::from_coords(5, 0);
                    let g1 = Square::from_coords(6, 0);

                    // Check squares are empty
                    if !self.all_pieces.is_set(f1) && !self.all_pieces.is_set(g1) {
                        // Check king doesn't pass through or land in check
                        if !self.is_square_attacked(f1, Color::Black)
                            && !self.is_square_attacked(g1, Color::Black)
                        {
                            moves.push(Move {
                                from,
                                to: g1,
                                move_type: MoveType::Castle,
                                piece,
                                captured: None,
                            });
                        }
                    }
                }

                // White queenside castling
                if self.castling_rights.white_queenside() && rook_home(qs_rook_sq) {
                    let d1 = Square::from_coords(3, 0);
                    let c1 = Square::from_coords(2, 0);
                    let b1 = Square::from_coords(1, 0);

                    // Check squares are empty
                    if !self.all_pieces.is_set(d1)
                        && !self.all_pieces.is_set(c1)
                        && !self.all_pieces.is_set(b1)
                    {
                        // Check king doesn't pass through or land in check
                        if !self.is_square_attacked(d1, Color::Black)
                            && !self.is_square_attacked(c1, Color::Black)
                        {
                            moves.push(Move {
                                from,
                                to: c1,
                                move_type: MoveType::Castle,
                                piece,
                                captured: None,
                            });
                        }
                    }
                }
            }
            Color::Black => {
                // Black kingside castling
                if self.castling_rights.black_kingside() && rook_home(ks_rook_sq) {
                    let f8 = Square::from_coords(5, 7);
                    let g8 = Square::from_coords(6, 7);

                    if !self.all_pieces.is_set(f8)
                        && !self.all_pieces.is_set(g8)
                        && !self.is_square_attacked(f8, Color::White)
                        && !self.is_square_attacked(g8, Color::White)
                    {
                        moves.push(Move {
                            from,
                            to: g8,
                            move_type: MoveType::Castle,
                            piece,
                            captured: None,
                        });
                    }
                }

                // Black queenside castling
                if self.castling_rights.black_queenside() && rook_home(qs_rook_sq) {
                    let d8 = Square::from_coords(3, 7);
                    let c8 = Square::from_coords(2, 7);
                    let b8 = Square::from_coords(1, 7);

                    if !self.all_pieces.is_set(d8)
                        && !self.all_pieces.is_set(c8)
                        && !self.all_pieces.is_set(b8)
                        && !self.is_square_attacked(d8, Color::White)
                        && !self.is_square_attacked(c8, Color::White)
                    {
                        moves.push(Move {
                            from,
                            to: c8,
                            move_type: MoveType::Castle,
                            piece,
                            captured: None,
                        });
                    }
                }
            }
        }
    }

    fn generate_pawn_moves(&self, from: Square, enemy: Bitboard, moves: &mut Vec<Move>) {
        self.generate_pawn_moves_in::<false>(from, enemy, Bitboard::FULL, true, moves);
    }

    /// A pawn's pseudo-legal moves. With `RESTRICTED`, a push (single or double) must land on
    /// `targets` and en passant is generated only if `ep_allowed`; captures are limited by
    /// the caller through `enemy`. The unrestricted generator compiles to the same code as
    /// before the restriction existed.
    fn generate_pawn_moves_in<const RESTRICTED: bool>(
        &self,
        from: Square,
        enemy: Bitboard,
        targets: Bitboard,
        ep_allowed: bool,
        moves: &mut Vec<Move>,
    ) {
        let color = self.side_to_move;
        let piece = Piece {
            piece_type: PieceType::Pawn,
            color,
        };

        let rank = from.rank();
        let file = from.file();

        // Determine direction and special ranks based on color
        let (direction, start_rank, promotion_rank) = match color {
            Color::White => (1i8, 1u8, 7u8),
            Color::Black => (-1i8, 6u8, 0u8),
        };

        // Pawn captures (including normal captures and en passant)
        let attacks = ATTACK_TABLE.pawn_attacks(from, color);
        let capture_targets = attacks & enemy;

        for to in capture_targets {
            let captured = self.piece_at(to);

            // Check if this is a promotion capture
            if to.rank() == promotion_rank {
                // Generate all 4 promotion moves
                for promo_piece in [
                    PieceType::Queen,
                    PieceType::Rook,
                    PieceType::Bishop,
                    PieceType::Knight,
                ] {
                    moves.push(Move {
                        from,
                        to,
                        move_type: MoveType::Promotion(promo_piece),
                        piece,
                        captured,
                    });
                }
            } else {
                moves.push(Move {
                    from,
                    to,
                    move_type: MoveType::Capture,
                    piece,
                    captured,
                });
            }
        }

        // En passant capture
        if let Some(ep_square) = self.en_passant_square
            && attacks.is_set(ep_square)
            && (!RESTRICTED || ep_allowed)
        {
            let captured_pawn = Piece {
                piece_type: PieceType::Pawn,
                color: color.opposite(),
            };
            moves.push(Move {
                from,
                to: ep_square,
                move_type: MoveType::EnPassant,
                piece,
                captured: Some(captured_pawn),
            });
        }

        // Single pawn push
        let new_rank = (rank as i8 + direction) as u8;
        let mut single_empty = false;
        if new_rank < 8 {
            let to = Square::from_coords(file, new_rank);

            if !self.all_pieces.is_set(to) {
                single_empty = true;
                if RESTRICTED && !targets.is_set(to) {
                    // Neither blocks nor captures the checker: no single push.
                } else if new_rank == promotion_rank {
                    // Generate all 4 promotion moves
                    for promo_piece in [
                        PieceType::Queen,
                        PieceType::Rook,
                        PieceType::Bishop,
                        PieceType::Knight,
                    ] {
                        moves.push(Move {
                            from,
                            to,
                            move_type: MoveType::Promotion(promo_piece),
                            piece,
                            captured: None,
                        });
                    }
                } else {
                    moves.push(Move {
                        from,
                        to,
                        move_type: MoveType::Normal,
                        piece,
                        captured: None,
                    });
                }
            }
        }

        // Double pawn push from starting position: the single-push square
        // is already known empty (checked above) when it is in range, which
        // it always is from the start rank.
        if rank == start_rank && single_empty {
            let double_push_rank = (rank as i8 + 2 * direction) as u8;
            let double_push_sq = Square::from_coords(file, double_push_rank);

            if !self.all_pieces.is_set(double_push_sq)
                && (!RESTRICTED || targets.is_set(double_push_sq))
            {
                moves.push(Move {
                    from,
                    to: double_push_sq,
                    move_type: MoveType::Normal,
                    piece,
                    captured: None,
                });
            }
        }
    }

    /// Check if a square is attacked by a given color
    #[inline]
    pub fn is_square_attacked(&self, square: Square, by_color: Color) -> bool {
        self.is_square_attacked_with_occupancy(square, by_color, self.all_pieces)
    }

    /// [`Board::is_square_attacked`] with the sliders' rays blocked by `occupancy` instead of
    /// the board's own pieces. A king stepping away from a slider's line is still attacked
    /// along it, so king-move tests clear the king's own square from the occupancy.
    #[inline]
    fn is_square_attacked_with_occupancy(
        &self,
        square: Square,
        by_color: Color,
        occupancy: Bitboard,
    ) -> bool {
        // Check for pawn attacks
        let pawn_attacks = ATTACK_TABLE.pawn_attacks(square, by_color.opposite());
        let enemy_pawns = self.piece_bitboards[by_color as usize][PieceType::Pawn as usize];
        if !(pawn_attacks & enemy_pawns).is_empty() {
            return true;
        }

        // Check for knight attacks
        let knight_attacks = ATTACK_TABLE.knight_attacks(square);
        let enemy_knights = self.piece_bitboards[by_color as usize][PieceType::Knight as usize];
        if !(knight_attacks & enemy_knights).is_empty() {
            return true;
        }

        // Check for bishop/queen attacks (diagonal). Skip the magic
        // lookup entirely when the enemy has no diagonal sliders.
        let enemy_bishops = self.piece_bitboards[by_color as usize][PieceType::Bishop as usize];
        let enemy_queens = self.piece_bitboards[by_color as usize][PieceType::Queen as usize];
        if !(enemy_bishops | enemy_queens).is_empty() {
            let bishop_attacks = ATTACK_TABLE.bishop_attacks(square, occupancy);
            if !(bishop_attacks & (enemy_bishops | enemy_queens)).is_empty() {
                return true;
            }
        }

        // Check for rook/queen attacks (straight). Skip the magic lookup
        // entirely when the enemy has no straight sliders.
        let enemy_rooks = self.piece_bitboards[by_color as usize][PieceType::Rook as usize];
        if !(enemy_rooks | enemy_queens).is_empty() {
            let rook_attacks = ATTACK_TABLE.rook_attacks(square, occupancy);
            if !(rook_attacks & (enemy_rooks | enemy_queens)).is_empty() {
                return true;
            }
        }

        // Check for king attacks
        let king_attacks = ATTACK_TABLE.king_attacks(square);
        let enemy_king = self.piece_bitboards[by_color as usize][PieceType::King as usize];
        if !(king_attacks & enemy_king).is_empty() {
            return true;
        }

        false
    }

    /// True when playing `mv` (a move by the side to move, as produced by
    /// move generation for this position) leaves the opponent in check.
    ///
    /// This is exactly `make; is_in_check; unmake` without making the move:
    /// the opponent king is tested against the mover's piece bitboards and
    /// the occupancy *after* the move. Adjusting both accounts for direct
    /// checks by the moved (or promoted, or castled-rook) piece, discovered
    /// checks from vacated squares (including both pawns leaving in en
    /// passant), and a captured piece ceasing to block a slider.
    pub fn gives_check(&self, mv: &Move) -> bool {
        let mover = mv.piece.color;
        let enemy_king = self.piece_bitboards[mover.opposite() as usize][PieceType::King as usize];
        if enemy_king.is_empty() {
            return false;
        }
        let king_square = enemy_king.into_iter().next().unwrap();

        // Squares vacated / occupied by castling's rook, if any.
        let castle_rook = if mv.move_type == MoveType::Castle {
            Some(match (mover, mv.to.file()) {
                (Color::White, 6) => (Square::from_coords(7, 0), Square::from_coords(5, 0)),
                (Color::White, 2) => (Square::from_coords(0, 0), Square::from_coords(3, 0)),
                (Color::Black, 6) => (Square::from_coords(7, 7), Square::from_coords(5, 7)),
                (Color::Black, 2) => (Square::from_coords(0, 7), Square::from_coords(3, 7)),
                _ => return false,
            })
        } else {
            None
        };

        // Occupancy after the move.
        let mut occ = self.all_pieces;
        occ.clear(mv.from);
        if let Some(capture_square) = capture_square_of(mv) {
            occ.clear(capture_square);
        }
        occ.set(mv.to);
        if let Some((rook_from, rook_to)) = castle_rook {
            occ.clear(rook_from);
            occ.set(rook_to);
        }

        let final_type = match mv.move_type {
            MoveType::Promotion(promo_type) => promo_type,
            _ => mv.piece.piece_type,
        };
        // The mover's bitboard for `pt` after the move.
        let bb_after = |pt: PieceType| -> Bitboard {
            let mut bb = self.piece_bitboards[mover as usize][pt as usize];
            if mv.piece.piece_type == pt {
                bb.clear(mv.from);
            }
            if final_type == pt {
                bb.set(mv.to);
            }
            if pt == PieceType::Rook
                && let Some((rook_from, rook_to)) = castle_rook
            {
                bb.clear(rook_from);
                bb.set(rook_to);
            }
            bb
        };

        // Same attack tests as `is_square_attacked`, on the after-move
        // bitboards and occupancy.
        let pawn_attacks = ATTACK_TABLE.pawn_attacks(king_square, mover.opposite());
        if !(pawn_attacks & bb_after(PieceType::Pawn)).is_empty() {
            return true;
        }
        let knight_attacks = ATTACK_TABLE.knight_attacks(king_square);
        if !(knight_attacks & bb_after(PieceType::Knight)).is_empty() {
            return true;
        }
        let bishops = bb_after(PieceType::Bishop);
        let queens = bb_after(PieceType::Queen);
        if !(bishops | queens).is_empty() {
            let attacks = ATTACK_TABLE.bishop_attacks(king_square, occ);
            if !(attacks & (bishops | queens)).is_empty() {
                return true;
            }
        }
        let rooks = bb_after(PieceType::Rook);
        if !(rooks | queens).is_empty() {
            let attacks = ATTACK_TABLE.rook_attacks(king_square, occ);
            if !(attacks & (rooks | queens)).is_empty() {
                return true;
            }
        }
        let king_attacks = ATTACK_TABLE.king_attacks(king_square);
        !(king_attacks & bb_after(PieceType::King)).is_empty()
    }

    /// Check if a pseudo-legal move is actually legal (doesn't leave king in check)
    pub fn is_legal_move(&self, mv: Move) -> bool {
        // Make a copy of the board and apply the move
        let mut board_copy = self.clone();
        board_copy.make_move_unchecked(mv);

        // Find our king
        let our_color = self.side_to_move;
        let king_bb = board_copy.piece_bitboards[our_color as usize][PieceType::King as usize];

        // King should exist
        if king_bb.is_empty() {
            return false;
        }

        let king_square = king_bb.into_iter().next().unwrap();

        // Check if king is in check
        !board_copy.is_square_attacked(king_square, our_color.opposite())
    }

    /// Make a move without checking legality (used internally for testing)
    fn make_move_unchecked(&mut self, mv: Move) {
        let color = mv.piece.color;
        let piece_type = mv.piece.piece_type;

        // Remove piece from origin square
        self.piece_bitboards[color as usize][piece_type as usize].clear(mv.from);
        self.color_bitboard[color as usize].clear(mv.from);
        self.all_pieces.clear(mv.from);
        self.mailbox[mv.from.index()] = None;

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

            // Remove captured piece
            self.piece_bitboards[captured.color as usize][captured.piece_type as usize]
                .clear(capture_square);
            self.color_bitboard[captured.color as usize].clear(capture_square);
            self.all_pieces.clear(capture_square);
            self.mailbox[capture_square.index()] = None;
        }

        // Place piece on destination square
        let final_piece_type = match mv.move_type {
            MoveType::Promotion(promo_type) => promo_type,
            _ => piece_type,
        };

        self.piece_bitboards[color as usize][final_piece_type as usize].set(mv.to);
        self.color_bitboard[color as usize].set(mv.to);
        self.all_pieces.set(mv.to);
        self.mailbox[mv.to.index()] = Some(Piece {
            piece_type: final_piece_type,
            color,
        });

        // Handle castling - move the rook
        if mv.move_type == MoveType::Castle {
            let (rook_from, rook_to) = match (color, mv.to.file()) {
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
            };

            // Move rook
            self.piece_bitboards[color as usize][PieceType::Rook as usize].clear(rook_from);
            self.color_bitboard[color as usize].clear(rook_from);
            self.all_pieces.clear(rook_from);
            self.mailbox[rook_from.index()] = None;

            self.piece_bitboards[color as usize][PieceType::Rook as usize].set(rook_to);
            self.color_bitboard[color as usize].set(rook_to);
            self.all_pieces.set(rook_to);
            self.mailbox[rook_to.index()] = Some(Piece {
                piece_type: PieceType::Rook,
                color,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tactical_key(mv: &Move) -> (usize, usize, String, Option<Piece>) {
        (
            mv.from.index(),
            mv.to.index(),
            format!("{:?}", mv.move_type),
            mv.captured,
        )
    }

    /// Tactical set must equal the tactical subset of full legal moves,
    /// in the same order, on many positions (including promotions, EP,
    /// checks and pins).
    #[test]
    fn test_tacticals_match_filtered_legals() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 1",
            "2k5/3rP3/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/2q5/4N3/8/8/4K3 w - - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
            "k7/8/4P3/8/8/8/8/4K3 w - - 0 1",
            "r1bq1rk1/pp1pppbp/2n2np1/2p5/2P5/2N2NP1/PP1PPPBP/R1BQ1RK1 w - - 0 1",
        ];
        for fen in fens {
            let mut board = Board::from_fen(fen).unwrap();
            let full = board.generate_legal_moves();
            let expected: Vec<_> = full
                .iter()
                .filter(|m| m.is_tactical())
                .map(tactical_key)
                .collect();

            let mut buf = Vec::new();
            board.generate_legal_tacticals_into(&mut buf);
            let got: Vec<_> = buf.iter().map(tactical_key).collect();

            assert_eq!(got, expected, "tactical mismatch in {}", fen);

            // has_legal_quiet agrees with full-list quiet existence.
            let any_quiet = full.iter().any(|m| !m.is_tactical());
            assert_eq!(
                board.has_legal_quiet(&mut buf),
                any_quiet,
                "quiet probe in {}",
                fen
            );
        }
    }

    /// `gives_check` agrees with make + `is_in_check` + unmake for every legal
    /// move: exhaustively to depth 2 from the perft positions (covering
    /// castling, en passant and promotions), then on deterministic random
    /// playouts from them for deeper, varied positions.
    #[test]
    fn gives_check_matches_make_and_is_in_check() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1",
            "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
            "4k3/8/8/q1pP1K2/8/8/8/8 w - c6 0 1",
            // Discovered checks (knight uncovering a rook on the file, a
            // bishop on the diagonal), castling giving check with the rook
            // landing on the king's file, and an en-passant capture that
            // uncovers a rook along the rank both pawns vacate.
            "4k3/8/8/8/8/8/4N3/4R2K w - - 0 1",
            "7k/8/8/8/8/2N5/1B6/K7 w - - 0 1",
            "5k2/8/8/8/8/8/8/R3K2R w KQ - 0 1",
            "8/8/8/k2pP2R/8/8/8/4K3 w - d6 0 1",
        ];

        fn check_all(board: &mut Board, depth: u8, counts: &mut (u64, u64, u64, u64, u64)) {
            let moves = board.generate_legal_moves();
            for &mv in &moves {
                let expected = {
                    let undo = board.do_move(mv);
                    let in_check = board.is_in_check();
                    board.undo_move(mv, undo);
                    in_check
                };
                assert_eq!(
                    board.gives_check(&mv),
                    expected,
                    "gives_check mismatch for {mv:?}"
                );
                counts.0 += 1;
                counts.1 += u64::from(expected);
                counts.2 += u64::from(mv.move_type == MoveType::Castle);
                counts.3 += u64::from(mv.move_type == MoveType::EnPassant);
                counts.4 += u64::from(matches!(mv.move_type, MoveType::Promotion(_)));
            }
            if depth == 0 {
                return;
            }
            for &mv in &moves {
                let undo = board.do_move(mv);
                check_all(board, depth - 1, &mut *counts);
                board.undo_move(mv, undo);
            }
        }

        let mut counts = (0u64, 0u64, 0u64, 0u64, 0u64);
        for fen in fens {
            let mut board = Board::from_fen(fen).unwrap();
            check_all(&mut board, 2, &mut counts);
        }
        // Deterministic pseudo-random playouts (LCG) from the same positions.
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        for fen in fens {
            for _ in 0..16 {
                let mut board = Board::from_fen(fen).unwrap();
                for _ in 0..120 {
                    let moves = board.generate_legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    for &mv in &moves {
                        let expected = {
                            let undo = board.do_move(mv);
                            let in_check = board.is_in_check();
                            board.undo_move(mv, undo);
                            in_check
                        };
                        assert_eq!(
                            board.gives_check(&mv),
                            expected,
                            "gives_check mismatch for {mv:?} after playout from {fen}"
                        );
                        counts.0 += 1;
                        counts.1 += u64::from(expected);
                        counts.2 += u64::from(mv.move_type == MoveType::Castle);
                        counts.3 += u64::from(mv.move_type == MoveType::EnPassant);
                        counts.4 += u64::from(matches!(mv.move_type, MoveType::Promotion(_)));
                    }
                    let mv = moves[next() % moves.len()];
                    board.do_move(mv);
                }
            }
        }
        let (checked, checks, castles, en_passants, promotions) = counts;
        assert!(checked > 100_000, "too few moves tested: {checked}");
        assert!(checks > 0, "no checking moves tested");
        assert!(castles > 0, "no castling moves tested");
        assert!(en_passants > 0, "no en passant moves tested");
        assert!(promotions > 0, "no promotion moves tested");
    }

    /// `is_legal_generated` accepts exactly the generated legal moves: every move of every
    /// position is tried in every other position, so foreign, stale and illegal moves all occur.
    #[test]
    fn is_legal_generated_matches_the_generator() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/8/8/q1pP1K2/8/8/8/8 w - c6 0 1",
            "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
            "4k3/8/8/8/8/8/4q3/4K3 w - - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
            "r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1",
            "2k5/3rP3/8/8/8/8/8/4K3 w - - 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 1",
        ];
        let boards: Vec<Board> = fens.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        let mut all: Vec<Move> = Vec::new();
        for b in &boards {
            all.extend(b.generate_pseudo_legal_moves());
            all.extend(
                Board {
                    side_to_move: b.side_to_move.opposite(),
                    ..b.clone()
                }
                .generate_pseudo_legal_moves(),
            );
        }
        let mut scratch = Vec::new();
        for (b, fen) in boards.iter().zip(fens) {
            let mut board = b.clone();
            let legal = board.generate_legal_moves();
            for &mv in &all {
                assert_eq!(
                    board.is_legal_generated(mv, &mut scratch),
                    legal.contains(&mv),
                    "{mv:?} in {fen}"
                );
            }
        }
    }

    /// The fast legality filter (pins computed once per node) must give exactly the moves of the
    /// make-a-copy reference, in the same order, in positions built to break shortcuts.
    #[test]
    fn fast_legality_matches_the_reference() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", // rook pin along a rank
            "4k3/8/8/8/1b6/8/3N4/4K3 w - - 0 1",         // knight pinned by a bishop
            "4k3/4r3/8/8/8/4B3/8/4K3 w - - 0 1",         // bishop pinned on the file
            "4k3/8/8/8/8/2q5/3P4/4K3 w - - 0 1", // pawn pinned diagonally, may capture the pinner? no
            "4k3/8/8/q1pP1K2/8/8/8/8 w - c6 0 1", // en passant exposing the king on a rank
            "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1", // en passant, queen on the rank
            "4k3/8/8/8/8/8/4q3/4K3 w - - 0 1",   // in check, king may capture
            "4k3/8/8/8/8/5n2/8/4K1R1 w - - 0 1", // not in check, pinned nothing
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", // castling both sides
            "r3k2r/8/8/8/8/5q2/8/R3K2R w KQkq - 0 1", // castling through an attacked square
            "4k3/8/8/2b5/8/8/3B4/4K3 w - - 0 1", // two bishops: only the blocker is pinned
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1", // promotions
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",     // bare kings
            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",    // stalemate
            "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",    // checkmate
        ];
        for fen in fens {
            let mut board = Board::from_fen(fen).unwrap();
            let reference = board.generate_legal_moves();
            let mut fast = Vec::new();
            board.generate_legal_moves_into(&mut fast);
            assert_eq!(fast, reference, "mismatch in {}", fen);

            // The tactical and quiet probes share the same filter.
            let mut tacticals = Vec::new();
            board.generate_legal_tacticals_into(&mut tacticals);
            let expected: Vec<_> = reference
                .iter()
                .copied()
                .filter(|m| m.is_tactical())
                .collect();
            assert_eq!(tacticals, expected, "tacticals differ in {}", fen);
            let mut scratch = Vec::new();
            assert_eq!(
                board.has_legal_quiet(&mut scratch),
                reference.iter().any(|m| !m.is_tactical()),
                "quiet probe differs in {}",
                fen
            );
        }
    }
}
