//! Move Ordering
//!
//! Sorts moves to maximize alpha-beta cutoffs.
//! Good move ordering can reduce search tree from O(b^d) to O(b^(d/2)).
//!
//! # Move Priority Order
//! 1. Hash move (from transposition table)
//! 2. Good captures (MVV-LVA, winning/equal exchanges)
//! 3. Killer moves (quiet moves that caused cutoffs at this ply)
//! 4. Quiet moves ordered by history heuristic
//! 5. Bad captures (losing exchanges)

use std::mem::MaybeUninit;

use crate::Board;
use crate::bitboard::Bitboard;
use crate::board::{Move, MoveType};
use crate::magic::ATTACK_TABLE;
use crate::types::{Color, PieceType, Square};

use super::history::{HistoryTable, PieceTo, PieceToScores};
use super::killer_moves::KILLERS_PER_PLY;

/// Maximum moves in any legal position (fixed buffer size).
pub const MAX_MOVES: usize = 256;

/// Score constants for move ordering.
pub mod scores {
    /// Hash move from transposition table.
    pub const HASH_MOVE: i32 = 100_000_000;
    /// Good capture base score.
    pub const GOOD_CAPTURE: i32 = 50_000_000;
    /// Killer move bonus.
    pub const KILLER_PRIMARY: i32 = 40_000_000;
    pub const KILLER_SECONDARY: i32 = 39_000_000;
    /// Base score for quiet moves (history added to this).
    pub const QUIET_BASE: i32 = 0;
    /// Bad capture penalty.
    pub const BAD_CAPTURE: i32 = -50_000_000;
}

/// Piece values for SEE (Static Exchange Evaluation).
/// Using standard centipawn values.
pub const SEE_PIECE_VALUES: [i32; 6] = [
    100,   // Pawn
    320,   // Knight
    330,   // Bishop
    500,   // Rook
    900,   // Queen
    20000, // King (very high to prevent king captures)
];

/// MVV-LVA (Most Valuable Victim - Least Valuable Aggressor) values.
///
/// Higher scores for capturing valuable pieces with cheap pieces.
/// Format: MVV_LVA[attacker][victim]
pub const MVV_LVA: [[i32; 6]; 6] = [
    // Victim:    P    N    B    R    Q    K
    /* P */ [105, 205, 305, 405, 505, 605],
    /* N */ [104, 204, 304, 404, 504, 604],
    /* B */ [103, 203, 303, 403, 503, 603],
    /* R */ [102, 202, 302, 402, 502, 602],
    /* Q */ [101, 201, 301, 401, 501, 601],
    /* K */ [100, 200, 300, 400, 500, 600],
];

/// A move with an associated score for sorting.
#[derive(Clone, Copy, Debug)]
pub struct ScoredMove {
    pub mv: Move,
    pub score: i32,
    /// True for captures whose SEE has not been computed yet.
    /// `score` holds an upper bound (GOOD_CAPTURE + MVV-LVA) until then.
    pub needs_see: bool,
    /// True once SEE found the capture losing; `score` is then `BAD_CAPTURE + see`.
    pub losing: bool,
}

impl ScoredMove {
    pub fn new(mv: Move, score: i32) -> Self {
        Self {
            mv,
            score,
            needs_see: false,
            losing: false,
        }
    }
}

/// What the orderer already knows about a move's exchange (SEE) value when it hands the move out.
///
/// The pruning that follows can use it instead of running SEE a second time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeeClass {
    /// Not computed: a hash move, a quiet move, a promotion. Ask [`see`].
    Unknown,
    /// A capture whose SEE is at least zero (the value itself was not needed).
    NotLosing,
    /// A capture whose SEE is negative, with the value.
    Losing(i32),
}

impl SeeClass {
    /// `see(board, mv) < threshold`, answered from the known class when it decides it and by
    /// running SEE otherwise. The result is exactly that of calling [`see`].
    #[inline]
    pub fn see_below(self, board: &Board, mv: &Move, threshold: i32) -> bool {
        match self {
            SeeClass::Losing(value) => value < threshold,
            // SEE >= 0, so it is below no threshold that is zero or less.
            SeeClass::NotLosing if threshold <= 0 => false,
            SeeClass::NotLosing | SeeClass::Unknown => see(board, mv) < threshold,
        }
    }
}

/// Move ordering context for a single node.
///
/// Owns a fixed-size stack buffer — no heap allocation, and no borrow of
/// the killer/history tables (killer moves are copied out at construction,
/// history scores are folded into `score` eagerly), so the search loop can
/// freely use `&mut` board and tables while iterating.
pub struct MoveOrderer {
    /// Scored moves (only `..len` entries are valid).
    moves: [MaybeUninit<ScoredMove>; MAX_MOVES],
    /// Number of valid entries in `moves`.
    len: usize,
    /// Current index in the move list.
    current: usize,
    /// Hash move to prioritize.
    hash_move: Option<Move>,
    /// Killer moves copied out for this ply.
    killers: [Option<Move>; KILLERS_PER_PLY],
}

impl MoveOrderer {
    /// Create a new move orderer for the given position.
    ///
    /// # Arguments
    /// * `board` - The current position
    /// * `moves` - Legal moves to order
    /// * `hash_move` - Best move from transposition table (if any)
    /// * `killers` - Killer moves for this ply (copied out, no borrow kept)
    /// * `history` - History table reference (only borrowed during scoring)
    /// * `continuations` - Continuation history rows for the moves one and two plies back,
    ///   added to a quiet move's history score
    pub fn new(
        board: &Board,
        moves: &[Move],
        hash_move: Option<Move>,
        killers: [Option<Move>; KILLERS_PER_PLY],
        history: &HistoryTable,
        continuations: &[&PieceToScores],
    ) -> Self {
        debug_assert!(moves.len() <= MAX_MOVES);
        let mut orderer = Self {
            moves: [const { MaybeUninit::uninit() }; MAX_MOVES],
            len: moves.len().min(MAX_MOVES),
            current: 0,
            hash_move,
            killers,
        };
        for (i, mv) in moves.iter().take(MAX_MOVES).enumerate() {
            orderer.moves[i].write(ScoredMove::new(*mv, 0));
        }
        orderer.score_moves(board, history, continuations);
        orderer
    }

    /// The initialized prefix `..len` of the move buffer.
    #[inline(always)]
    fn live(moves: &mut [MaybeUninit<ScoredMove>; MAX_MOVES], len: usize) -> &mut [ScoredMove] {
        // SAFETY: `new` writes every slot below `len` before anything reads them, and
        // `MaybeUninit<T>` has the same layout as `T`.
        unsafe { std::slice::from_raw_parts_mut(moves.as_mut_ptr().cast::<ScoredMove>(), len) }
    }

    /// Score all moves for ordering.
    fn score_moves(
        &mut self,
        board: &Board,
        history: &HistoryTable,
        continuations: &[&PieceToScores],
    ) {
        let color = board.side_to_move();
        let killers = self.killers;
        let hash_move = self.hash_move;
        let moves = Self::live(&mut self.moves, self.len);

        for sm in moves.iter_mut() {
            let mv = sm.mv;

            // Hash move gets highest priority.
            if let Some(hash_mv) = &hash_move
                && mv == *hash_mv
            {
                sm.score = scores::HASH_MOVE;
                continue;
            }

            // Captures are scored by SEE or MVV-LVA.
            // SEE is computed lazily in next(): the provisional score is an
            // upper bound (all good captures keep it), so selection order is
            // identical to eager scoring while most SEEs are never run.
            if let Some(captured) = mv.captured {
                sm.score =
                    scores::GOOD_CAPTURE + mvv_lva_score(mv.piece.piece_type, captured.piece_type);
                sm.needs_see = true;
                continue;
            }

            // Promotions are valuable.
            if let MoveType::Promotion(promo_type) = mv.move_type {
                sm.score = scores::GOOD_CAPTURE + SEE_PIECE_VALUES[promo_type as usize];
                continue;
            }

            // Killer moves get priority for quiet moves.
            if let Some(slot) = killer_slot(&killers, &mv) {
                sm.score = if slot == 0 {
                    scores::KILLER_PRIMARY
                } else {
                    scores::KILLER_SECONDARY
                };
                continue;
            }

            // Quiet moves use history heuristic.
            let key = PieceTo::of(&mv);
            let cont: i32 = continuations.iter().map(|row| row[key.index()]).sum();
            sm.score = scores::QUIET_BASE + history.get(color, &mv) + cont;
        }
    }

    /// Get the next best move using partial sorting.
    ///
    /// Uses selection sort to find the best remaining move,
    /// which is more efficient than full sorting when we expect
    /// early cutoffs. Captures carry a provisional upper-bound score
    /// until selected; their SEE is computed on first selection, and
    /// the order is exactly that of eager scoring.
    pub fn next(&mut self, board: &Board) -> Option<Move> {
        self.next_classified(board).map(|(mv, _)| mv)
    }

    /// [`next`](Self::next), with what the orderer learned about the move's SEE on the way.
    pub fn next_classified(&mut self, board: &Board) -> Option<(Move, SeeClass)> {
        if self.current >= self.len {
            return None;
        }

        let current = self.current;
        let moves = Self::live(&mut self.moves, self.len);
        loop {
            // Find the best move from current position onwards.
            let mut best_idx = current;
            let mut best_score = moves[current].score;

            for (i, sm) in moves.iter().enumerate().skip(current + 1) {
                if sm.score > best_score {
                    best_score = sm.score;
                    best_idx = i;
                }
            }

            let mut class = if moves[best_idx].losing {
                // Downgraded by an earlier scan of this call or of a previous one.
                SeeClass::Losing(moves[best_idx].score - scores::BAD_CAPTURE)
            } else {
                SeeClass::Unknown
            };
            // Resolve a provisional capture score via SEE.
            if moves[best_idx].needs_see {
                let mv = moves[best_idx].mv;
                let see_score = see(board, &mv);
                moves[best_idx].needs_see = false;
                if see_score >= 0 {
                    // Good capture: the provisional score (base + MVV-LVA) was already its
                    // final one, so the scan would pick it again. Take it now.
                    class = SeeClass::NotLosing;
                } else {
                    // Bad capture: negative score, which can lose its place; scan again.
                    moves[best_idx].score = scores::BAD_CAPTURE + see_score;
                    moves[best_idx].losing = true;
                    continue;
                }
            }

            // Swap best move to current position.
            moves.swap(current, best_idx);
            let mv = moves[current].mv;
            self.current += 1;

            return Some((mv, class));
        }
    }

    /// Check if there are more moves to try.
    pub fn has_moves(&self) -> bool {
        self.current < self.len
    }

    /// Get the number of remaining moves.
    pub fn remaining(&self) -> usize {
        self.len - self.current
    }
}

/// Look up a move in a copied-out killer pair (same semantics as
/// `KillerMoveTable::is_killer`: slot 0 is primary).
fn killer_slot(killers: &[Option<Move>; KILLERS_PER_PLY], mv: &Move) -> Option<usize> {
    for (slot, killer) in killers.iter().enumerate() {
        if *killer == Some(*mv) {
            return Some(slot);
        }
    }
    None
}

/// Calculate MVV-LVA score for a capture.
///
/// # Arguments
/// * `attacker` - The piece type making the capture
/// * `victim` - The piece type being captured
#[inline]
pub fn mvv_lva_score(attacker: PieceType, victim: PieceType) -> i32 {
    MVV_LVA[attacker as usize][victim as usize]
}

/// Get all attackers to a square for a given color.
///
/// Returns a bitboard of all pieces of the given color that attack the square.
fn get_attackers(board: &Board, square: Square, by_color: Color, occupied: u64) -> u64 {
    let occupied_bb = Bitboard(occupied);

    // Pawn attackers
    let pawn_attacks = ATTACK_TABLE.pawn_attacks(square, by_color.opposite());
    let pawns = board.piece_bitboard(by_color, PieceType::Pawn).0 & pawn_attacks.0;

    // Knight attackers
    let knight_attacks = ATTACK_TABLE.knight_attacks(square);
    let knights = board.piece_bitboard(by_color, PieceType::Knight).0 & knight_attacks.0;

    // Bishop/Queen attackers (diagonal)
    let bishop_attacks = ATTACK_TABLE.bishop_attacks(square, occupied_bb);
    let bishops = board.piece_bitboard(by_color, PieceType::Bishop).0 & bishop_attacks.0;
    let queens_diag = board.piece_bitboard(by_color, PieceType::Queen).0 & bishop_attacks.0;

    // Rook/Queen attackers (straight)
    let rook_attacks = ATTACK_TABLE.rook_attacks(square, occupied_bb);
    let rooks = board.piece_bitboard(by_color, PieceType::Rook).0 & rook_attacks.0;
    let queens_straight = board.piece_bitboard(by_color, PieceType::Queen).0 & rook_attacks.0;

    // King attackers
    let king_attacks = ATTACK_TABLE.king_attacks(square);
    let king = board.piece_bitboard(by_color, PieceType::King).0 & king_attacks.0;

    pawns | knights | bishops | rooks | (queens_diag | queens_straight) | king
}

/// Get the least valuable attacker from a set of attackers.
///
/// Returns the piece type and clears it from the attackers bitboard.
/// The cheapest attacker in `attackers`, as its piece type and the single bit that is that piece.
fn get_least_valuable_attacker(
    board: &Board,
    attackers: u64,
    color: Color,
) -> Option<(PieceType, u64)> {
    // Check pieces in order of value (least to most).
    for piece_type in [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ] {
        let pieces = board.piece_bitboard(color, piece_type).0;
        let overlap = attackers & pieces;
        if overlap != 0 {
            // One attacker of this type: the lowest set bit of *its* bitboard.
            return Some((piece_type, overlap & overlap.wrapping_neg()));
        }
    }
    None
}

/// Perform Static Exchange Evaluation (SEE) on a capture.
///
/// Determines if a capture sequence is winning, losing, or equal.
/// Used to separate good captures from bad captures.
///
/// # Arguments
/// * `board` - The current position
/// * `mv` - The capture move to evaluate
///
/// # Returns
/// The material balance after all recaptures (positive = winning).
pub fn see(board: &Board, mv: &Move) -> i32 {
    // Non-captures always have SEE of 0.
    let captured = match mv.captured {
        Some(c) => c,
        None => return 0,
    };

    let target_square = mv.to;
    let mut occupied = board.all_pieces().0;

    // Remove the attacking piece from occupied.
    occupied &= !(1u64 << mv.from.index());

    // Get the value of the initial capture.
    let mut gain = [0i32; 32];
    let mut depth = 0;
    gain[depth] = SEE_PIECE_VALUES[captured.piece_type as usize];

    // The piece on the target square after the initial capture.
    let mut attacker_piece = mv.piece.piece_type;
    let mut side_to_move = mv.piece.color.opposite();

    // Get all attackers to the target square.
    let mut attackers = get_attackers(board, target_square, Color::White, occupied)
        | get_attackers(board, target_square, Color::Black, occupied);

    loop {
        depth += 1;
        if depth >= 32 {
            break;
        }

        // Negamax the gain.
        gain[depth] = SEE_PIECE_VALUES[attacker_piece as usize] - gain[depth - 1];

        // Pruning: if we can't improve, stop.
        if (-gain[depth - 1]).max(gain[depth]) < 0 {
            break;
        }

        // Get attackers for current side.
        let side_attackers = attackers & board.color_bitboard(side_to_move).0 & occupied;

        if side_attackers == 0 {
            break;
        }

        // Find the least valuable attacker.
        let next_attacker = get_least_valuable_attacker(board, side_attackers, side_to_move);

        match next_attacker {
            Some((piece, bit)) => {
                // Remove this attacker (and not just the lowest-numbered one, which may be a
                // more valuable piece) from occupied and attackers.
                occupied &= !bit;
                attackers &= occupied;

                // Add any x-ray attackers that are now revealed.
                let new_attackers = get_attackers(board, target_square, Color::White, occupied)
                    | get_attackers(board, target_square, Color::Black, occupied);
                attackers |= new_attackers & occupied;

                attacker_piece = piece;
                side_to_move = side_to_move.opposite();
            }
            None => break,
        }
    }

    // Unwind the gain stack.
    while depth > 1 {
        depth -= 1;
        gain[depth - 1] = -(-gain[depth - 1]).max(gain[depth]);
    }

    gain[0]
}

/// Check if a capture is likely good (winning or equal exchange).
///
/// Fast approximation of SEE for move ordering.
#[inline]
pub fn is_good_capture(board: &Board, mv: &Move) -> bool {
    see(board, mv) >= 0
}

/// Score captures for quiescence search into a stack buffer.
///
/// Uses MVV-LVA ordering without killer/history heuristics.
/// Returns the number of valid entries. Same score formula as before;
/// selection order is the caller's job (selection-sort like `MoveOrderer`).
pub fn order_captures_into(captures: &[Move], buf: &mut [ScoredMove; MAX_MOVES]) -> usize {
    let n = captures.len().min(MAX_MOVES);
    for (i, mv) in captures.iter().take(MAX_MOVES).enumerate() {
        let score = if let Some(captured) = mv.captured {
            mvv_lva_score(mv.piece.piece_type, captured.piece_type)
        } else {
            // Promotions without captures.
            if let MoveType::Promotion(promo_type) = mv.move_type {
                SEE_PIECE_VALUES[promo_type as usize]
            } else {
                0
            }
        };
        buf[i] = ScoredMove::new(*mv, score);
    }
    n
}

#[cfg(test)]
mod tests {
    /// After a recapture the piece taken off the board must be the cheapest attacker that was
    /// chosen, not whichever attacker has the lowest square number.
    #[test]
    fn least_valuable_attacker_returns_the_bit_of_the_piece_it_picked() {
        // Black rook on a5 (square 32) and pawn on d6 (square 43) both attack e5.
        let board = Board::from_fen("4k3/8/3p4/r3N3/8/8/8/4K3 b - - 0 1").unwrap();
        let attackers = board.color_bitboard(Color::Black).0
            & (board.piece_bitboard(Color::Black, PieceType::Rook).0
                | board.piece_bitboard(Color::Black, PieceType::Pawn).0);
        let (piece, bit) = get_least_valuable_attacker(&board, attackers, Color::Black).unwrap();
        assert_eq!(piece, PieceType::Pawn);
        assert_eq!(bit, 1u64 << 43);
    }

    use super::super::killer_moves::KillerMoveTable;
    use super::*;
    use crate::board::MoveType;
    use crate::types::Piece;

    fn make_move(from: &str, to: &str, piece_type: PieceType, color: Color) -> Move {
        Move {
            from: Square::from_algebraic(from).unwrap(),
            to: Square::from_algebraic(to).unwrap(),
            move_type: MoveType::Normal,
            piece: Piece { piece_type, color },
            captured: None,
        }
    }

    fn make_capture(
        from: &str,
        to: &str,
        attacker: PieceType,
        victim: PieceType,
        color: Color,
    ) -> Move {
        Move {
            from: Square::from_algebraic(from).unwrap(),
            to: Square::from_algebraic(to).unwrap(),
            move_type: MoveType::Capture,
            piece: Piece {
                piece_type: attacker,
                color,
            },
            captured: Some(Piece {
                piece_type: victim,
                color: color.opposite(),
            }),
        }
    }

    // ==================== MVV-LVA Tests ====================

    #[test]
    fn test_mvv_lva_pawn_takes_queen() {
        let score = mvv_lva_score(PieceType::Pawn, PieceType::Queen);
        assert_eq!(score, 505);
    }

    #[test]
    fn test_mvv_lva_queen_takes_pawn() {
        let score = mvv_lva_score(PieceType::Queen, PieceType::Pawn);
        assert_eq!(score, 101);
    }

    #[test]
    fn test_mvv_lva_ordering() {
        // PxQ should score higher than QxP.
        let pxq = mvv_lva_score(PieceType::Pawn, PieceType::Queen);
        let qxp = mvv_lva_score(PieceType::Queen, PieceType::Pawn);
        assert!(pxq > qxp);

        // NxQ should score higher than NxP.
        let nxq = mvv_lva_score(PieceType::Knight, PieceType::Queen);
        let nxp = mvv_lva_score(PieceType::Knight, PieceType::Pawn);
        assert!(nxq > nxp);

        // PxN should score higher than QxN (same victim, cheaper attacker).
        let pxn = mvv_lva_score(PieceType::Pawn, PieceType::Knight);
        let qxn = mvv_lva_score(PieceType::Queen, PieceType::Knight);
        assert!(pxn > qxn);
    }

    // ==================== MoveOrderer Tests ====================

    #[test]
    fn test_hash_move_first() {
        let board = Board::default();
        let killers = KillerMoveTable::new();
        let history = HistoryTable::new();

        let mv1 = make_move("e2", "e4", PieceType::Pawn, Color::White);
        let mv2 = make_move("d2", "d4", PieceType::Pawn, Color::White);
        let mv3 = make_move("g1", "f3", PieceType::Knight, Color::White);

        let moves = vec![mv1, mv2, mv3];
        let hash_move = Some(mv2);

        let mut orderer = MoveOrderer::new(
            &board,
            &moves,
            hash_move,
            killers.get_killers(0),
            &history,
            &[],
        );

        // Hash move should be returned first.
        assert_eq!(orderer.next(&board), Some(mv2));
    }

    #[test]
    fn test_killer_move_priority() {
        let board = Board::default();
        let mut killers = KillerMoveTable::new();
        let history = HistoryTable::new();

        let quiet1 = make_move("e2", "e4", PieceType::Pawn, Color::White);
        let quiet2 = make_move("d2", "d4", PieceType::Pawn, Color::White);
        let quiet3 = make_move("g1", "f3", PieceType::Knight, Color::White);

        // Store quiet2 as a killer move at ply 5.
        killers.store(5, quiet2);

        let moves = vec![quiet1, quiet2, quiet3];
        let mut orderer =
            MoveOrderer::new(&board, &moves, None, killers.get_killers(5), &history, &[]);

        // Killer move should be returned first.
        assert_eq!(orderer.next(&board), Some(quiet2));
    }

    #[test]
    fn test_capture_ordering() {
        // Test that good captures are ordered by MVV-LVA.
        let pxq = mvv_lva_score(PieceType::Pawn, PieceType::Queen);
        let nxr = mvv_lva_score(PieceType::Knight, PieceType::Rook);
        let bxn = mvv_lva_score(PieceType::Bishop, PieceType::Knight);

        assert!(pxq > nxr);
        assert!(nxr > bxn);
    }

    #[test]
    fn test_orderer_exhaustion() {
        let board = Board::default();
        let killers = KillerMoveTable::new();
        let history = HistoryTable::new();

        let mv1 = make_move("e2", "e4", PieceType::Pawn, Color::White);
        let mv2 = make_move("d2", "d4", PieceType::Pawn, Color::White);

        let moves = vec![mv1, mv2];
        let mut orderer =
            MoveOrderer::new(&board, &moves, None, killers.get_killers(0), &history, &[]);

        assert!(orderer.has_moves());
        assert_eq!(orderer.remaining(), 2);

        orderer.next(&board);
        assert!(orderer.has_moves());
        assert_eq!(orderer.remaining(), 1);

        orderer.next(&board);
        assert!(!orderer.has_moves());
        assert_eq!(orderer.remaining(), 0);

        assert_eq!(orderer.next(&board), None);
    }

    /// The orderer's `next` as it was before it took a winning capture at once: resolve the
    /// provisional winner's SEE, then always scan again.
    fn next_with_rescan(orderer: &mut MoveOrderer, board: &Board) -> Option<Move> {
        if orderer.current >= orderer.len {
            return None;
        }
        let current = orderer.current;
        let moves = MoveOrderer::live(&mut orderer.moves, orderer.len);
        loop {
            let mut best_idx = current;
            let mut best_score = moves[current].score;
            for (i, sm) in moves.iter().enumerate().skip(current + 1) {
                if sm.score > best_score {
                    best_score = sm.score;
                    best_idx = i;
                }
            }
            if moves[best_idx].needs_see {
                let mv = moves[best_idx].mv;
                let see_score = see(board, &mv);
                moves[best_idx].needs_see = false;
                moves[best_idx].score = if see_score >= 0 {
                    scores::GOOD_CAPTURE
                        + mvv_lva_score(mv.piece.piece_type, mv.captured.unwrap().piece_type)
                } else {
                    scores::BAD_CAPTURE + see_score
                };
                continue;
            }
            moves.swap(current, best_idx);
            let mv = moves[current].mv;
            orderer.current += 1;
            return Some(mv);
        }
    }

    #[test]
    fn taking_a_winning_capture_at_once_keeps_the_order_and_the_prune_decisions() {
        const FENS: [&str; 8] = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
            "r2q1rk1/pp2ppbp/2np1np1/2pP4/4P1b1/2N1BN2/PPP1BPPP/R2Q1RK1 w - - 0 9",
            "r1b2rk1/2q1bppp/p2p1n2/np2p3/3NP3/1BN1BP2/PPP3PP/R2Q1RK1 w - - 0 12",
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut rand = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let history = HistoryTable::new();
        let killers = [None; KILLERS_PER_PLY];
        let (mut orderers, mut not_losing, mut losing, mut unknown) = (0, 0, 0, 0);

        for fen in FENS {
            for _ in 0..6 {
                let mut board = Board::from_fen(fen).unwrap();
                for _ply in 0..40 {
                    let moves = board.generate_legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    let hash_moves = [None, Some(moves[rand() as usize % moves.len()])];
                    for hash_move in hash_moves {
                        let mut new =
                            MoveOrderer::new(&board, &moves, hash_move, killers, &history, &[]);
                        let mut old =
                            MoveOrderer::new(&board, &moves, hash_move, killers, &history, &[]);
                        orderers += 1;
                        loop {
                            let got = new.next_classified(&board);
                            let want = next_with_rescan(&mut old, &board);
                            assert_eq!(got.map(|(mv, _)| mv), want, "{fen}");
                            let Some((mv, class)) = got else { break };
                            match class {
                                SeeClass::Unknown => unknown += 1,
                                SeeClass::NotLosing => not_losing += 1,
                                SeeClass::Losing(_) => losing += 1,
                            }
                            // The known class answers every pruning question as SEE does.
                            for threshold in [-900, -300, -100, -1, 0, 1, 50, 200] {
                                assert_eq!(
                                    class.see_below(&board, &mv, threshold),
                                    see(&board, &mv) < threshold,
                                    "{fen} {mv:?} {class:?} {threshold}"
                                );
                            }
                        }
                    }
                    let mv = moves[rand() as usize % moves.len()];
                    assert!(board.make_move(mv));
                }
            }
        }
        // The positions exercise every class, so the comparison is not vacuous.
        assert!(orderers > 500, "{orderers}");
        assert!(
            not_losing > 100 && losing > 50 && unknown > 1000,
            "{not_losing} {losing} {unknown}"
        );
    }

    #[test]
    fn test_order_captures_mvv_lva() {
        let captures = vec![
            make_capture("e4", "d5", PieceType::Pawn, PieceType::Pawn, Color::White),
            make_capture("d1", "d5", PieceType::Queen, PieceType::Pawn, Color::White),
            make_capture("e4", "d5", PieceType::Pawn, PieceType::Queen, Color::White),
        ];

        let mut buf = [ScoredMove::new(Move::NONE, 0); MAX_MOVES];
        let n = order_captures_into(&captures, &mut buf);
        assert_eq!(n, 3);
        // Selection-sort into a Vec to check the resulting order.
        let mut ordered = Vec::new();
        let mut done = 0;
        while done < n {
            let mut best = done;
            for i in done + 1..n {
                if buf[i].score > buf[best].score {
                    best = i;
                }
            }
            buf.swap(done, best);
            ordered.push(buf[done].mv);
            done += 1;
        }

        // PxQ should be first (score 505).
        assert_eq!(ordered[0].piece.piece_type, PieceType::Pawn);
        assert_eq!(ordered[0].captured.unwrap().piece_type, PieceType::Queen);

        // PxP should be before QxP (cheaper attacker).
        let pxp_idx = ordered
            .iter()
            .position(|m| {
                m.piece.piece_type == PieceType::Pawn
                    && m.captured.unwrap().piece_type == PieceType::Pawn
            })
            .unwrap();
        let qxp_idx = ordered
            .iter()
            .position(|m| {
                m.piece.piece_type == PieceType::Queen
                    && m.captured.unwrap().piece_type == PieceType::Pawn
            })
            .unwrap();
        assert!(pxp_idx < qxp_idx);
    }

    // ==================== SEE Tests ====================

    #[test]
    fn test_see_simple_winning() {
        // Pawn takes undefended knight - should be positive.
        let board = Board::from_fen("4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1").unwrap();
        let mv = make_capture("e4", "d5", PieceType::Pawn, PieceType::Knight, Color::White);

        let see_score = see(&board, &mv);
        assert!(see_score > 0, "SEE should be positive: {}", see_score);
    }

    #[test]
    fn test_see_equal_exchange() {
        // Knight takes knight, defended by another knight.
        // Position: White knight e3, Black knight d5 defended by knight on b4.
        let board = Board::from_fen("4k3/8/8/3n4/1n6/4N3/8/4K3 w - - 0 1").unwrap();
        let mv = make_capture(
            "e3",
            "d5",
            PieceType::Knight,
            PieceType::Knight,
            Color::White,
        );

        // White Nxd5 (+320), Black Nxd5 (-320) = 0
        let see_score = see(&board, &mv);
        assert_eq!(see_score, 0, "Equal exchange should be 0: {}", see_score);
    }

    #[test]
    fn test_see_losing_capture() {
        // Queen takes pawn defended by knight - losing.
        // Position: White queen d1, Black pawn e4 defended by knight on f6.
        let board = Board::from_fen("4k3/8/5n2/8/4p3/8/8/3QK3 w - - 0 1").unwrap();
        let mv = make_capture("d1", "e4", PieceType::Queen, PieceType::Pawn, Color::White);

        // White Qxe4 (+100), Black Nxe4 (-900) = -800
        let see_score = see(&board, &mv);
        assert!(see_score < 0, "SEE should be negative: {}", see_score);
    }

    #[test]
    fn test_is_good_capture() {
        // Pawn takes undefended rook.
        let board = Board::from_fen("4k3/8/8/3r4/4P3/8/8/4K3 w - - 0 1").unwrap();
        let mv = make_capture("e4", "d5", PieceType::Pawn, PieceType::Rook, Color::White);

        assert!(is_good_capture(&board, &mv));
    }

    #[test]
    fn test_non_capture_see_zero() {
        let board = Board::default();
        let mv = make_move("e2", "e4", PieceType::Pawn, Color::White);

        assert_eq!(see(&board, &mv), 0);
    }

    // ==================== History Integration Test ====================

    #[test]
    fn test_history_affects_ordering() {
        let board = Board::default();
        let killers = KillerMoveTable::new();
        let mut history = HistoryTable::new();

        let mv1 = make_move("e2", "e4", PieceType::Pawn, Color::White);
        let mv2 = make_move("d2", "d4", PieceType::Pawn, Color::White);
        let mv3 = make_move("g1", "f3", PieceType::Knight, Color::White);

        // Give mv3 a high history score.
        for _ in 0..10 {
            history.update_cutoff(Color::White, &mv3, 5);
        }

        let moves = vec![mv1, mv2, mv3];
        let mut orderer =
            MoveOrderer::new(&board, &moves, None, killers.get_killers(0), &history, &[]);

        // mv3 should be first due to high history score.
        assert_eq!(orderer.next(&board), Some(mv3));
    }

    // ==================== Mixed Priority Tests ====================

    #[test]
    fn test_capture_beats_killer() {
        // Good captures should be ordered before killers.
        let board = Board::from_fen("4k3/8/8/3r4/4P3/8/8/4K3 w - - 0 1").unwrap();
        let mut killers = KillerMoveTable::new();
        let history = HistoryTable::new();

        let quiet = make_move("e1", "e2", PieceType::King, Color::White);
        let capture = make_capture("e4", "d5", PieceType::Pawn, PieceType::Rook, Color::White);

        killers.store(0, quiet);

        let moves = vec![quiet, capture];
        let mut orderer =
            MoveOrderer::new(&board, &moves, None, killers.get_killers(0), &history, &[]);

        // Capture should be first.
        assert_eq!(orderer.next(&board), Some(capture));
    }

    #[test]
    fn test_hash_move_beats_capture() {
        // Hash move should beat even good captures.
        let board = Board::from_fen("4k3/8/8/3r4/4P3/8/8/4K3 w - - 0 1").unwrap();
        let killers = KillerMoveTable::new();
        let history = HistoryTable::new();

        let quiet = make_move("e1", "e2", PieceType::King, Color::White);
        let capture = make_capture("e4", "d5", PieceType::Pawn, PieceType::Rook, Color::White);

        let moves = vec![capture, quiet];
        let mut orderer = MoveOrderer::new(
            &board,
            &moves,
            Some(quiet),
            killers.get_killers(0),
            &history,
            &[],
        );

        // Hash move should be first.
        assert_eq!(orderer.next(&board), Some(quiet));
    }
}
