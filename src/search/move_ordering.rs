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

use crate::Board;
use crate::bitboard::Bitboard;
use crate::board::{Move, MoveType};
use crate::magic::ATTACK_TABLE;
use crate::types::{Color, Piece, PieceType, Square};

use super::fixed_list::FixedList;
use super::history::{HistoryTable, PieceTo, PieceToScores};
use super::killer_moves::KILLERS_PER_PLY;

/// Maximum moves in any legal position (fixed buffer size).
pub const MAX_MOVES: usize = 256;

/// Score constants for move ordering. They fit [`Key`]'s 23 bits with everything added to them.
pub mod scores {
    /// Hash move from transposition table.
    pub const HASH_MOVE: i32 = 1_000_000;
    /// Good capture base score.
    pub const GOOD_CAPTURE: i32 = 500_000;
    /// Killer move bonus: above every quiet score.
    pub const KILLER_PRIMARY: i32 = 400_000;
    pub const KILLER_SECONDARY: i32 = 390_000;
    /// Base score for quiet moves (history added to this).
    pub const QUIET_BASE: i32 = 0;
    /// Bad capture penalty: below every quiet score.
    pub const BAD_CAPTURE: i32 = -500_000;
}

/// What the orderer sorts by, one `i32` per move: the score in the top 23 bits, then a bit that is
/// set while a capture's score is provisional (its SEE has not been computed), then 255 less the
/// move's index. The largest key is the move to try next: the highest score, the earliest of
/// equal ones. One integer holds all of it so that finding it is a plain maximum, which the
/// compiler vectorises.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key(i32);

impl Key {
    const PROVISIONAL: i32 = 1 << 8;

    #[inline(always)]
    fn new(score: i32, provisional: bool, index: usize) -> Self {
        debug_assert!(score.abs() < 1 << 22 && index < MAX_MOVES);
        Key(score << 9 | i32::from(provisional) << 8 | (255 - index as i32))
    }

    #[inline(always)]
    fn index(self) -> usize {
        (255 - (self.0 & 255)) as usize
    }

    #[inline(always)]
    fn score(self) -> i32 {
        self.0 >> 9
    }

    #[inline(always)]
    fn is_provisional(self) -> bool {
        self.0 & Self::PROVISIONAL != 0
    }

    /// The same score for the move now at `index`.
    #[inline(always)]
    fn at(self, index: usize) -> Self {
        Key(self.0 & !255 | (255 - index as i32))
    }
}
const _: () = assert!(MAX_MOVES == 256);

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

/// Scored moves of one node; the list writes only the slots it holds.
pub type ScoredMoves = FixedList<ScoredMove, MAX_MOVES>;

/// A move with an associated score for sorting.
#[derive(Clone, Copy, Debug)]
pub struct ScoredMove {
    pub mv: Move,
    pub score: i32,
}

impl ScoredMove {
    pub fn new(mv: Move, score: i32) -> Self {
        Self { mv, score }
    }
}

/// Move ordering context for a single node.
///
/// Owns a fixed-size stack buffer — no heap allocation, and no borrow of
/// the killer/history tables (killer moves are copied out at construction,
/// history scores are folded into `score` eagerly), so the search loop can
/// freely use `&mut` board and tables while iterating.
///
/// It is 3 KB, so the search makes an [`empty`](Self::empty) one in place and
/// [`fill`](Self::fill)s it there: returning a filled one copied all of it at every node.
pub struct MoveOrderer {
    /// The moves: only as many slots as there are moves are ever written, here and in `keys`.
    moves: FixedList<Move, MAX_MOVES>,
    /// `keys[i]` ranks `moves[i]`.
    keys: FixedList<Key, MAX_MOVES>,
    /// Current index in the move list.
    current: usize,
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
        let mut orderer = Self::empty();
        orderer.fill(board, moves, hash_move, killers, history, continuations);
        orderer
    }

    /// An orderer without moves. Writes nothing to the buffer.
    #[inline(always)]
    pub fn empty() -> Self {
        Self {
            moves: FixedList::new(),
            keys: FixedList::new(),
            current: 0,
        }
    }

    /// Take over `moves` and score them (arguments as for [`new`](Self::new)).
    pub fn fill(
        &mut self,
        board: &Board,
        moves: &[Move],
        hash_move: Option<Move>,
        killers: [Option<Move>; KILLERS_PER_PLY],
        history: &HistoryTable,
        continuations: &[&PieceToScores],
    ) {
        debug_assert!(moves.len() <= MAX_MOVES);
        self.moves.clear();
        self.keys.clear();
        self.current = 0;
        let color = board.side_to_move();
        for (i, mv) in moves.iter().take(MAX_MOVES).enumerate() {
            let mut provisional = false;
            let score = if hash_move.as_ref() == Some(mv) {
                // Hash move gets highest priority.
                scores::HASH_MOVE
            } else if let Some(captured) = mv.captured {
                // Captures are scored by SEE or MVV-LVA.
                // SEE is computed lazily in next(): the provisional score is an
                // upper bound (all good captures keep it), so selection order is
                // identical to eager scoring while most SEEs are never run.
                provisional = true;
                scores::GOOD_CAPTURE + mvv_lva_score(mv.piece.piece_type, captured.piece_type)
            } else if let MoveType::Promotion(promo_type) = mv.move_type {
                // Promotions are valuable.
                scores::GOOD_CAPTURE + SEE_PIECE_VALUES[promo_type as usize]
            } else if let Some(slot) = killer_slot(&killers, mv) {
                // Killer moves get priority for quiet moves.
                if slot == 0 {
                    scores::KILLER_PRIMARY
                } else {
                    scores::KILLER_SECONDARY
                }
            } else {
                // Quiet moves use history heuristic.
                let key = PieceTo::of(mv);
                let cont: i32 = continuations
                    .iter()
                    .map(|row| row[key.index()] as i32)
                    .sum();
                scores::QUIET_BASE + history.get(color, mv) + cont
            };
            let pushed = self.moves.push(*mv) && self.keys.push(Key::new(score, provisional, i));
            debug_assert!(pushed);
        }
    }

    /// Get the next best move using partial sorting.
    ///
    /// Uses selection sort to find the best remaining move,
    /// which is more efficient than full sorting when we expect
    /// early cutoffs. Captures carry a provisional upper-bound score
    /// until selected; their SEE is computed on first selection and the
    /// scan repeats, yielding exactly the eager-scoring order.
    pub fn next(&mut self, board: &Board) -> Option<Move> {
        let current = self.current;
        let moves = self.moves.as_mut_slice();
        let keys = self.keys.as_mut_slice();
        loop {
            let best = keys.get(current..)?.iter().copied().max()?;
            let index = best.index();
            let mv = moves[index];

            // Resolve a provisional capture score via SEE, then rescan.
            if best.is_provisional() {
                let see_score = if cannot_lose(&mv) { 0 } else { see(board, &mv) };
                let score = if see_score >= 0 {
                    // Good capture: base score + MVV-LVA for ordering among good captures.
                    scores::GOOD_CAPTURE
                        + mvv_lva_score(mv.piece.piece_type, mv.captured.unwrap().piece_type)
                } else {
                    // Bad capture: negative score.
                    scores::BAD_CAPTURE + see_score
                };
                keys[index] = Key::new(score, false, index);
                continue;
            }

            // Swap best move to current position.
            moves[index] = moves[current];
            keys[index] = keys[current].at(index);
            moves[current] = mv;
            keys[current] = best.at(current);
            self.current += 1;

            return Some(mv);
        }
    }

    /// The SEE of the move [`next`](Self::next) just returned if that is a losing capture (it
    /// was ranked by it), `None` for every other move.
    #[inline]
    pub fn losing_see(&self) -> Option<i32> {
        // Half way between the quiet moves and the losing captures: neither comes near it.
        let score = self.keys.as_slice()[self.current - 1].score();
        (score < scores::BAD_CAPTURE / 2).then(|| score - scores::BAD_CAPTURE)
    }

    /// Check if there are more moves to try.
    pub fn has_moves(&self) -> bool {
        self.current < self.moves.len()
    }

    /// Get the number of remaining moves.
    pub fn remaining(&self) -> usize {
        self.moves.len() - self.current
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

    // An en passant victim is not on the target square: it stands beside the capturing pawn
    // (the target's file, the origin's rank). Lift it too, so sliders it was blocking see
    // through, and the target square is not counted as holding it.
    if mv.move_type == MoveType::EnPassant {
        let victim_square = Square::from_coords(mv.to.file(), mv.from.rank());
        occupied &= !(1u64 << victim_square.index());
    }

    // Get the value of the initial capture.
    let mut gain = [0i32; 32];
    let mut depth = 0;
    gain[depth] = SEE_PIECE_VALUES[captured.piece_type as usize];
    // A promotion also turns the pawn into the promoted piece. Count that gain, because the
    // recapture below takes the promoted piece, not a pawn; leaving it out would charge the
    // capturing side a queen for a pawn's worth of trade.
    if let MoveType::Promotion(promoted) = mv.move_type {
        gain[depth] +=
            SEE_PIECE_VALUES[promoted as usize] - SEE_PIECE_VALUES[PieceType::Pawn as usize];
    }

    // The piece on the target square after the initial capture: the promoted piece for a
    // promotion capture, which is what the recapture wins.
    let mut attacker_piece = match mv.move_type {
        MoveType::Promotion(promoted) => promoted,
        _ => mv.piece.piece_type,
    };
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
    cannot_lose(mv) || see(board, mv) >= 0
}

/// True if capture `mv` takes a piece worth at least the capturing one: whatever recaptures, the
/// exchange cannot come out behind, so its SEE is known to be 0 or more. Not for promotions,
/// which put a different piece at risk.
#[inline]
fn cannot_lose(mv: &Move) -> bool {
    let value = |piece: Piece| SEE_PIECE_VALUES[piece.piece_type as usize];
    !matches!(mv.move_type, MoveType::Promotion(_))
        && mv.captured.is_some_and(|c| value(c) >= value(mv.piece))
}

/// Score captures for quiescence search into `list` (cleared first).
///
/// Uses MVV-LVA ordering without killer/history heuristics. Returns the scored moves, and only
/// those: a node with three captures writes three slots, not the whole buffer. Same score
/// formula as before; selection order is the caller's job (see [`take_best`]).
pub fn order_captures_into<'a>(
    captures: &[Move],
    list: &'a mut ScoredMoves,
) -> &'a mut [ScoredMove] {
    list.clear();
    for mv in captures {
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
        // The list holds MAX_MOVES, more than any position has legal moves.
        if !list.push(ScoredMove::new(*mv, score)) {
            break;
        }
    }
    list.as_mut_slice()
}

/// Move the best-scored entry of `moves[done..]` to `moves[done]` and return it.
///
/// A rotation, not a swap: tied scores keep their relative order, exactly as a stable full
/// sort would leave them. The earliest of equal scores wins.
#[inline]
pub fn take_best(moves: &mut [ScoredMove], done: usize) -> ScoredMove {
    let mut best = done;
    for i in done + 1..moves.len() {
        if moves[i].score > moves[best].score {
            best = i;
        }
    }
    let sm = moves[best];
    for i in (done..best).rev() {
        moves[i + 1] = moves[i];
    }
    moves[done] = sm;
    sm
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

    /// `n` distinct moves with the given scores (the move is only a label).
    fn scored(scores: &[i32]) -> Vec<ScoredMove> {
        scores
            .iter()
            .enumerate()
            .map(|(i, &score)| {
                let mut mv = Move::NONE;
                mv.from = Square::from_index(i % 64);
                ScoredMove::new(mv, score)
            })
            .collect()
    }

    #[test]
    fn capture_scorer_returns_only_the_moves_it_scored() {
        let mut list = ScoredMoves::new();
        assert!(order_captures_into(&[], &mut list).is_empty());

        let one = [make_capture(
            "e4",
            "d5",
            PieceType::Pawn,
            PieceType::Knight,
            Color::White,
        )];
        let scored = order_captures_into(&one, &mut list);
        assert_eq!(scored.len(), 1);
        assert_eq!(scored[0].mv, one[0]);
        assert_eq!(
            scored[0].score,
            mvv_lva_score(PieceType::Pawn, PieceType::Knight)
        );

        // The list is reused: the next call starts from empty.
        assert!(order_captures_into(&[], &mut list).is_empty());
    }

    #[test]
    fn capture_scorer_fills_a_capacity_sized_list_and_stops_there() {
        let mv = make_capture("e4", "d5", PieceType::Pawn, PieceType::Pawn, Color::White);
        let mut list = ScoredMoves::new();
        let full = vec![mv; MAX_MOVES];
        assert_eq!(order_captures_into(&full, &mut list).len(), MAX_MOVES);
        let over = vec![mv; MAX_MOVES + 5];
        assert_eq!(order_captures_into(&over, &mut list).len(), MAX_MOVES);
    }

    #[test]
    fn capture_scorer_keeps_every_check_evasion() {
        // White is in check from the queen; quiescence searches every legal reply, not only captures.
        let board = Board::from_fen("4k3/8/8/8/8/8/4q3/R3K3 w - - 0 1").unwrap();
        let evasions = board.generate_legal_moves();
        assert!(!evasions.is_empty());
        let mut list = ScoredMoves::new();
        let scored = order_captures_into(&evasions, &mut list);
        let kept: Vec<Move> = scored.iter().map(|sm| sm.mv).collect();
        assert_eq!(kept, evasions);
    }

    #[test]
    fn take_best_on_a_single_move() {
        let mut one = scored(&[5]);
        assert_eq!(take_best(&mut one, 0).score, 5);
        assert_eq!(one.len(), 1);
    }

    #[test]
    fn take_best_keeps_equal_scores_in_their_original_order() {
        let mut moves = scored(&[10, 30, 10, 30, 20, 10]);
        let labels: Vec<u8> = moves.iter().map(|m| m.mv.from.index() as u8).collect();
        let mut order = Vec::new();
        for done in 0..moves.len() {
            let best = take_best(&mut moves, done);
            order.push((best.score, best.mv.from.index() as u8));
        }
        // A stable descending sort of the same list.
        let mut expected: Vec<(i32, u8)> =
            [10, 30, 10, 30, 20, 10].into_iter().zip(labels).collect();
        expected.sort_by_key(|e| std::cmp::Reverse(e.0));
        assert_eq!(order, expected);
        assert_eq!(order[0], (30, 1));
        assert_eq!(order[1], (30, 3));
    }

    #[test]
    fn take_best_matches_a_stable_sort_on_many_lists_up_to_capacity() {
        // A small deterministic generator; few distinct scores force many ties.
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in [2usize, 3, 7, 40, 218, MAX_MOVES] {
            for _ in 0..20 {
                let raw: Vec<i32> = (0..len).map(|_| (next() % 6) as i32 * 100).collect();
                let mut list = scored(&raw);
                let labels: Vec<usize> = (0..len).collect();
                let mut got = Vec::new();
                for done in 0..len {
                    let sm = take_best(&mut list, done);
                    got.push(sm.score);
                    // The remaining entries are never lost or duplicated.
                    assert_eq!(list.len(), len);
                }
                let mut expected: Vec<(i32, usize)> = raw.iter().copied().zip(labels).collect();
                expected.sort_by_key(|e| std::cmp::Reverse(e.0));
                let want: Vec<i32> = expected.iter().map(|e| e.0).collect();
                assert_eq!(got, want);
                // And the whole list ends up in the stable order (ties by original index).
                let seq: Vec<i32> = list.iter().map(|m| m.score).collect();
                assert_eq!(seq, want);
            }
        }
    }

    #[test]
    fn test_order_captures_mvv_lva() {
        let captures = vec![
            make_capture("e4", "d5", PieceType::Pawn, PieceType::Pawn, Color::White),
            make_capture("d1", "d5", PieceType::Queen, PieceType::Pawn, Color::White),
            make_capture("e4", "d5", PieceType::Pawn, PieceType::Queen, Color::White),
        ];

        let mut list = ScoredMoves::new();
        let buf = order_captures_into(&captures, &mut list);
        let n = buf.len();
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

    /// The legal move `from`->`to` (and promotion piece, if given) in `board`.
    fn legal_move(board: &Board, from: &str, to: &str, promo: Option<PieceType>) -> Move {
        let from = Square::from_algebraic(from).unwrap();
        let to = Square::from_algebraic(to).unwrap();
        board
            .generate_legal_moves()
            .into_iter()
            .find(|m| {
                m.from == from
                    && m.to == to
                    && match (m.move_type, promo) {
                        (MoveType::Promotion(p), Some(q)) => p == q,
                        (MoveType::Promotion(_), None) => false,
                        (_, Some(_)) => false,
                        (_, None) => true,
                    }
            })
            .expect("move is legal")
    }

    #[test]
    fn test_see_en_passant_victim_does_not_block_slider() {
        // White pawn e5 takes d5 en passant (lands on d6); Black rook d8 guards d6. White's rook
        // d1 reaches d6 only once the captured pawn leaves d5.
        //   exd6 +100, Rxd6 -100, Rxd6 +500 (the black rook is gone): Black will not start it,
        //   so White keeps the pawn: +100. With the victim left on d5 the rook is blocked and
        //   the exchange read 0.
        let board = Board::from_fen("3r3k/8/8/3pP3/8/8/8/3RK3 w - d6 0 1").unwrap();
        let mv = legal_move(&board, "e5", "d6", None);
        assert_eq!(mv.move_type, MoveType::EnPassant);
        assert_eq!(see(&board, &mv), 100);
    }

    #[test]
    fn test_see_en_passant_defended_by_pawn() {
        // exd6 +100, cxd6 -100: even.
        let board = Board::from_fen("3k4/2p5/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        let mv = legal_move(&board, "e5", "d6", None);
        assert_eq!(mv.move_type, MoveType::EnPassant);
        assert_eq!(see(&board, &mv), 0);
    }

    #[test]
    fn test_see_en_passant_undefended_wins_pawn() {
        let board = Board::from_fen("7k/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        let mv = legal_move(&board, "e5", "d6", None);
        assert_eq!(see(&board, &mv), 100);
    }

    #[test]
    fn test_see_promotion_capture_counts_promotion_gain() {
        // bxa8=Q takes an undefended rook (+500) and turns a pawn into a queen (+800).
        let board = Board::from_fen("r6k/1P6/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let queen = legal_move(&board, "b7", "a8", Some(PieceType::Queen));
        assert_eq!(see(&board, &queen), 500 + 900 - 100);
        // Under-promotion to a knight: +500 and a knight for a pawn (+220).
        let knight = legal_move(&board, "b7", "a8", Some(PieceType::Knight));
        assert_eq!(see(&board, &knight), 500 + 320 - 100);
    }

    #[test]
    fn test_see_promotion_capture_recaptured_is_still_winning() {
        // bxa8=Q takes a rook, Nxa8 takes the new queen: White is up a rook for a pawn, +400
        // net. The queen is lost for the 800 it was credited, not for a pawn's worth.
        let board = Board::from_fen("r6k/1Pn5/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mv = legal_move(&board, "b7", "a8", Some(PieceType::Queen));
        assert!(see(&board, &mv) >= 400, "got {}", see(&board, &mv));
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

    #[test]
    fn a_capture_of_an_equal_or_bigger_piece_never_has_a_negative_see() {
        // `cannot_lose` stands in for the SEE in the ordering, so the two must agree.
        let mut skipped = 0;
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r1b1k2r/ppppnppp/2n2q2/2b5/3NP3/2P1B3/PP3PPP/RN1QKB1R w KQkq - 0 1",
            "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/8/3p4/r3N3/8/8/8/4K3 b - - 0 1",
            "8/8/8/K1pP3r/8/8/8/4k3 w - c6 0 1",
        ] {
            let mut board = Board::from_fen(fen).unwrap();
            for first in board.generate_legal_moves() {
                let undo = board.do_move(first);
                for mv in board.generate_legal_moves() {
                    if cannot_lose(&mv) {
                        skipped += 1;
                        assert!(see(&board, &mv) >= 0, "{fen}: {first:?}, {mv:?}");
                    }
                }
                board.undo_move(first, undo);
            }
        }
        assert!(skipped > 100, "only {skipped} captures tried");
    }
}
