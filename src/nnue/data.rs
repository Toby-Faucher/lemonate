//! Training positions in bulletformat's `ChessBoard` layout (32 bytes each), so files written
//! here can be shuffled, interleaved and converted with bullet-utils.
//!
//! The layout is side-to-move relative: for Black to move the board is mirrored vertically
//! (square ^ 56) and the colours swapped, and the score and result are from the side to move's
//! point of view. `occ` holds every occupied square; `pcs` holds a 4-bit piece code
//! (`colour << 3 | piece`, colour 0 = side to move, piece 0..6 = P N B R Q K) per occupied
//! square, in ascending square order, two per byte, low nibble first.

use crate::{Board, Color, PieceType};

/// Bytes per position on disk.
pub const RECORD_SIZE: usize = 32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChessBoard {
    pub occ: u64,
    pub pcs: [u8; 16],
    /// Search score in centipawns, side to move relative.
    pub score: i16,
    /// Game result, side to move relative: 0 loss, 1 draw, 2 win.
    pub result: u8,
    /// Side to move's king square (side-to-move relative).
    pub ksq: u8,
    /// Opponent's king square, mirrored to the opponent's point of view.
    pub opp_ksq: u8,
    pub extra: [u8; 3],
}

impl ChessBoard {
    /// Pack `board` with a side-to-move-relative `score` and `result` (0, 1 or 2).
    pub fn from_board(board: &Board, score: i16, result: u8) -> Self {
        let stm = board.side_to_move();
        let flip = |sq: u8| if stm == Color::Black { sq ^ 56 } else { sq };
        let mut by_square = [None::<u8>; 64];
        let mut ksq = 0;
        let mut opp_ksq = 0;
        for color in [Color::White, Color::Black] {
            let ours = color == stm;
            for (p, pt) in PIECE_TYPES.iter().enumerate() {
                for sq in board.piece_bitboard(color, *pt) {
                    let s = flip(sq.index() as u8);
                    by_square[s as usize] = Some(u8::from(!ours) << 3 | p as u8);
                    if *pt == PieceType::King {
                        if ours {
                            ksq = s;
                        } else {
                            opp_ksq = s ^ 56;
                        }
                    }
                }
            }
        }
        let mut out = ChessBoard {
            score,
            result,
            ksq,
            opp_ksq,
            ..Default::default()
        };
        let mut idx = 0;
        for (s, pc) in by_square.iter().enumerate() {
            if let Some(pc) = pc {
                out.occ |= 1 << s;
                out.pcs[idx / 2] |= pc << (4 * (idx & 1));
                idx += 1;
            }
        }
        out
    }

    /// (piece code, square) for every piece, side-to-move relative (see the module docs).
    pub fn pieces(&self) -> impl Iterator<Item = (u8, u8)> + '_ {
        let mut occ = self.occ;
        let mut idx = 0;
        std::iter::from_fn(move || {
            if occ == 0 {
                return None;
            }
            let sq = occ.trailing_zeros() as u8;
            let pc = (self.pcs[idx / 2] >> (4 * (idx & 1))) & 0xF;
            occ &= occ - 1;
            idx += 1;
            Some((pc, sq))
        })
    }

    pub fn to_bytes(&self) -> [u8; RECORD_SIZE] {
        let mut b = [0u8; RECORD_SIZE];
        b[0..8].copy_from_slice(&self.occ.to_le_bytes());
        b[8..24].copy_from_slice(&self.pcs);
        b[24..26].copy_from_slice(&self.score.to_le_bytes());
        b[26] = self.result;
        b[27] = self.ksq;
        b[28] = self.opp_ksq;
        b[29..32].copy_from_slice(&self.extra);
        b
    }

    pub fn from_bytes(b: &[u8; RECORD_SIZE]) -> Self {
        let mut pcs = [0u8; 16];
        pcs.copy_from_slice(&b[8..24]);
        ChessBoard {
            occ: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            pcs,
            score: i16::from_le_bytes([b[24], b[25]]),
            result: b[26],
            ksq: b[27],
            opp_ksq: b[28],
            extra: [b[29], b[30], b[31]],
        }
    }
}

const PIECE_TYPES: [PieceType; 6] = [
    PieceType::Pawn,
    PieceType::Knight,
    PieceType::Bishop,
    PieceType::Rook,
    PieceType::Queen,
    PieceType::King,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// bulletformat 1.8.0's text parser (`ChessBoard::from_str` on "fen | score | wdl"),
    /// transcribed as an independent reference for the packing.
    fn reference(fen: &str, score: i16, wdl: f32) -> ChessBoard {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        let stm = u8::from(parts[1] == "b");
        let mut board = ChessBoard::default();
        let mut idx = 0;
        let mut parse_row = |i: usize, row: &str| {
            let mut col = 0;
            for ch in row.chars() {
                if ('1'..='8').contains(&ch) {
                    col += ch.to_digit(10).unwrap() as usize;
                } else if let Some(mut piece) = "PNBRQKpnbrqk".chars().position(|el| el == ch) {
                    let mut square = 8 * i + col;
                    piece = (piece / 6) << 3 | (piece % 6);
                    if stm == 1 {
                        piece ^= 8;
                        square ^= 56;
                    }
                    if piece == 5 {
                        board.ksq = square as u8;
                    }
                    if piece == 13 {
                        board.opp_ksq = square as u8 ^ 56;
                    }
                    board.occ |= 1 << square;
                    board.pcs[idx / 2] |= (piece as u8) << (4 * (idx & 1));
                    idx += 1;
                    col += 1;
                }
            }
        };
        if stm == 1 {
            for (i, row) in parts[0].split('/').enumerate() {
                parse_row(7 - i, row);
            }
        } else {
            for (i, row) in parts[0].split('/').rev().enumerate() {
                parse_row(i, row);
            }
        }
        // The text score and result are White relative.
        board.score = if stm == 1 { -score } else { score };
        let wdl = if stm == 1 { 1.0 - wdl } else { wdl };
        board.result = (2.0 * wdl) as u8;
        board
    }

    const FENS: [&str; 4] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R b KQ - 0 1",
        "8/5k2/8/3Pp3/8/8/2K5/8 w - e6 0 1",
        "4r1k1/1q3ppp/8/8/8/8/5PPP/3Q2K1 b - - 3 30",
    ];

    #[test]
    fn packing_matches_bulletformat() {
        for fen in FENS {
            let board = Board::from_fen(fen).unwrap();
            let white_score = 37;
            let stm_score = if board.side_to_move() == Color::White {
                37
            } else {
                -37
            };
            let stm_result = if board.side_to_move() == Color::White {
                2
            } else {
                0
            };
            let ours = ChessBoard::from_board(&board, stm_score, stm_result);
            assert_eq!(ours, reference(fen, white_score, 1.0), "{fen}");
        }
    }

    #[test]
    fn bytes_round_trip() {
        let board = Board::from_fen(FENS[1]).unwrap();
        let cb = ChessBoard::from_board(&board, -123, 1);
        assert_eq!(ChessBoard::from_bytes(&cb.to_bytes()), cb);
        assert_eq!(
            cb.pieces().count() as u32,
            board.all_pieces().count_pieces()
        );
    }
}
