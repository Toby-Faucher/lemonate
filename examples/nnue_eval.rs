//! Print the NNUE evaluation (side to move, centipawns) of each FEN given on the command line.
fn main() {
    let net = lemonate::nnue::Network::embedded();
    for fen in std::env::args().skip(1) {
        let board = lemonate::Board::from_fen(&fen).expect("bad FEN");
        println!("{:>6}  {fen}", net.evaluate(&board));
    }
}
