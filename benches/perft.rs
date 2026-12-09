use criterion::{black_box, criterion_group, criterion_main, Criterion};
use lemonate::board::Move;
use lemonate::Board;

/// `buffers[depth]` is the scratch move list for nodes at that remaining
/// depth, reused across the whole run: no allocation per node.
fn perft(board: &mut Board, depth: u8, buffers: &mut [Vec<Move>]) -> u64 {
    if depth == 0 {
        return 1;
    }
    let buf = &mut buffers[depth as usize];
    board.generate_legal_moves_into(buf);
    if depth == 1 {
        return buf.len() as u64;
    }

    let d = depth as usize;
    let mut nodes = 0;
    for i in 0..buffers[d].len() {
        let mv = buffers[d][i];
        let undo = board.do_move(mv);
        nodes += perft(board, depth - 1, buffers);
        board.undo_move(mv, undo);
    }
    nodes
}

fn bench_perft(c: &mut Criterion) {
    let mut board =
        Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();

    c.bench_function("perft depth 4", |b| {
        b.iter(|| {
            let mut buffers: Vec<Vec<Move>> =
                (0..=4).map(|_| Vec::with_capacity(256)).collect();
            perft(black_box(&mut board), black_box(4), &mut buffers)
        })
    });
}

criterion_group!(benches, bench_perft);
criterion_main!(benches);
