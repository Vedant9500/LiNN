//! Scaling study: time-to-depth 1..=8 for P2-full from STARTPOS and KIWIPETE.
//!
//! Per depth: fresh TT, `search_p2` (uncapped), wall ms, nodes, NPS.
//! Stops a position's ladder at the first depth exceeding 60s (prints
//! `>60s` marker and no further depths for that position).

use std::time::Instant;

use ab_proto::search::{SearchFlags, node_count, search_p2};
use ab_proto::tt::TranspositionTable;
use cozy_chess::Board;

const TIMEOUT_S: f64 = 60.0;
const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

fn ladder(name: &str, board: &Board) {
    println!("pos {name}");
    for depth in 1..=8u32 {
        let mut tt = TranspositionTable::with_default_size();
        tt.clear();
        let t = Instant::now();
        let mv = search_p2(board, depth, SearchFlags::p2_full(), Some(&mut tt));
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let nodes = node_count();
        let nps = nodes as f64 / (ms / 1000.0).max(1e-9);
        if t.elapsed().as_secs_f64() > TIMEOUT_S {
            println!("depth {depth}: TIMEOUT>60s nodes {nodes} bestmove {mv:?} -- ladder stopped");
            break;
        }
        println!("depth {depth}: bestmove {mv:?} nodes {nodes} ms {ms:.1} nps {nps:.0}");
    }
}

fn main() {
    let startpos = Board::default();
    ladder("startpos", &startpos);
    let kiwi: Board = KIWIPETE.parse().expect("kiwipete parses");
    ladder("kiwipete", &kiwi);
}
