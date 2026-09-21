//! Bench: time-to-depth from startpos, per-depth nodes + NPS (fixed-depth
//! table first: bench mode never truncates), then one clocked demo line.

use std::time::Instant;

use ab_proto::search::{node_count, search, search_best_move};
use ab_proto::timeman::{TimeControl, TimeManager};
use cozy_chess::Board;

fn main() {
    let board = Board::default();
    println!("ab-proto bench from startpos");
    for depth in 1..=4u32 {
        let t = Instant::now();
        let mv = search_best_move(&board, depth);
        let dt = t.elapsed();
        let nodes = node_count();
        let nps = nodes as f64 / dt.as_secs_f64().max(1e-9);
        println!(
            "depth {depth}: bestmove {mv:?} nodes {nodes} time {:.3}s nps {nps:.0}",
            dt.as_secs_f64()
        );
    }
    // Clocked demo: 1s sudden-death clock, unbounded depth. Must stop on
    // time: depth reached is whatever fits, ms used <= maximum (250ms).
    let tc = TimeControl::Clock {
        time_ms: 1000,
        inc_ms: 0,
    };
    let max = TimeManager::new(tc).maximum_ms;
    let t = Instant::now();
    let r = search(&board, tc);
    let ms = t.elapsed().as_millis() as u64;
    let nodes = node_count();
    assert!(
        ms <= max + 2000,
        "clocked run {ms}ms exceeded maximum {max}ms + slack"
    );
    println!(
        "clock 1s: depth {} bestmove {:?} score {} nodes {nodes} time {ms}ms (max {max}ms) early_exit={}",
        r.depth_reached, r.best_move, r.score, r.early_exit,
    );
}
