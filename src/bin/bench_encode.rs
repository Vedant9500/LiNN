//! Encode-cost bench: threat planes on vs off.
//!
//! Usage: `cargo run --release --bin bench_encode -- [epd] [reps]`
//! Reports mean µs/position for `encode_planes_threat(board, true|false)` on
//! the first positional field of each EPD line (default WAC). This is the
//! ship gate for threat-trained S1: budget is <10ms total per move, of which
//! Nano forward is ~0.83ms, so encode must stay well under ~1ms.

use cozy_chess::Board;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let epd = args.get(1).cloned().unwrap_or_else(|| {
        "/mnt/data/lily/tactics/wac.epd".to_string()
    });
    let reps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);

    let mut fens = Vec::new();
    for line in std::fs::read_to_string(&epd).expect("read epd").lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fen = line.split(" bm ").next().unwrap().trim();
        if fen.split_whitespace().count() >= 4 {
            fens.push(fen.to_string());
        }
    }
    let boards: Vec<Board> = fens.iter().filter_map(|f| f.parse().ok()).collect();
    println!("{} positions from {}", boards.len(), epd);

    // Warmup (also verifies the two paths actually differ).
    let mut nonzero_p17 = 0usize;
    let mut differ = 0usize;
    for b in &boards {
        let on = linn::net::encode_planes_threat(b, true);
        let off = linn::net::encode_planes_threat(b, false);
        if on != off {
            differ += 1;
        }
        if on[17 * 64..18 * 64].iter().any(|&x| x > 0.0) {
            nonzero_p17 += 1;
        }
    }
    println!(
        "threat planes differ from zeros on {differ}/{} positions, plane17 nonzero on {nonzero_p17}",
        boards.len()
    );

    let time = |threats: bool| -> f64 {
        let t0 = Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..reps {
            for b in &boards {
                let p = linn::net::encode_planes_threat(b, threats);
                sink += p[0];
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(sink);
        dt / (reps * boards.len()) as f64 * 1e6
    };

    let off = time(false);
    let on = time(true);
    println!("encode threats=off: {off:8.1} us/pos");
    println!("encode threats=on : {on:8.1} us/pos");
    println!("threat cost       : {:8.1} us/pos  (+{:.0}%)", on - off, (on / off - 1.0) * 100.0);
}
