//! Demo: Nano forward + guarded legal-list pick.
//!
//! Usage: `cargo run --release --bin infer -- <net.bin> [fen]`
//! Loads the net, encodes the position, runs forward, gathers over the legal
//! list (guarded) and prints the top-5 moves + value. The net proposes, the
//! guard disposes: the printed move always comes from `generate_moves`.

use cozy_chess::Board;
use linn::{net, policy};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: infer <net.bin> [fen] [--dump]");
        std::process::exit(2);
    }
    let dump = args.iter().any(|a| a == "--dump");
    let fen = args.iter().skip(2).find(|a| *a != "--dump");
    let nn = net::Nano::load(&args[1]).expect("load net");
    let board: Board = match fen {
        Some(f) => f.parse().expect("bad FEN"),
        None => Board::default(),
    };
    let black_stm = board.side_to_move() == cozy_chess::Color::Black;
    let planes = net::encode_planes(&board);
    let t0 = std::time::Instant::now();
    let depth = if nn.n_depths > 0 { Some(nn.deepest_head()) } else { None };
    let full = nn.forward_full(&planes, depth);
    let out = &full.out;
    if dump {
        // Machine-readable parity dump: from(64) to(64) promo(5) wdl(3) cp(1).
        let mut v = Vec::with_capacity(137);
        v.extend_from_slice(&out.from);
        v.extend_from_slice(&out.to);
        v.extend_from_slice(&out.promo);
        v.extend_from_slice(&out.wdl);
        v.push(out.cp);
        println!("{}", v.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join(" "));
        return;
    }
    let dt = t0.elapsed();

    let mut legal = Vec::with_capacity(32);
    board.generate_moves(|pm| {
        legal.extend(pm);
        false
    });
    let logits = nn.legal_logits_full(&full, black_stm, &board, &legal);
    let probs = policy::softmax_over_legal(&logits);
    let mut order: Vec<usize> = (0..legal.len()).collect();
    order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
    println!("infer: {} legal, forward={dt:?}", legal.len());
    for &i in order.iter().take(5) {
        println!("  {} p={:.3}", cozy_chess::util::display_uci_move(&board, legal[i]), probs[i]);
    }
    let w: f32 = probs.iter().sum();
    debug_assert!((w - 1.0).abs() < 1e-4);
    println!("value: wdl=[{:.2} {:.2} {:.2}] cp_tanh={:.3}", out.wdl[0], out.wdl[1], out.wdl[2], out.cp);
    let best = legal[order[0]];
    println!("best: {}", cozy_chess::util::display_uci_move(&board, best));
}
