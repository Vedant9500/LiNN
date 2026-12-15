//! Demo: Nano forward + guarded legal-list pick.
//!
//! Usage: `cargo run --release --bin infer -- <net.bin> [fen]`
//! Loads the net, encodes the position, runs forward, gathers over the legal
//! list (guarded) and prints the top-5 moves + value. The net proposes, the
//! guard disposes: the printed move always comes from `generate_moves`.

use cozy_chess::Board;
use linn::{net, pawn_net, policy};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: infer <net.bin> [fen] [--dump]");
        std::process::exit(2);
    }
    let dump = args.iter().any(|a| a == "--dump");
    let dump_v3 = args.iter().any(|a| a == "--dump-v3");
    let bench = args.iter().any(|a| a == "--bench");
    let fen = args.iter().skip(2).find(|a| *a != "--dump" && *a != "--dump-v3" && *a != "--bench");
    let model = pawn_net::Model::load(&args[1]).expect("load net");
    let board: Board = match fen {
        Some(f) => f.parse().expect("bad FEN"),
        None => Board::default(),
    };
    let mut legal = Vec::with_capacity(32);
    board.generate_moves(|pm| {
        legal.extend(pm);
        false
    });
    match &model {
        pawn_net::Model::Nano(nn) => {
            let black_stm = board.side_to_move() == cozy_chess::Color::Black;
            let planes = net::encode_planes(&board);
            let t0 = std::time::Instant::now();
            let depth = if nn.n_depths > 0 { Some(nn.deepest_head()) } else { None };
            let full = nn.forward_full(&planes, depth);
            let out = &full.out;
            if dump {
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
            let logits = nn.legal_logits_full(&full, black_stm, &board, &legal);
            let probs = policy::softmax_over_legal(&logits);
            let mut order: Vec<usize> = (0..legal.len()).collect();
            order.sort_by(|&a, &b| policy::cmp_f32(probs[b], probs[a]));
            println!("infer: {} legal, forward={dt:?}", legal.len());
            for &i in order.iter().take(5) {
                println!("  {} p={:.3}", cozy_chess::util::display_uci_move(&board, legal[i]), probs[i]);
            }
            println!("value: wdl=[{:.2} {:.2} {:.2}] cp_tanh={:.3}", out.wdl[0], out.wdl[1], out.wdl[2], out.cp);
            println!("best: {}", cozy_chess::util::display_uci_move(&board, legal[order[0]]));
        }
        pawn_net::Model::Pawn(pn) => {
            if bench {
                let sample: [Board; 8] = [
                    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap(),
                    "rnbqkbnr/pp2pppp/8/2ppP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3".parse().unwrap(),
                    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1".parse().unwrap(),
                    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4".parse().unwrap(),
                    "r1bqk2r/ppp2ppp/2n2n2/2bpp3/8/3P1NP1/PPP1PPBP/RNBQK2R w KQkq - 0 1".parse().unwrap(),
                    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1".parse().unwrap(),
                    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10".parse().unwrap(),
                    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w - - 0 1".parse().unwrap(),
                ];
                let bench_mode = |label: &str, f: fn(&pawn_net::PawnNet, &[Board]) -> Vec<pawn_net::PawnForward>| {
                    let mut b1_med = 0.0f64;
                    println!("=== {label} (m = B * {}) ===", 64 + pn.n_think);
                    for &bs in &[1usize, 4, 8] {
                        let batch = &sample[..bs];
                        for _ in 0..3 {
                            std::hint::black_box(f(pn, batch));
                        }
                        let iters = if bs == 1 { 20 } else { 12 };
                        let mut times = Vec::with_capacity(iters);
                        for _ in 0..iters {
                            let t = std::time::Instant::now();
                            std::hint::black_box(f(pn, batch));
                            times.push(t.elapsed().as_secs_f64() * 1000.0);
                        }
                        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let med = times[times.len() / 2];
                        let min = times[0];
                        if bs == 1 {
                            b1_med = med;
                        }
                        println!(
                            "  B={bs}: med={med:.2}ms (min={min:.2}ms) | per_board={:.2}ms | ratio_vs_B1={:.2}x",
                            med / bs as f64,
                            med / b1_med
                        );
                    }
                };
                bench_mode("seq (0-rayon, 1-thread)", pawn_net::PawnNet::forward_batch_seq);
                bench_mode("par (rayon multi-thread)", pawn_net::PawnNet::forward_batch_par);
                return;
            }
            if dump_v3 {
                let flip = board.side_to_move() == cozy_chess::Color::Black;
                let masks = linn::prep_v2::compute_aux_masks(&board, flip);
                println!("MASKS {} {} {} {}", masks[0], masks[1], masks[2], masks[3]);
                let fwd = pn.forward_raw(&board);
                let (pol4096, _) = pn.forward_4096(&board);
                let logits = pn.legal_logits(&fwd, &board, &legal);
                let q_wps = pn.legal_q_wps(&fwd, &board, &legal);
                println!("SCALARS {:.8} {:.8} {:.8} {:.8}", fwd.wp, fwd.val_logit, fwd.v_anchor, fwd.err_hat);
                println!("POL4096 {}", pol4096.iter().map(|x| format!("{x:.8}")).collect::<Vec<_>>().join(" "));
                for (i, mv) in legal.iter().enumerate() {
                    let qv = q_wps.as_ref().map_or(f32::NAN, |qs| qs[i]);
                    println!("LEGAL {} {:.8} {:.8}", cozy_chess::util::display_uci_move(&board, *mv), logits[i], qv);
                }
                return;
            }
            let t0 = std::time::Instant::now();
            if dump {
                let (pol, val_logit) = pn.forward_4096(&board);
                let mut v = pol;
                v.push(val_logit);
                println!("{}", v.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join(" "));
                return;
            }
            let fwd = pn.forward_raw(&board);
            let dt = t0.elapsed();
            let logits = pn.legal_logits(&fwd, &board, &legal);
            let q_wps = pn.legal_q_wps(&fwd, &board, &legal);
            let probs = policy::softmax_over_legal(&logits);
            let mut order: Vec<usize> = (0..legal.len()).collect();
            order.sort_by(|&a, &b| policy::cmp_f32(probs[b], probs[a]));
            println!("infer: {} legal, forward={dt:?}", legal.len());
            for &i in order.iter().take(5) {
                let q_str = q_wps.as_ref().map_or(String::new(), |qs| format!(" q={:.4}", qs[i]));
                println!("  {} p={:.4} logit={:.4}{q_str}", cozy_chess::util::display_uci_move(&board, legal[i]), probs[i], logits[i]);
            }
            println!("value: wp={:.4} logit={:.4} err_hat={:.4}", fwd.wp, fwd.val_logit, fwd.err_hat);
            println!("best: {}", cozy_chess::util::display_uci_move(&board, legal[order[0]]));
        }
    }
}
