//! Mode C performance profile probe (2026-12-11, roadmap §5 audit follow-up).
//! Counting-allocator + microbenchmarks + search ablations (mate1/solver on/off)
//! + warm persistent-tree game line. Single-threaded; pin with `taskset -c 2`.
//! Usage: cargo run --release --bin probe_modec_profile [--section name]
use cozy_chess::Board;
use linn::board::HistoryBoard;
use linn::fast_search::{
    find_forced_mate_nodes, legal_moves, play, search_c, EvalCtx, SearchCOptions,
};
use linn::pawn_net::{Model, PawnNet};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

// ---------- counting allocator ----------
static N_ALLOC: AtomicU64 = AtomicU64::new(0);
static B_ALLOC: AtomicU64 = AtomicU64::new(0);
static B_FREE: AtomicU64 = AtomicU64::new(0);
struct Counting;
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        N_ALLOC.fetch_add(1, Ordering::Relaxed);
        B_ALLOC.fetch_add(l.size() as u64, Ordering::Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        B_FREE.fetch_add(l.size() as u64, Ordering::Relaxed);
        System.dealloc(p, l)
    }
}
#[global_allocator]
static GLOBAL: Counting = Counting;
fn alloc_reset() {
    N_ALLOC.store(0, Ordering::Relaxed);
    B_ALLOC.store(0, Ordering::Relaxed);
    B_FREE.store(0, Ordering::Relaxed);
}
fn alloc_snap() -> (u64, u64, u64) {
    (
        N_ALLOC.load(Ordering::Relaxed),
        B_ALLOC.load(Ordering::Relaxed),
        B_FREE.load(Ordering::Relaxed),
    )
}

// ---------- helpers ----------
fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
/// Median per-iter cost (ns) over `rounds` rounds of `iters` calls.
fn bench_ns<F: FnMut()>(iters: usize, rounds: usize, mut f: F) -> f64 {
    for _ in 0..(iters / 10).max(10) {
        f();
    }
    let mut per = Vec::new();
    for _ in 0..rounds {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        per.push(t.elapsed().as_nanos() as f64 / iters as f64);
    }
    med(per)
}
const KIWI: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1";
const START_E4: &str = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
const MID: &str = "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10";
const NF6: &str = "r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 0 20";
const ENDGAME: &str = "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - - 0 1";
const MATE1ROOT: &str = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4";
const LINE: [&str; 21] = [
    "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6", "d2d3", "a7a6", "b2b4",
    "c5b4", "c1b2", "b4a5", "d1e2", "d8e7", "f3e5", "c6e5", "c4d5", "e7d6", "d5f7",
];

fn main() {
    let only = std::env::args().nth(1);
    let want = |s: &str| only.as_deref().map_or(true, |o| o == s);
    let net_path = std::env::var("LINN_PROBE_NET").unwrap_or_else(|_| "nets/lily_v2.bin".to_string());
    let net = match Model::load(&net_path).expect("load net") {
        Model::Pawn(p) => p,
        _ => panic!("pawn only"),
    };
    let boards8: Vec<Board> = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pp2pppp/8/2ppP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        KIWI,
        MATE1ROOT,
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
        MID,
        NF6,
    ]
    .iter()
    .map(|f| Board::from_str(f).unwrap_or_else(|e| panic!("bad fen {f}: {e:?}")))
    .collect();

    if want("forward") {
        println!("== forward_batch_seq B=1 (counting allocator over the calls) ==");
        let kiwi = boards8[2].clone();
        let run = |boards: &[Board], iters: usize, label: &str| {
            // warmup
            for _ in 0..5 {
                black_box(net.forward_batch_seq(boards));
            }
            alloc_reset();
            let t = Instant::now();
            for _ in 0..iters {
                black_box(net.forward_batch_seq(boards));
            }
            let dt = t.elapsed().as_secs_f64() * 1e3;
            let (n, ba, bf) = alloc_snap();
            let bs = boards.len();
            println!(
                "{label}: {:.3} ms/board | allocs/iter={} (per board {:.1}) | bytes alloc/iter={} (per board {:.0} B = {:.0} KiB) | freed/iter={}",
                dt / iters as f64 / bs as f64,
                n / iters as u64,
                n as f64 / iters as f64 / bs as f64,
                ba / iters as u64,
                ba as f64 / iters as f64 / bs as f64,
                ba as f64 / iters as f64 / bs as f64 / 1024.0,
                bf / iters as u64
            );
        };
        run(std::slice::from_ref(&kiwi), 200, "same board B=1    ");
        run(&boards8, 60, "cycle 8 boards B=8");
        // zeroing cost reference: 1 MiB vec![0] vs with_capacity
        let z_ns = bench_ns(200, 3, || {
            black_box(vec![0.0f32; 262_144]);
        });
        let c_ns = bench_ns(200, 3, || {
            black_box(Vec::<f32>::with_capacity(262_144));
        });
        println!(
            "1MiB scratch: vec![0;262144] = {:.0} ns | with_capacity = {:.0} ns | zeroing delta = {:.0} ns",
            z_ns, c_ns, z_ns - c_ns
        );
    }

    if want("micro") {
        println!("== micro op costs (kiwipete unless noted) ==");
        let kiwi = Board::from_str(KIWI).unwrap();
        let legal = legal_moves(&kiwi);
        println!("kiwipete legal moves: {}", legal.len());
        let per = |label: &str, val_ns: f64, extra: &str| {
            println!("  {label:<52} {val_ns:>10.0} ns {extra}");
        };
        per(
            "legal_moves(board)",
            bench_ns(2000, 3, || {
                black_box(legal_moves(&kiwi));
            }),
            "",
        );
        per(
            "board.clone()",
            bench_ns(20000, 3, || {
                black_box(kiwi.clone());
            }),
            "",
        );
        per(
            "play(board, mv) [fixed mv]",
            bench_ns(20000, 3, || {
                black_box(play(&kiwi, legal[0]));
            }),
            "",
        );
        // all-legals sweep = cost of one mate-probe inner loop (play+in_check per move)
        let sweep = bench_ns(200, 3, || {
            let mut acc = 0u32;
            for &mv in &legal {
                let c = play(&kiwi, mv);
                acc += linn::fast_search::in_check(&c) as u32;
                black_box(&c);
            }
            black_box(acc);
        });
        per("play+in_check for ALL legal (mate1 probe inner)", sweep, &format!("= {:.0} ns/move", sweep / legal.len() as f64));
        let sweep_h = bench_ns(200, 3, || {
            let mut acc = 0u64;
            for &mv in &legal {
                acc = acc.wrapping_add(play(&kiwi, mv).hash_without_ep());
            }
            black_box(acc);
        });
        per("play+hash_without_ep for ALL legal (child-hash precompute)", sweep_h, &format!("= {:.0} ns/move", sweep_h / legal.len() as f64));
        let (m1, n1) = find_forced_mate_nodes(&kiwi, 1, 2000);
        per(
            "find_forced_mate_nodes(kiwi,1) one probe",
            bench_ns(300, 3, || {
                black_box(find_forced_mate_nodes(&kiwi, 1, 2000));
            }),
            &format!("(mate={m1:?} checking-nodes={n1})"),
        );
        let (m3, n3) = find_forced_mate_nodes(&kiwi, 3, 2000);
        per(
            "find_forced_mate_nodes(kiwi,3) root oracle",
            bench_ns(30, 3, || {
                black_box(find_forced_mate_nodes(&kiwi, 3, 2000));
            }),
            &format!("(mate={m3:?} checking-nodes={n3})"),
        );
        let matey = Board::from_str("2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w - - 0 1").unwrap();
        let (mm, nm_) = find_forced_mate_nodes(&matey, 1, 2000);
        per(
            "find_forced_mate_nodes(matey,1) probe",
            bench_ns(300, 3, || {
                black_box(find_forced_mate_nodes(&matey, 1, 2000));
            }),
            &format!("(mate={mm:?} checking-nodes={nm_}; legal={})", legal_moves(&matey).len()),
        );
        let mate1b = Board::from_str(MATE1ROOT).unwrap();
        per(
            "find_forced_mate_nodes(mate1-root,3) [found at n=1]",
            bench_ns(300, 3, || {
                black_box(find_forced_mate_nodes(&mate1b, 3, 2000));
            }),
            "",
        );
        // repetition_count with real history (21-ply line)
        let mut hist = HistoryBoard::startpos();
        for s in LINE {
            hist.play(s.parse().unwrap());
        }
        per(
            "HistoryBoard::repetition_count(kiwi)",
            bench_ns(20000, 3, || {
                black_box(hist.repetition_count(&kiwi));
            }),
            "(hash_board + SipHash get)",
        );
        per(
            "legal.to_vec() (eval_one clone)",
            bench_ns(20000, 3, || {
                black_box(legal.to_vec());
            }),
            "",
        );
        // legal_logits + softmax
        let fwd = net.forward_batch_seq(std::slice::from_ref(&kiwi)).pop().unwrap();
        per(
            "legal_logits(fwd,kiwi,legal)",
            bench_ns(2000, 3, || {
                black_box(net.legal_logits(&fwd, &kiwi, &legal));
            }),
            "",
        );
        let logits = net.legal_logits(&fwd, &kiwi, &legal);
        per(
            "softmax_over_legal(logits)",
            bench_ns(20000, 3, || {
                black_box(linn::policy::softmax_over_legal(&logits));
            }),
            "",
        );
        // EvalCtx creation (8192-slot cache vec)
        per(
            "EvalCtx::new(net, 8192)",
            bench_ns(200, 3, || {
                black_box(EvalCtx::new(&net, 8192));
            }),
            "",
        );
        // eval_one: miss (fresh ctx each) vs hit (same legal / reversed legal)
        let miss_ns = {
            let mut times = Vec::new();
            for _ in 0..3 {
                let boards: Vec<Board> = boards8.iter().cloned().collect();
                let t = Instant::now();
                for b in &boards {
                    let mut ctx = EvalCtx::new(&net, 8192);
                    let l = legal_moves(b);
                    black_box(ctx.eval_one(b, &l));
                }
                times.push(t.elapsed().as_nanos() as f64 / boards.len() as f64);
            }
            med(times)
        };
        println!("  {:<52} {:>10.0} ns (incl EvalCtx::new, 8 boards)", "eval_one MISS (fresh ctx)", miss_ns);
        let mut ctx = EvalCtx::new(&net, 8192);
        let eg = Board::from_str(ENDGAME).unwrap();
        let eg_legal = legal_moves(&eg);
        per(
            "eval_one HIT same legal order",
            bench_ns(2000, 3, || {
                black_box(ctx.eval_one(&eg, &eg_legal));
            }),
            "",
        );
        let mut rev = eg_legal.clone();
        rev.reverse();
        per(
            "eval_one HIT reversed legal (align O(L^2))",
            bench_ns(2000, 3, || {
                black_box(ctx.eval_one(&eg, &rev));
            }),
            "",
        );
    }

    if want("ablate") {
        println!("== search_c cold ablations @400 (fresh ctx, history=None) ==");
        for fen in [START_E4, KIWI, MID, NF6] {
            let b = Board::from_str(fen).unwrap();
            for (label, mate1, solver) in [("base mate1+solver", true, true), ("mate1 OFF", false, true), ("solver OFF", true, false)] {
                let mut walls = Vec::new();
                let mut desc = String::new();
                for _ in 0..2 {
                    let mut ctx = EvalCtx::new(&net, 8192);
                    let opts = SearchCOptions {
                        budget_nn: 400,
                        use_mate1: mate1,
                        use_solver: solver,
                        ..Default::default()
                    };
                    let t = Instant::now();
                    let (mv, st) = search_c(&mut ctx, None, &b, &opts);
                    walls.push(t.elapsed().as_secs_f64() * 1e3);
                    let (nodes, rootv) = ctx.c_tree.as_ref().map(|t| t.telemetry()).unwrap_or((0, 0));
                    desc = format!(
                        "nn={} hits={} exp={} mate_nodes={} nodes={} sims={} mv={:?}",
                        st.nn_evals, st.cache_hits, st.expansions, st.mate_oracle_nodes, nodes, rootv, mv.map(|m| m.to_string())
                    );
                }
                println!("{:.28} {:<18} wall={:>7.1} ms  {}", fen, label, med(walls), desc);
            }
        }
    }

    if want("warm") {
        println!("== warm game line (21 plies, budget 200/ply, history=Some) ==");
        for (label, reuse, fresh_ctx) in [
            ("persistent ctx+tree", true, false),
            ("persistent ctx, reuse OFF", false, false),
            ("fresh ctx each ply     ", true, true),
        ] {
            let mut hist = HistoryBoard::startpos();
            let mut ctx = EvalCtx::new(&net, 8192);
            let (mut tnn, mut thit, mut texp, mut twall) = (0usize, 0usize, 0usize, 0.0f64);
            print!("{label}: ");
            for s in LINE {
                hist.play(s.parse().unwrap());
                if fresh_ctx {
                    ctx = EvalCtx::new(&net, 8192);
                }
                let board = hist.board().clone();
                let opts = SearchCOptions {
                    budget_nn: 200,
                    use_reuse: reuse,
                    ..Default::default()
                };
                let t = Instant::now();
                let (_mv, st) = search_c(&mut ctx, Some(&hist), &board, &opts);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                tnn += st.nn_evals;
                thit += st.cache_hits;
                texp += st.expansions;
                twall += ms;
                let nodes = ctx.c_tree.as_ref().map(|tr| tr.telemetry().0).unwrap_or(0);
                print!("[nn={} hit={} exp={} nodes={} {:.0}ms] ", st.nn_evals, st.cache_hits, st.expansions, nodes, ms);
            }
            println!();
            println!(
                "  TOTAL wall={twall:.0} ms nn={tnn} hits={thit} expansions={texp} -> {:.3} ms/nn-miss, {:.3} ms/expansion, hit_rate={:.1}%",
                twall / tnn.max(1) as f64,
                twall / texp.max(1) as f64,
                100.0 * thit as f64 / (tnn + thit).max(1) as f64
            );
        }
        // allocation cost of one warm search
        {
            let mut hist = HistoryBoard::startpos();
            for s in &LINE[..10] {
                hist.play(s.parse().unwrap());
            }
            let mut ctx = EvalCtx::new(&net, 8192);
            let opts = SearchCOptions { budget_nn: 400, ..Default::default() };
            let board = hist.board().clone();
            search_c(&mut ctx, Some(&hist), &board, &opts); // warm tree/cache
            hist.play(LINE[10].parse().unwrap());
            let board = hist.board().clone();
            alloc_reset();
            let t = Instant::now();
            let (mv, st) = search_c(&mut ctx, Some(&hist), &board, &opts);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let (n, ba, _bf) = alloc_snap();
            println!(
                "allocs during one warm search_c@400: wall={ms:.0} ms nn={} hits={} exp={} mv={:?} | allocs={} ({:.1}/nn) bytes={} ({:.0} KiB/search, {:.1} KiB/nn)",
                st.nn_evals, st.cache_hits, st.expansions, mv.map(|m| m.to_string()),
                n, n as f64 / st.nn_evals.max(1) as f64,
                ba, ba as f64 / 1024.0, ba as f64 / 1024.0 / st.nn_evals.max(1) as f64
            );
        }
    }
    let _: &PawnNet = &net;
    let _ = legal_moves(&boards8[0])[0];
}
