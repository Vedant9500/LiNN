//! Research probe: Mode C PV depth + wall time at fixed eval budgets.
use cozy_chess::Board;
use linn::fast_search::{search_c, EvalCtx, SearchCOptions};
use linn::pawn_net::Model;
use std::str::FromStr;

fn main() {
    let net = match Model::load("nets/lily_v2.bin").unwrap() {
        Model::Pawn(pn) => pn,
        _ => panic!("pawn only"),
    };
    let fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
        "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w - - 0 1",
    ];
    for budget in [100usize, 200, 400, 800, 1600] {
        println!("== budget {budget} ==");
        for fen in fens {
            let b = Board::from_str(fen).unwrap();
            let mut ctx = EvalCtx::new(&net, 8192);
            let opts = SearchCOptions { budget_nn: budget, ..Default::default() };
            let t0 = std::time::Instant::now();
            let (mv, stats) = search_c(&mut ctx, None, &b, &opts);
            let dt = t0.elapsed().as_secs_f64();
            match ctx.c_tree.as_ref() {
                Some(tree) => {
                    let (nodes, rootv) = tree.telemetry();
                    println!("{:.34} pvdepth={:>2} nodes={:>6} nn={:>5} hits={:>4} sims~{} {:.2}s mv={:?} mate_oracle={}",
                        fen, tree.pv_depth(), nodes, stats.nn_evals, stats.cache_hits, rootv, dt,
                        mv.map(|m| m.to_string()), stats.mate_oracle_nodes);
                }
                None => println!("{:.34} (no tree; mate oracle / forced) nn={} {:.2}s mv={:?}",
                    fen, stats.nn_evals, dt, mv.map(|m| m.to_string())),
            }
        }
    }
}
