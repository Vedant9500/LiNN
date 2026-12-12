//! Batch arena. One immutable net per player, independent contexts per game.
use cozy_chess::util::{display_uci_move, parse_uci_move};
use cozy_chess::Color;
use linn::fast_search::{search_c, searchless_move, EvalCtx, SearchCOptions};
use linn::pawn_net::PawnNet;
use linn::{GameOutcome, HistoryBoard};
use rayon::prelude::*;
use serde_json::{json, Value};

fn opening(net: &PawnNet, draws: &Value) -> Value {
    let mut game = HistoryBoard::startpos();
    let mut moves = vec![];
    for u in draws.as_array().unwrap() {
        let legal = game.legal_moves();
        let fwd = net
            .forward_batch_seq(std::slice::from_ref(game.board()))
            .pop()
            .unwrap();
        let logits = net.legal_logits(&fwd, game.board(), &legal);
        let mut order: Vec<_> = (0..legal.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        order.truncate(5);
        let weights: Vec<_> = order
            .iter()
            .map(|&j| (logits[j] - logits[order[0]]).exp() as f64)
            .collect();
        let mut r = u.as_f64().unwrap() * weights.iter().sum::<f64>();
        let i = weights
            .iter()
            .position(|w| {
                r -= w;
                r <= 0.0
            })
            .unwrap_or(weights.len() - 1);
        let mv = legal[order[i]];
        moves.push(display_uci_move(game.board(), mv).to_string());
        game.play(mv);
        if game.outcome() != GameOutcome::Ongoing || game.repetition_count(game.board()) > 1 {
            return Value::Null;
        }
    }
    json!({"moves":moves, "hash":game.board().hash_without_ep().to_string()})
}

fn play(nets: &[PawnNet], line: &Value, white: usize, black: usize, budget: usize) -> Value {
    let mut game = HistoryBoard::startpos();
    for m in line["moves"].as_array().unwrap() {
        let mv = parse_uci_move(game.board(), m.as_str().unwrap()).unwrap();
        game.play(mv);
    }
    let mut players = [
        EvalCtx::new(&nets[white], 512),
        EvalCtx::new(&nets[black], 512),
    ];
    let opts = SearchCOptions {
        budget_nn: budget,
        ..Default::default()
    };
    let mut moves = vec![];
    let (score, reason) = loop {
        match game.outcome() {
            GameOutcome::WhiteWins => break (1., "mate"),
            GameOutcome::BlackWins => break (0., "mate"),
            GameOutcome::Draw(reason) => break (0.5, reason),
            GameOutcome::Ongoing if game.plies() >= 400 => break (0.5, "cap"),
            _ => {}
        }
        let b = game.board();
        let ctx = &mut players[usize::from(b.side_to_move() == Color::Black)];
        let mv = if budget == 0 {
            searchless_move(ctx, Some(&game), b).0
        } else {
            search_c(ctx, Some(&game), b, &opts).0
        }
        .expect("no move in live position");
        moves.push(display_uci_move(b, mv).to_string());
        game.play(mv);
    };
    json!({"white":white,"black":black,"opening":line["hash"],"moves":moves,
           "score":score,"reason":reason,"evals":[players[0].nn_evals,players[1].nn_evals]})
}

fn main() {
    let job: Value = serde_json::from_reader(std::io::stdin().lock()).unwrap();
    let nets: Vec<_> = job["paths"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| PawnNet::load(p.as_str().unwrap()).unwrap())
        .collect();
    let results: Vec<_> = if let Some(draws) = job["draws"].as_array() {
        draws.par_iter().map(|d| opening(&nets[0], d)).collect()
    } else {
        let lines = job["openings"].as_array().unwrap();
        let budget = job["budget"].as_u64().unwrap() as usize;
        // Explicit fixtures allow equal schedules against a common panel.
        // Legacy runs still use the full round robin.
        let fixtures: Vec<[usize; 2]> = match job.get("fixtures") {
            Some(list) => serde_json::from_value(list.clone()).expect("invalid fixtures"),
            None => (0..nets.len())
                .flat_map(|a| (a + 1..nets.len()).map(move |b| [a, b]))
                .collect(),
        };
        let mut pairs = vec![];
        for [a, b] in fixtures {
            assert!(a != b && a < nets.len() && b < nets.len());
            for line in lines {
                pairs.push((a, b, line));
                pairs.push((b, a, line));
            }
        }
        pairs
            .par_iter()
            .map(|&(a, b, line)| play(&nets, line, a, b, budget))
            .collect()
    };
    serde_json::to_writer(std::io::stdout().lock(), &results).unwrap();
}
