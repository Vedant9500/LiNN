//! Research probe (not shipped search): how much do early-exit / layer-skipped
//! PAWN forwards agree with the full forward, and does a parent forward's
//! bilinear pq/pk already rank the child's replies?
//!
//! Positions: handpicked FENs + deterministic random playouts (xorshift).
//! Usage: probe_layers [net.bin] [n_playout_positions]

use cozy_chess::{Board, Color, Move};
use linn::pawn_net::Model;
use std::str::FromStr;

fn legal(board: &Board) -> Vec<Move> {
    let mut v = Vec::new();
    board.generate_moves(|pm| { v.extend(pm); false });
    v
}

fn play(board: &Board, mv: Move) -> Board {
    let mut b = board.clone();
    b.play_unchecked(mv);
    b
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() { return Vec::new(); }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
    let s: f32 = exps.iter().sum();
    exps.iter().map(|e| e / s).collect()
}

fn topk(probs: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
    idx.truncate(k);
    idx
}

fn pearson(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len() as f32;
    let (ma, mb) = (a.iter().sum::<f32>() / n, b.iter().sum::<f32>() / n);
    let (mut cov, mut va, mut vb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        cov += (x - ma) * (y - mb);
        va += (x - ma).powi(2);
        vb += (y - mb).powi(2);
    }
    cov / (va.sqrt() * vb.sqrt()).max(1e-12)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let net_path = args.get(1).map(|s| s.as_str()).unwrap_or("nets/lily_v2.bin");
    let n_play = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(120usize);
    let net = match Model::load(net_path).expect("load net") {
        Model::Pawn(pn) => pn,
        _ => panic!("expected PAWN net"),
    };

    let mut positions: Vec<Board> = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pp2pppp/8/2ppP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        "r1bqk2r/ppp2ppp/2n2n2/2bpp3/8/3P1NP1/PPP1PPBP/RNBQK2R w KQkq - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w - - 0 1",
        "r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 99 20",
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
        "4k3/8/8/4q3/8/5N2/8/7K w - - 0 1",
        "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - b3 0 1",
        "r2q1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPP3PP/R2QKB1R w KQ - 0 9",
        "1q6/5k2/8/8/8/8/5PPP/6K1 w - - 0 1",
        "8/8/8/8/8/3k4/3p4/3K4 w - - 0 1",
    ].iter().map(|s| Board::from_str(s).unwrap()).collect();

    // Random playouts biased to captures/checks a little (more game-like than pure random).
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut made = 0;
    while made < n_play {
        let mut b = Board::default();
        let plies = 8 + rng.below(70);
        let mut ok = true;
        for _ in 0..plies {
            let leg = legal(&b);
            if leg.is_empty() { ok = false; break; }
            // pick: 50% uniform, 50% random capture/check if any
            let mut sharp: Vec<Move> = Vec::new();
            for &m in &leg {
                let c = play(&b, m);
                if c.checkers().0 != 0 || b.piece_on(m.to).is_some() { sharp.push(m); }
            }
            let mv = if !sharp.is_empty() && rng.below(2) == 0 {
                sharp[rng.below(sharp.len())]
            } else {
                leg[rng.below(leg.len())]
            };
            b = play(&b, mv);
        }
        if ok && !legal(&b).is_empty() {
            positions.push(b);
            made += 1;
        }
    }
    positions.retain(|b| !legal(b).is_empty());
    println!("positions: {}", positions.len());

    // ---- A. layer truncation / skipping agreement ----
    let variants: Vec<(&str, Vec<usize>)> = vec![
        ("upto2", vec![0, 1]),
        ("upto3", vec![0, 1, 2]),
        ("upto4", vec![0, 1, 2, 3]),
        ("upto5", vec![0, 1, 2, 3, 4]),
        ("upto6", vec![0, 1, 2, 3, 4, 5]),
        ("upto7", vec![0, 1, 2, 3, 4, 5, 6]),
        ("skip4 [0,2,4,6]", vec![0, 2, 4, 6]),
        ("skip6b [0,2,3,5,6,7]", vec![0, 2, 3, 5, 6, 7]),
        ("skip3 [0,3,6]", vec![0, 3, 6]),
        ("skip5 [0,2,4,6,7]", vec![0, 2, 4, 6, 7]),
    ];
    let legals: Vec<Vec<Move>> = positions.iter().map(|b| legal(b)).collect();
    let full = net.forward_batch_seq(&positions);
    let full_probs: Vec<Vec<f32>> = full.iter().zip(&positions).zip(&legals)
        .map(|((f, b), l)| softmax(&net.legal_logits(f, b, l))).collect();
    let full_wp: Vec<f32> = full.iter().map(|f| f.wp).collect();

    println!("\n== A. truncated/skip vs full ({} pos) ==", positions.len());
    println!("variant            | wpMAE  wpCorr | top1agree top3ovlp | ms/board");
    for (name, layers) in &variants {
        let t0 = std::time::Instant::now();
        let fw = net.forward_batch_seq_layers(&positions, layers);
        let dt = t0.elapsed().as_secs_f64() * 1000.0 / positions.len() as f64;
        let wp: Vec<f32> = fw.iter().map(|f| f.wp).collect();
        let mae: f32 = wp.iter().zip(&full_wp).map(|(a, b)| (a - b).abs()).sum::<f32>() / wp.len() as f32;
        let corr = pearson(&wp, &full_wp);
        let (mut t1, mut t3) = (0usize, 0.0f32);
        for (i, f) in fw.iter().enumerate() {
            let p = softmax(&net.legal_logits(f, &positions[i], &legals[i]));
            let (a, b) = (topk(&p, 3), topk(&full_probs[i], 3));
            if a[0] == b[0] { t1 += 1; }
            t3 += a.iter().filter(|x| b.contains(x)).count() as f32 / 3.0;
        }
        println!("{name:<18} | {:.3}  {:.3}  | {:.3}    {:.3}   | {:.2}ms  ({} layers)",
            mae, corr, t1 as f32 / positions.len() as f32, t3 / positions.len() as f32, dt, layers.len());
    }
    let t0 = std::time::Instant::now();
    let _ = net.forward_batch_seq(&positions);
    println!("{:<18} | {:.3}ms/board (full, timed separately)",
        "full", t0.elapsed().as_secs_f64() * 1000.0 / positions.len() as f64);

    // ---- B. parent pq/pk -> child reply ranking; value smoothness ----
    println!("\n== B. parent-forward predicts child? ==");
    let pd = net.policy_dim;
    let scale = (pd as f32).powf(-0.5);
    let (mut top1_sum, mut top3_sum, mut corr_sum, mut n_childpos) = (0.0f32, 0.0f32, 0.0f32, 0usize);
    let (mut dv_sum, mut dv_n) = (0.0f32, 0usize);
    let mut dv_by_kind: std::collections::HashMap<&str, (f32, usize)> = Default::default();
    for (pi, board) in positions.iter().enumerate() {
        let pf = &full[pi];
        let flip_p = board.side_to_move() == Color::Black;
        // sample up to 8 root moves: top-4 by parent policy + 4 uniform others
        let order = topk(&full_probs[pi], usize::MAX);
        let mut sample_moves: Vec<Move> = order[..4.min(order.len())].iter().map(|&i| legals[pi][i]).collect();
        let mut rest_rng = Rng(0x1234_5678 + pi as u64);
        while sample_moves.len() < 8 && sample_moves.len() < legals[pi].len() {
            let m = legals[pi][rest_rng.below(legals[pi].len())];
            if !sample_moves.contains(&m) { sample_moves.push(m); }
        }
        for mv in sample_moves {
            let child = play(board, mv);
            let cleg = legal(&child);
            if cleg.is_empty() { continue; }
            let cf = net.forward_raw(&child);
            let clogits = net.legal_logits(&cf, &child, &cleg);
            // parent-derived scores for child moves, in parent canonical frame:
            // child's move squares mapped into parent frame (flip if parent black).
            let mut pscores: Vec<f32> = Vec::with_capacity(cleg.len());
            for m in &cleg {
                let (f, t, pr) = linn::net::move_slots(flip_p, board, m);
                let _ = pr;
                // move_slots castling detection uses `board` (parent): for child
                // castles the from/to may mis-normalize; acceptable for a probe.
                let s = if (f, t) == (0, 0) { 0.0 } else {
                    pf.pq[f * pd..(f + 1) * pd].iter().zip(&pf.pk[t * pd..(t + 1) * pd])
                        .map(|(a, b)| a * b).sum::<f32>() * scale
                };
                pscores.push(s);
            }
            let (a, b) = (topk(&pscores, 3), topk(&clogits, 3));
            top1_sum += if a[0] == b[0] { 1.0 } else { 0.0 };
            top3_sum += a.iter().filter(|x| b.contains(x)).count() as f32 / 3.0;
            corr_sum += pearson(&pscores, &clogits);
            n_childpos += 1;
            let dv = (cf.wp - (1.0 - pf.wp)).abs();
            dv_sum += dv; dv_n += 1;
            let kind = if child.checkers().0 != 0 { "check" }
                else if board.piece_on(mv.to).is_some() || (board.piece_on(mv.from) == Some(cozy_chess::Piece::Pawn) && mv.from.file() != mv.to.file()) { "capture" }
                else { "quiet" };
            let e = dv_by_kind.entry(kind).or_default();
            e.0 += dv; e.1 += 1;
        }
    }
    if n_childpos > 0 {
        println!("child positions sampled: {n_childpos}");
        println!("parent-derived reply ranking vs child own policy: top1={:.3} top3ovlp={:.3} logitPearson={:.3}",
            top1_sum / n_childpos as f32, top3_sum / n_childpos as f32, corr_sum / n_childpos as f32);
        println!("|wp_child - (1-wp_parent)| mean = {:.3}", dv_sum / dv_n.max(1) as f32);
        for (k, (s, n)) in &dv_by_kind {
            println!("  {k:<8} mean|delta| = {:.3} (n={n})", s / *n as f32);
        }
    }
}
