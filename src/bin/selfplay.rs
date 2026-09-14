//! Self-play: the net plays itself, games out as PGN.
//!
//! Usage: `cargo run --release --bin selfplay -- <net.bin> [games=1] [out.pgn] [--temp=0.5] [--seed=1]`
//! Both sides use the same net, one-ply policy (no search yet — this is the
//! pre-MCTS baseline; expect weak-but-legal chess). Move choice: sample from
//! softmax(logits/T) with a seeded XorShift64 (T=0 → argmax). Every move comes
//! from the legal list, so the PGN is legal by construction.
//! Paste the PGN into Lichess analysis (https://lichess.org/analysis).

use cozy_chess::Color;
use linn::{net, policy, GameOutcome, HistoryBoard};

fn play_game(nn: &net::Nano, seed: u64, temp: f32, max_plies: u32) -> (Vec<String>, String) {
    let mut h = HistoryBoard::startpos();
    let mut rng = policy::XorShift64::new(seed);
    let mut sans: Vec<String> = Vec::new();
    for _ in 0..max_plies {
        match h.outcome() {
            GameOutcome::Ongoing => {}
            o => return (sans, result_str(&o)),
        }
        let black_stm = h.board().side_to_move() == Color::Black;
        let out = nn.forward(&net::encode_planes(h.board()));
        let legal = h.legal_moves();
        let mut logits = net::legal_logits(&out, black_stm, &legal);
        let i = if temp <= 0.0 {
            policy::argmax_index(&logits)
        } else {
            for l in &mut logits {
                *l /= temp;
            }
            policy::sample_index(&policy::softmax_over_legal(&logits), &mut rng)
        };
        // SAN first (needs the pre-move board), then play through the guard.
        sans.push(cozy_chess::util::display_san_move(h.board(), legal[i]).to_string());
        h.play(legal[i]);
    }
    (sans, "1/2-1/2".to_string())
}

fn result_str(o: &GameOutcome) -> String {
    match o {
        GameOutcome::WhiteWins => "1-0".to_string(),
        GameOutcome::BlackWins => "0-1".to_string(),
        GameOutcome::Draw(_) => "1/2-1/2".to_string(),
        GameOutcome::Ongoing => "*".to_string(),
    }
}

fn to_pgn(game_no: u64, sans: &[String], result: &str, net_name: &str) -> String {
    let mut s = String::new();
    s.push_str(&format!("[Event \"LiNN selfplay {game_no}\"]\n"));
    s.push_str("[Site \"Local\"]\n");
    s.push_str("[Date \"2026.09.15\"]\n");
    s.push_str(&format!("[White \"{net_name}\"]\n"));
    s.push_str(&format!("[Black \"{net_name}\"]\n"));
    s.push_str(&format!("[Result \"{result}\"]\n\n"));
    for (i, san) in sans.iter().enumerate() {
        if i % 2 == 0 {
            s.push_str(&format!("{}. ", i / 2 + 1));
        }
        s.push_str(san);
        s.push(' ');
    }
    s.push_str(result);
    s.push_str("\n\n");
    s
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: selfplay <net.bin> [games=1] [out.pgn] [--temp=0.5] [--seed=1]");
        std::process::exit(2);
    }
    let path = &args[1];
    // Positionals (games, out) may interleave with --flags in any order.
    let mut temp = 0.5f32;
    let mut seed0 = 1u64;
    let mut pos: Vec<&String> = Vec::new();
    for a in &args[2..] {
        if let Some(v) = a.strip_prefix("--temp=") {
            temp = v.parse().expect("bad temp");
        } else if let Some(v) = a.strip_prefix("--seed=") {
            seed0 = v.parse().expect("bad seed");
        } else {
            pos.push(a);
        }
    }
    let games: u64 = pos.first().and_then(|s| s.parse().ok()).unwrap_or(1);
    let outp = pos.get(1).cloned().cloned().unwrap_or_else(|| "selfplay.pgn".to_string());
    let nn = net::Nano::load(path).expect("load net");
    let net_name = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("linn");
    let mut pgn = String::new();
    let (mut w, mut b, mut d) = (0, 0, 0);
    for g in 0..games {
        let (sans, res) = play_game(&nn, seed0 + g * 0x9E3779B9, temp, 600);
        match res.as_str() {
            "1-0" => w += 1,
            "0-1" => b += 1,
            _ => d += 1,
        }
        println!("game {}: {} plies={} W{} B{} D{}", g + 1, res, sans.len(), w, b, d);
        pgn.push_str(&to_pgn(g + 1, &sans, &res, net_name));
    }
    std::fs::write(&outp, &pgn).expect("write pgn");
    println!("wrote {outp} ({games} games)");
}
