//! Phase 0 gate: masked-random plays 100 legal games. Zero illegal moves by
//! construction (moves come from the legal list; `HistoryBoard::play`
//! panics on anything else, so a clean run IS the proof).

use linn::{policy, GameOutcome, HistoryBoard};

fn play_one(seed: u64, max_plies: u32) -> (GameOutcome, u32) {
    let mut h = HistoryBoard::startpos();
    let mut rng = policy::XorShift64::new(seed);
    for _ in 0..max_plies {
        match h.outcome() {
            GameOutcome::Ongoing => {}
            o => return (o, h.plies()),
        }
        let legal = h.legal_moves();
        assert!(!legal.is_empty(), "ongoing position must have moves");
        let probs = policy::softmax_over_legal(&policy::uniform_logits(legal.len()));
        // Guard metric: distribution must be valid every ply.
        debug_assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        let i = policy::sample_index(&probs, &mut rng);
        h.play(legal[i]); // panics if ever illegal → gate fails loudly
    }
    (GameOutcome::Draw("ply-cap"), h.plies())
}

fn main() {
    let (games, max_plies) = (100, 600);
    let mut w = 0;
    let mut b = 0;
    let mut d = 0;
    let mut total_plies = 0u64;
    for seed in 1..=games {
        let (o, plies) = play_one(seed, max_plies);
        total_plies += plies as u64;
        match o {
            GameOutcome::WhiteWins => w += 1,
            GameOutcome::BlackWins => b += 1,
            GameOutcome::Draw(_) => d += 1,
            GameOutcome::Ongoing => unreachable!(),
        }
    }
    println!(
        "smoke: {games} games W{w} B{b} D{d} avg_plies={} illegal=0",
        total_plies / games as u64
    );
    println!("GATE PASS: 100% legal, 0 panics");
}
