//! Policy over the LEGAL list only.
//!
//! Phase 0 has no weights: `uniform_logits` + [`sample_index`] is the
//! masked-random player. Phase 1 replaces the logits source with the
//! 1968-head net; these ops stay identical (gather → softmax → pick).

/// Tiny xorshift64 — no `rand` dependency for the hot self-play loop.
pub struct XorShift64(pub u64);

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        // SplitMix64 finalizer: diffuses small sequential seeds (game
        // indices) across the full u64 range. The old `seed.max(CONST)`
        // clamp collapsed EVERY game seed (all < CONST) to one constant —
        // identical sampling + Dirichlet streams in all 872 startpos games
        // (G1 dupe lesson). Same seed still gives the same stream (R10).
        let mut x = seed.wrapping_add(0x9E3779B97F4A7C15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58476D1CE4E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D049BB133111EB);
        x ^= x >> 31;
        Self(x.max(1))
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
}

/// Softmax over an arbitrary logit slice (one entry per LEGAL move).
/// Illegal moves are unrepresentable — there is no index for them.
pub fn softmax_over_legal(logits: &[f32]) -> Vec<f32> {
    assert!(!logits.is_empty(), "no legal moves: adjudicate first");
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

/// Uniform logits = masked-random player (the G0 baseline).
pub fn uniform_logits(n: usize) -> Vec<f32> {
    vec![0.0; n]
}

/// Total float ordering for search/policy comparisons: NaN (from a
/// corrupted net) sorts as −∞ instead of panicking `partial_cmp().unwrap()`.
pub fn cmp_f32(a: f32, b: f32) -> std::cmp::Ordering {
    let a = if a.is_nan() { f32::NEG_INFINITY } else { a };
    let b = if b.is_nan() { f32::NEG_INFINITY } else { b };
    a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
}

pub fn argmax_index(probs: &[f32]) -> usize {
    probs
        .iter()
        .enumerate()
        .max_by(|a, b| cmp_f32(*a.1, *b.1))
        .map(|(i, _)| i)
        .unwrap()
}

pub fn sample_index(probs: &[f32], rng: &mut XorShift64) -> usize {
    let r = (rng.next_u64() as f64 / u64::MAX as f64) as f32;
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r < acc {
            return i;
        }
    }
    probs.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let p = softmax_over_legal(&[1.0, 2.0, 3.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // Highest logit wins.
        assert_eq!(argmax_index(&p), 2);
    }

    /// Bug 8: NaN scores must not panic argmax; NaN sorts last.
    #[test]
    fn argmax_nan_sorts_last() {
        assert_eq!(argmax_index(&[0.1, f32::NAN, 0.2]), 2);
        assert_eq!(cmp_f32(f32::NAN, 0.0), std::cmp::Ordering::Less);
        assert_eq!(cmp_f32(0.0, f32::NAN), std::cmp::Ordering::Greater);
    }

    #[test]
    fn uniform_is_uniform() {
        let p = softmax_over_legal(&uniform_logits(20));
        for &x in &p {
            assert!((x - 0.05).abs() < 1e-5);
        }
    }
}
