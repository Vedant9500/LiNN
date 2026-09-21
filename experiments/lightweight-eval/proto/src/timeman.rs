//! Time management: sudden-death baseline (optimum/maximum) + bench mode.
//!
//! Baseline formula (both fields derive from it):
//!   base = time_ms / 20 + inc_ms / 2
//!   optimum_ms = base, maximum_ms = min(time_ms, 4 * base)
//! so the engine can spend one `base` slice per move on average but stretch
//! to 4x on a fail-low extra iteration, never exceeding remaining time.
//!
//! Sudden-death upgrade path (NOT implemented, recorded for phase 2):
//! pass `moves_to_go` (time_ms / max(1,moves_to_go) slice instead of /20),
//! scale optimum by position complexity (piece count / pawn-structure hash),
//! add ponder-hit reuse (keep last search's bound, halve elapsed credit) and
//! byoyomi support (main_time + periods * period_ms). `TimeManager` only
//! needs new constructor args; `should_stop`/`over_max` call sites stay.

use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub enum TimeControl {
    /// Bench mode: fixed depth, NEVER truncates on time.
    FixedDepth(u32),
    /// Sudden-death-ish clock: remaining `time_ms` + `inc_ms` per move.
    Clock { time_ms: u64, inc_ms: u64 },
}

#[derive(Debug)]
pub struct TimeManager {
    pub optimum_ms: u64,
    pub maximum_ms: u64,
    start: Instant,
    clocked: bool,
}

impl TimeManager {
    pub fn new(tc: TimeControl) -> Self {
        match tc {
            TimeControl::FixedDepth(_) => Self {
                optimum_ms: u64::MAX,
                maximum_ms: u64::MAX,
                start: Instant::now(),
                clocked: false,
            },
            TimeControl::Clock { time_ms, inc_ms } => {
                let base = time_ms / 20 + inc_ms / 2;
                let optimum_ms = base.max(1);
                let maximum_ms = (optimum_ms.saturating_mul(4)).min(time_ms).max(1);
                Self {
                    optimum_ms,
                    maximum_ms,
                    start: Instant::now(),
                    clocked: true,
                }
            }
        }
    }

    /// Max depth for this control. Clock is time-driven, but a 64-ply safety
    /// bound keeps a pathological stable position from looping forever
    /// (unreachable in real games; ID always stops on time first).
    pub fn max_depth(&self, tc: TimeControl) -> u32 {
        match tc {
            TimeControl::FixedDepth(d) => d,
            TimeControl::Clock { .. } => 64,
        }
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    /// Checked between ID iterations: stop once past optimum.
    /// Always false for FixedDepth (bench mode never truncates).
    pub fn should_stop(&self) -> bool {
        self.clocked && self.elapsed_ms() >= self.optimum_ms
    }

    /// Hard cap: search must abort once past maximum.
    /// Always false for FixedDepth.
    pub fn over_max(&self) -> bool {
        self.clocked && self.elapsed_ms() >= self.maximum_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_formula_matches_spec() {
        // base = 1000/20 + 10/2 = 55; max = min(1000, 220) = 220.
        let tm = TimeManager::new(TimeControl::Clock {
            time_ms: 1000,
            inc_ms: 10,
        });
        assert_eq!(tm.optimum_ms, 55);
        assert_eq!(tm.maximum_ms, 220);
    }

    #[test]
    fn fixed_depth_never_stops() {
        let tm = TimeManager::new(TimeControl::FixedDepth(6));
        assert!(!tm.should_stop());
        assert!(!tm.over_max());
    }
}
