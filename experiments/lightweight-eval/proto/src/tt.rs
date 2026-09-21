//! Fixed-size transposition table (P2b search upgrade).
//!
//! Design notes:
//! - Fixed allocation: `mb * 2^20 / size_of::<TTEntry>()` slots rounded down
//!   to a power of two (fast index masking). Default 16 MB.
//! - Slot: `{key, depth, bound, value, best_move}`; full 64-bit key match on
//!   probe (no aliasing bugs), depth-preferred replacement (replace empty,
//!   same-key refresh, or `new_depth >= old_depth`).
//! - Mate-score adjust by ply at the store/probe boundary: a stored mate
//!   value means "mate in N from the stored node", so it is shifted by the
//!   current ply on store and un-shifted on probe. Non-mate values pass
//!   through untouched.
//! - Probed/stored by negamax ONLY, never qsearch: qsearch nodes are shallow
//!   and volatile (stand-pat horizon), so storing them would flood the table
//!   with low-value entries while probe+store cost is paid at every one of
//!   the far more numerous qsearch nodes. Standard practice; documented here
//!   per the P2b work order.

use std::cell::Cell;

use cozy_chess::Move;

use crate::search::Q_MATE;

/// Default table size in MB (P2b work order).
pub const DEFAULT_TT_MB: usize = 16;

/// Mate scores live within `MATE_BOUND..=Q_MATE`; mirrors the `MATE_BOUND`
/// used by the adaptive search in `search.rs`.
const MATE_BOUND: i32 = Q_MATE - 100;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TTEntry {
    pub key: u64,
    pub depth: u8,
    pub bound: Bound,
    pub value: i32,
    pub best: Option<Move>,
}

/// Shift a mate score so it stays correct across plies: "mate in N from the
/// stored node" is stored, un-shifted back on probe. Non-mate passthrough.
pub fn adjust_store(v: i32, ply: u32) -> i32 {
    if v >= MATE_BOUND {
        v + ply as i32
    } else if v <= -MATE_BOUND {
        v - ply as i32
    } else {
        v
    }
}

pub fn adjust_probe(v: i32, ply: u32) -> i32 {
    if v >= MATE_BOUND {
        v - ply as i32
    } else if v <= -MATE_BOUND {
        v + ply as i32
    } else {
        v
    }
}

pub struct TranspositionTable {
    slots: Vec<Option<TTEntry>>,
    mask: usize,
    hits: Cell<u64>,
    stores: Cell<u64>,
}

impl TranspositionTable {
    /// Fixed-size table holding roughly `mega_bytes` MB.
    pub fn new(mega_bytes: usize) -> Self {
        let bytes = mega_bytes.max(1) << 20;
        let want = (bytes / std::mem::size_of::<TTEntry>()).max(1024);
        let slots = want.next_power_of_two() >> usize::from(!want.is_power_of_two());
        let slots = slots.max(1024);
        Self {
            slots: vec![None; slots],
            mask: slots - 1,
            hits: Cell::new(0),
            stores: Cell::new(0),
        }
    }

    pub fn with_default_size() -> Self {
        Self::new(DEFAULT_TT_MB)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn size_bytes(&self) -> usize {
        self.slots.len() * std::mem::size_of::<TTEntry>()
    }

    pub fn clear(&mut self) {
        self.slots.fill(None);
    }

    pub fn hit_rate(&self) -> (u64, u64) {
        (self.hits.get(), self.stores.get())
    }

    #[inline]
    fn index(&self, key: u64) -> usize {
        // Multiplicative hash then mask (power-of-two slot count).
        (key.wrapping_mul(0x9E3779B97F4A7C15) as usize) & self.mask
    }

    /// Full-key-match probe. Returns the entry (caller checks depth/bound).
    pub fn probe(&self, key: u64) -> Option<TTEntry> {
        match self.slots[self.index(key)] {
            Some(e) if e.key == key => {
                self.hits.set(self.hits.get() + 1);
                Some(e)
            }
            _ => None,
        }
    }

    /// Depth-preferred replacement: empty slot, same-key refresh (newest
    /// best-move wins), or `depth >=` stored depth.
    pub fn store(&mut self, key: u64, depth: u32, bound: Bound, value: i32, best: Option<Move>) {
        let i = self.index(key);
        let replace = match self.slots[i] {
            None => true,
            Some(old) => old.key == key || depth >= old.depth as u32,
        };
        if replace {
            self.slots[i] = Some(TTEntry {
                key,
                depth: depth.min(255) as u8,
                bound,
                value,
                best,
            });
            self.stores.set(self.stores.get() + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_chess::{Square, Piece};

    fn mv() -> Move {
        Move {
            from: Square::E2,
            to: Square::E4,
            promotion: None,
        }
    }

    fn promo_mv() -> Move {
        Move {
            from: Square::E7,
            to: Square::E8,
            promotion: Some(Piece::Queen),
        }
    }

    #[test]
    fn default_size_is_16mb_pow2() {
        let tt = TranspositionTable::with_default_size();
        assert_eq!(DEFAULT_TT_MB, 16);
        assert!(tt.len().is_power_of_two());
        // Within one slot of the 16 MB budget (floor to power of two).
        assert!(tt.size_bytes() <= 16 << 20);
        assert!(tt.size_bytes() > (16 << 20) / 2);
    }

    #[test]
    fn store_probe_roundtrip() {
        let mut tt = TranspositionTable::new(1);
        assert_eq!(tt.probe(0x1234), None);
        tt.store(0x1234, 4, Bound::Exact, 62, Some(mv()));
        let e = tt.probe(0x1234).expect("stored entry must hit");
        assert_eq!((e.depth, e.bound, e.value, e.best), (4, Bound::Exact, 62, Some(mv())));
        // Wrong key (same slot possibly) must NOT hit.
        assert_eq!(tt.probe(0x5678), None);
    }

    #[test]
    fn mate_adjust_roundtrip() {
        // Mate-in-3-ish score stored at ply 5 probes back to the same value
        // at ply 5, and shifts correctly at other plies.
        let mate = Q_MATE - 6;
        let stored = adjust_store(mate, 5);
        assert_eq!(adjust_probe(stored, 5), mate);
        assert_eq!(adjust_probe(stored, 2), mate + 3);
        let mated = -(Q_MATE - 10);
        let stored = adjust_store(mated, 4);
        assert_eq!(adjust_probe(stored, 4), mated);
        // Non-mate values pass through untouched either way.
        assert_eq!(adjust_store(62, 9), 62);
        assert_eq!(adjust_probe(-130, 9), -130);
        // Promo best-move survives the roundtrip too.
        let mut tt = TranspositionTable::new(1);
        tt.store(99, 2, Bound::Lower, adjust_store(mate, 1), Some(promo_mv()));
        let e = tt.probe(99).unwrap();
        assert_eq!(adjust_probe(e.value, 1), mate);
        assert_eq!(e.best, Some(promo_mv()));
    }

    #[test]
    fn depth_preferred_replacement() {
        let mut tt = TranspositionTable::new(1);
        // Find two keys colliding into the same slot.
        let mut colliding = None;
        let mut seen = std::collections::HashMap::new();
        for key in 1u64..100_000 {
            let i = tt.index(key);
            if let Some(&first) = seen.get(&i) {
                if first != key {
                    colliding = Some((first, key));
                    break;
                }
            } else {
                seen.insert(i, key);
            }
        }
        let (k1, k2) = colliding.expect("1MB table must have a collision early");
        // Deep entry survives a shallower colliding store ...
        tt.store(k1, 6, Bound::Exact, 10, Some(mv()));
        tt.store(k2, 2, Bound::Exact, 20, None);
        assert_eq!(tt.probe(k1).unwrap().value, 10);
        // ... but a deeper colliding store replaces it.
        tt.store(k2, 8, Bound::Lower, 30, None);
        assert_eq!(tt.probe(k2).unwrap().value, 30);
        assert_eq!(tt.probe(k1), None);
        // Same-key refresh always wins (newest best-move).
        tt.store(k2, 1, Bound::Upper, 40, Some(mv()));
        let e = tt.probe(k2).unwrap();
        assert_eq!((e.value, e.best), (40, Some(mv())));
    }
}
