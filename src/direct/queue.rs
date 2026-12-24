//! Queue-side tables shared by every field.
//!
//! K7 = pair * 7^5 + t0..t4 (t0 most significant) names a queue state together
//! with its bag. K5 = pair * 7^4 + s1..s4 names a group together with the bag
//! before the reveal. A window fixes the tail pieces s2, s3, s4 of a group.
pub const PAIRS: usize = 28;
pub const K5S: usize = PAIRS * 2401;
const STATES: usize = 817_740;

/// One queue group inside its window.
#[derive(Clone, Copy)]
pub struct Group {
    pub pair: u8,
    pub s1: u8,
    /// Pieces in the bag before the reveal, and their number.
    pub bag: u8,
    pub width: u8,
}
/// (placed piece, window, position) of a child group.
type Child = (u8, u16, u16);

pub struct Queue {
    /// window s2 * 49 + s3 * 7 + s4 -> groups by (pair, s1, bag)
    pub groups: Vec<Vec<Group>>,
    /// First 64-bit word of each window in a set of groups.
    pub words: Vec<usize>,
    /// By window and group: range of its children.
    pub children: Vec<Vec<(u32, u32)>>,
    pub child: Vec<Child>,
    /// Unordered pair of two pieces, and its pieces in ascending order.
    pub pair: [[u8; 7]; 7],
    pub pieces: [(u8, u8); PAIRS],
    /// qid -> (K7, bag)
    pub states: Vec<(u32, u8)>,
    /// Probability of each state among those with as many bag pieces, for random
    /// reveals and a uniform hold.
    pub weight: Vec<f64>,
    /// K5 -> range in `bags`
    plan: Vec<(u32, u32)>,
    /// Possible bags before the reveal.
    pub bags: Vec<u8>,
}

/// Bag after a reveal. An empty bag is refilled.
#[inline(always)]
pub fn after(bag: u8, reveal: u8) -> u8 {
    match bag & !(1 << reveal) {
        0 => 127,
        b => b,
    }
}

/// Bag size before the reveal of a layer-k group, k >= 1, for boundary states
/// with `start` pieces in the bag. Every placement reveals one piece.
pub fn bag_size(start: usize, k: usize) -> usize {
    (start + 14 - k) % 7 + 1
}

/// Sequences of six pieces: `prefix` ones from the end of a bag, then the ones
/// that are already missing in the current bag.
fn sequences(
    q: &mut [u8; 6],
    i: usize,
    prefix: usize,
    used: u8,
    rest: u8,
    f: &mut dyn FnMut(&[u8; 6]),
) {
    if i == 6 {
        return f(q);
    }
    let free = if i < prefix { 127 & !used } else { rest };
    for p in (0..7u8).filter(|p| free >> p & 1 != 0) {
        q[i] = p;
        if i < prefix {
            sequences(q, i + 1, prefix, used | 1 << p, rest, f);
        } else {
            sequences(q, i + 1, prefix, used, rest & !(1 << p), f);
        }
    }
}

impl Queue {
    pub fn new() -> Self {
        let mut pair = [[0u8; 7]; 7];
        let mut pieces = [(0u8, 0u8); PAIRS];
        let mut n = 0;
        for a in 0..7 {
            for b in a..7 {
                pair[a][b] = n;
                pair[b][a] = n;
                pieces[n as usize] = (a as u8, b as u8);
                n += 1;
            }
        }
        let (states, weight) = Self::states(&pair);
        let mut sets = vec![0u128; K5S];
        for &(k7, bag) in &states {
            let r = 1 << (k7 % 7);
            let before = if bag == 127 { r } else { bag | r };
            sets[k7 as usize / 7] |= 1 << before;
        }
        let (mut plan, mut bags) = (Vec::with_capacity(K5S), Vec::new());
        for set in sets {
            let from = bags.len() as u32;
            bags.extend((1..128u8).filter(|b| set >> b & 1 != 0));
            plan.push((from, bags.len() as u32));
        }
        let mut place = vec![0u16; bags.len()];
        let mut groups = Vec::with_capacity(343);
        let mut words = vec![0];
        for w in 0..343 {
            let mut list = Vec::new();
            for j in 0..PAIRS * 7 {
                let (a, b) = plan[j * 343 + w];
                for i in a as usize..b as usize {
                    place[i] = list.len() as u16;
                    list.push(Group {
                        pair: (j / 7) as u8,
                        s1: (j % 7) as u8,
                        bag: bags[i],
                        width: bags[i].count_ones() as u8,
                    });
                }
            }
            words.push(words[w] + list.len().div_ceil(64));
            groups.push(list);
        }
        let mut q = Self {
            groups,
            words,
            children: Vec::with_capacity(343),
            child: Vec::new(),
            pair,
            pieces,
            states,
            weight,
            plan,
            bags,
        };
        for w in 0..343 {
            let mut ranges = Vec::with_capacity(q.groups[w].len());
            for g in &q.groups[w] {
                let from = q.child.len() as u32;
                for r in (0..7u8).filter(|r| g.bag >> r & 1 != 0) {
                    let to = w % 49 * 7 + r as usize;
                    for (p, o) in q.placements(g.pair as usize) {
                        let pair = q.pair[o as usize][g.s1 as usize] as usize;
                        let k5 = (pair * 7 + w / 49) * 343 + to;
                        let at = place[q.line(k5, after(g.bag, r))];
                        q.child.push((p, to as u16, at));
                    }
                }
                ranges.push((from, q.child.len() as u32));
            }
            q.children.push(ranges);
        }
        q
    }

    /// Queue states in the order of `QStateIndex`, with their weights.
    fn states(pair: &[[u8; 7]; 7]) -> (Vec<(u32, u8)>, Vec<f64>) {
        // avail | tail << 5 | bag << 20, with the first tail piece lowest.
        let mut keys: Vec<(u32, u32, u8)> = Vec::new();
        for bag in 1u8..128 {
            let prefix = bag.count_ones() as usize - 1;
            sequences(&mut [0; 6], 0, prefix, 0, 127 & !bag, &mut |q| {
                let tail = q[1..].iter().rev().fold(0, |t, &p| t * 7 + u32::from(p));
                let k7 = q[1..].iter().fold(0, |t, &p| t * 7 + u32::from(p));
                for hold in pair {
                    let a = u32::from(hold[q[0] as usize]);
                    keys.push((a | tail << 5 | u32::from(bag) << 20, a * 16807 + k7, bag));
                }
            });
        }
        keys.sort_unstable();
        // Every sequence of a bag size is equally likely.
        let mut weight = Vec::with_capacity(STATES);
        let mut sizes = [0f64; 8];
        for same in keys.chunk_by(|a, b| a == b) {
            weight.push(same.len() as f64);
            sizes[same[0].2.count_ones() as usize] += same.len() as f64;
        }
        keys.dedup();
        assert_eq!(keys.len(), STATES);
        let states: Vec<_> = keys.iter().map(|k| (k.1, k.2)).collect();
        for (w, s) in weight.iter_mut().zip(&states) {
            *w /= sizes[s.1.count_ones() as usize];
        }
        (states, weight)
    }

    /// (placed, left) for both choices of a pair, once for equal pieces.
    #[inline(always)]
    pub fn placements(&self, pair: usize) -> impl Iterator<Item = (u8, u8)> {
        let (a, b) = self.pieces[pair];
        [(a, b), (b, a)]
            .into_iter()
            .take(if a == b { 1 } else { 2 })
    }

    /// Range of the bags of a K5 in `bags`.
    pub fn lines(&self, k5: usize) -> std::ops::Range<usize> {
        let (a, b) = self.plan[k5];
        a as usize..b as usize
    }

    /// Number of a group among all pairs (K5, bag).
    pub fn line(&self, k5: usize, bag: u8) -> usize {
        self.lines(k5)
            .find(|&i| self.bags[i] == bag)
            .expect("closed under transitions")
    }
}

/// Call `f` for every member of a bit set.
#[inline(always)]
pub fn each(set: &[u64], mut f: impl FnMut(usize)) {
    for (i, &w) in set.iter().enumerate() {
        let mut w = w;
        while w != 0 {
            f(i * 64 + w.trailing_zeros() as usize);
            w &= w - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qstate::{decode_avail_pair, decode_tail5, enumerate_qstates};
    use crate::state::enumerate_states;

    #[test]
    fn matches_the_state_index() {
        let q = Queue::new();
        let index = enumerate_qstates(&enumerate_states());
        assert_eq!(index.states.len(), q.states.len());
        for (s, &(k7, bag)) in index.states.iter().zip(&q.states) {
            let tail = decode_tail5(s.tail5);
            let k7_of = tail
                .iter()
                .fold(u32::from(s.avail), |k, &p| k * 7 + u32::from(p));
            assert_eq!((k7_of, s.bag_mask), (k7, bag));
            assert_eq!(decode_avail_pair(s.avail), q.pieces[s.avail as usize]);
        }
        for size in 1..8 {
            let of = |s: &(u32, u8)| s.1.count_ones() == size;
            let sum: f64 = q
                .states
                .iter()
                .zip(&q.weight)
                .filter(|s| of(s.0))
                .map(|s| s.1)
                .sum();
            assert!((sum - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn one_bag_size_per_layer() {
        for start in 1..8 {
            let mut size = start;
            for k in 1..10 {
                assert_eq!(bag_size(start, k), size);
                size = if size == 1 { 7 } else { size - 1 };
            }
        }
    }
}
