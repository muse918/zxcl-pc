//! Everything that does not depend on V0: queue tables, merged fields, forward
//! reachability and the option structures of the last five layers.
//!
//! With h = 10 - k <= 5 placements left, all pieces still to be placed are
//! visible and the last tail piece is not among them. A layer-k value depends on
//! the field only through which piece types can stay in hold at the end, and on
//! the order in which that choice has to be made between the reveals. With one
//! placement left this is a set of piece types. With h left it is a set of
//! structures with h - 1 left, of which only the undominated ones matter.
use super::antichain::{Level, Memo, Order};
use super::fields::Fields;
use super::queue::*;
use rayon::prelude::*;
use std::collections::HashMap;

/// Fields per task.
pub const BLOCK: usize = 1 << 11;
/// Pairs with one tail piece.
pub const KEYS: usize = PAIRS * 7;
/// A set of tail pieces for every pair.
pub type Set = [u8; 32];
/// A set of (pair, two tail pieces).
type Wide = [u64; 22];

struct Lists<T> {
    start: Vec<u32>,
    data: Vec<T>,
}
impl<T> Lists<T> {
    fn new() -> Self {
        Self {
            start: vec![0],
            data: Vec::new(),
        }
    }
    fn close(&mut self) {
        self.start
            .push(u32::try_from(self.data.len()).expect("too many rows"));
    }
    #[inline(always)]
    fn of(&self, i: usize) -> &[T] {
        &self.data[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

/// Reachable queue groups of one layer. The multiset of placed pieces decides
/// which groups are possible, so a field needs the union over the multisets
/// that can build it. Only few different unions occur.
pub struct Reach {
    /// field -> entry of `sets`
    pub of: Vec<u32>,
    /// Distinct sets of multisets.
    sets: Vec<Vec<u16>>,
    /// multiset -> set of groups, `Queue::words` words
    groups: Vec<Vec<u64>>,
}

/// Layer-5 structures of a block of fields. The row of a field has, for each key
/// pair * 7 + c3 in ascending order, key | reveals << 8 and then one structure
/// for each reveal c4, see `Five::id`.
pub struct Five {
    pub start: Vec<u32>,
    pub data: Vec<u16>,
}
/// Structures from here on take two words.
const LONG: u32 = 0xC000;
impl Five {
    #[inline(always)]
    pub fn id<'a>(data: &mut impl Iterator<Item = &'a u16>) -> u32 {
        let mut word = || u32::from(*data.next().expect("complete row"));
        match word() {
            a if a < LONG => a,
            a => (a - LONG) << 16 | word(),
        }
    }
    fn push(&mut self, id: u32) {
        assert!(id < (0x1_0000 - LONG) << 16, "too many structures");
        if id >= LONG {
            self.data.push((LONG + (id >> 16)) as u16);
        }
        self.data.push(id as u16);
    }
}

pub struct Plan {
    pub queue: Queue,
    pub fields: Fields,
    /// Structures with 2, 3, 4 and 5 placements left. The elements of the first
    /// level are sets of pieces. The last level grows with `structures`.
    pub levels: [Level; 4],
    /// Domination among the structures with four placements left.
    order: Order,
    /// [c1 * 7 + c2] layer-6 rows for a pair {other, c1} and tail c2, c3, c4:
    /// (other * 49 + c3 * 7 + c4) << 16 | structure
    six: Vec<Lists<u32>>,
    pub reach: Vec<Reach>,
    /// [layer-5 multiset][c1 * 7 + c2] wanted pair * 49 + c3 * 7 + c4
    wide: Vec<[Wide; 49]>,
    /// [layer - 3][multiset][bag size - 1][window] wanted (pair, x), with x the
    /// first free tail piece, see `sweep`
    wants: [Vec<[[Set; 49]; 7]>; 3],
}

impl Plan {
    pub fn new(fields: Fields) -> Self {
        let queue = Queue::new();
        let q = &queue;
        let reach = reach(q, &fields);
        let (levels, order, rows) = late(q, &fields);
        let six = (0..49)
            .into_par_iter()
            .map(|w| {
                let mut out = Lists::new();
                for field in 0..rows.start.len() - 1 {
                    for &(key, id) in rows.of(field) {
                        let key = key as usize;
                        if key / 49 % 7 != w % 7 {
                            continue;
                        }
                        let mut choices = q.placements(key / 343);
                        if let Some((other, _)) = choices.find(|c| c.1 as usize == w / 7) {
                            let key = u32::from(other) * 49 + (key % 49) as u32;
                            out.data.push(key << 16 | u32::from(id));
                        }
                    }
                    out.close();
                }
                out
            })
            .collect();
        let groups = |set: &[u64], f: &mut dyn FnMut(usize, &Group)| {
            for w in 0..343 {
                each(&set[q.words[w]..q.words[w + 1]], |g| f(w, &q.groups[w][g]));
            }
        };
        let wide = reach[5]
            .groups
            .par_iter()
            .map(|set| {
                let mut out = [[0; 22]; 49];
                groups(set, &mut |w, g| {
                    let i = g.pair as usize * 49 + w % 49;
                    out[g.s1 as usize * 7 + w / 49][i / 64] |= 1 << (i % 64);
                });
                out
            })
            .collect();
        let wants = std::array::from_fn(|i| {
            let list = reach[i + 3].groups.par_iter();
            list.map(|set| {
                let mut out = [[[0; 32]; 49]; 7];
                groups(set, &mut |w, g| {
                    let (window, x) = match i + 3 {
                        5 => (g.s1 as usize * 7 + w / 49, w / 7 % 7),
                        4 => (w / 7, g.s1 as usize),
                        _ => (w % 49, g.s1 as usize),
                    };
                    out[g.width as usize - 1][window][g.pair as usize] |= 1 << x;
                });
                out
            })
            .collect()
        });
        Self {
            queue,
            fields,
            levels,
            order,
            six,
            reach,
            wide,
            wants,
        }
    }

    /// Groups of a layer that are wanted in a window with `n` pieces in the bag,
    /// by entry of `Reach::sets`.
    pub fn wanted(
        &self,
        layer: usize,
        window: usize,
        n: usize,
    ) -> impl IndexedParallelIterator<Item = Set> + '_ {
        let sets = self.reach[layer].sets.par_iter().with_min_len(1024);
        sets.map(move |set| {
            let mut out = [0; 32];
            for &m in set {
                let src = &self.wants[layer - 3][m as usize][n - 1][window];
                out.iter_mut().zip(src).for_each(|(o, s)| *o |= s);
            }
            out
        })
    }

    /// Layer-5 structures of a window, for all bags.
    pub fn structures(&self, window: usize) -> Vec<Five> {
        let (q, down, reach) = (&self.queue, &self.fields.down[5], &self.reach[5]);
        let six = &self.six[window];
        let sets = reach.sets.par_iter().with_min_len(1024);
        let wanted: Vec<Wide> = sets
            .map(|set| {
                let mut out = [0; 22];
                for &m in set {
                    let src = &self.wide[m as usize][window];
                    out.iter_mut().zip(src).for_each(|(o, s)| *o |= s);
                }
                out
            })
            .collect();
        let n = down.len();
        let blocks = (0..n.div_ceil(BLOCK)).into_par_iter();
        blocks
            .map_init(
                || Cells::new(KEYS * 7),
                |cells, b| {
                    let mut out = Five {
                        start: vec![0],
                        data: Vec::new(),
                    };
                    for field in b * BLOCK..n.min((b + 1) * BLOCK) {
                        let want = &wanted[reach.of[field] as usize];
                        for p in 0..7 {
                            for &t in down.of(field, p) {
                                for &e in six.of(t as usize) {
                                    let (key, id) = ((e >> 16) as usize, e & 0xFFFF);
                                    let i = q.pair[p][key / 49] as usize * 49 + key % 49;
                                    if want[i / 64] >> (i % 64) & 1 != 0 {
                                        cells.add(&self.levels[3], &self.order, i, id);
                                    }
                                }
                            }
                        }
                        let (mut last, mut head) = (usize::MAX, 0);
                        cells.take(|i, id| {
                            if i / 7 != last {
                                last = i / 7;
                                head = out.data.len();
                                out.data.push(last as u16);
                            }
                            out.data[head] |= 256 << (i % 7);
                            out.push(id);
                        });
                        out.start.push(out.data.len() as u32);
                    }
                    out.data.shrink_to_fit();
                    out
                },
            )
            .collect()
    }
}

/// Structures of one field while its children are joined.
struct Cells {
    memo: Memo,
    ids: Vec<u32>,
    used: Vec<u64>,
}
impl Cells {
    fn new(n: usize) -> Self {
        Self {
            memo: Memo::new(),
            ids: vec![0; n],
            used: vec![0; n.div_ceil(64)],
        }
    }
    #[inline(always)]
    fn add(&mut self, level: &Level, order: &Order, i: usize, element: u32) {
        self.ids[i] = self.memo.join(level, order, self.ids[i], element);
        self.used[i / 64] |= 1 << (i % 64);
    }
    /// Pass on all structures in ascending order and clear them.
    #[inline(always)]
    fn take(&mut self, mut f: impl FnMut(usize, u32)) {
        for (i, w) in self.used.iter_mut().enumerate() {
            let mut w = std::mem::take(w);
            while w != 0 {
                let at = i * 64 + w.trailing_zeros() as usize;
                w &= w - 1;
                f(at, std::mem::take(&mut self.ids[at]));
            }
        }
    }
}

/// Structures of layers 9 to 6. Rows are sorted by the key
/// pair * 7^(h - 1) + t0.. of the visible pieces.
fn late(q: &Queue, f: &Fields) -> ([Level; 4], Order, Lists<(u16, u16)>) {
    let mut rows = Lists::new();
    for &mask in &f.four {
        for pair in 0..PAIRS {
            let left = q.placements(pair).filter(|c| mask >> c.0 & 1 != 0);
            let left = left.fold(0u16, |m, (_, o)| m | 1 << o);
            if left != 0 {
                rows.data.push((pair as u16, left));
            }
        }
        rows.close();
    }
    let mut order = Order::of_pieces();
    let levels = std::array::from_fn(|_| Level::new());
    for h in 2..=4 {
        // Visible pieces beyond t0.
        let rest = 7usize.pow(h as u32 - 2);
        let (down, level) = (&f.down[10 - h], &levels[h - 2]);
        let n = down.len();
        let blocks = (0..n.div_ceil(BLOCK)).into_par_iter();
        let parts: Vec<Lists<(u16, u16)>> = blocks
            .map_init(
                || Cells::new(PAIRS * 7 * rest),
                |cells, b| {
                    let mut out = Lists::new();
                    for field in b * BLOCK..n.min((b + 1) * BLOCK) {
                        for p in 0..7 {
                            for &(key, id) in
                                down.of(field, p).iter().flat_map(|&t| rows.of(t as usize))
                            {
                                // The child has the piece left over and t0 as its pair.
                                let key = key as usize;
                                for (t0, o) in q.placements(key / rest) {
                                    let pair = q.pair[p][o as usize] as usize;
                                    let i = (pair * 7 + t0 as usize) * rest + key % rest;
                                    cells.add(level, &order, i, u32::from(id));
                                }
                            }
                        }
                        cells.take(|i, id| {
                            let id = u16::try_from(id).expect("too many structures");
                            out.data.push((i as u16, id));
                        });
                        out.close();
                    }
                    out
                },
            )
            .collect();
        let mut next = Lists::new();
        for part in parts {
            let base = next.data.len() as u32;
            next.start.extend(part.start[1..].iter().map(|s| s + base));
            next.data.extend(part.data);
        }
        u32::try_from(next.data.len()).expect("too many rows");
        order = Order::of_level(level, &order);
        rows = next;
    }
    (levels, order, rows)
}

/// Layers 0 to 5. Layer 0 has every queue state in place of the groups.
fn reach(q: &Queue, f: &Fields) -> Vec<Reach> {
    let mut root = vec![0u64; q.words[343]];
    for w in 0..343 {
        for g in 0..q.groups[w].len() {
            root[q.words[w] + g / 64] |= 1 << (g % 64);
        }
    }
    let mut out = vec![Reach {
        of: vec![0],
        sets: vec![vec![0]],
        groups: vec![root],
    }];
    let mut multisets = vec![[0u8; 7]];
    for k in 0..5 {
        let last = &out[k];
        // [multiset][piece] -> multiset with one more piece
        let mut ids = HashMap::<[u8; 7], u16>::new();
        let mut larger = Vec::new();
        let add: Vec<[u16; 7]> = multisets
            .iter()
            .map(|m| {
                std::array::from_fn(|p| {
                    let mut m = *m;
                    m[p] += 1;
                    *ids.entry(m).or_insert_with(|| {
                        larger.push(m);
                        larger.len() as u16 - 1
                    })
                })
            })
            .collect();
        multisets = larger;
        let count = multisets.len();
        let groups = (0..count)
            .into_par_iter()
            .map(|to| {
                let mut set = vec![0u64; q.words[343]];
                for (from, add) in last.groups.iter().zip(&add) {
                    let Some(p) = add.iter().position(|&t| t as usize == to) else {
                        continue;
                    };
                    for w in 0..343 {
                        each(&from[q.words[w]..q.words[w + 1]], |g| {
                            let (a, b) = q.children[w][g];
                            for &(placed, to, at) in &q.child[a as usize..b as usize] {
                                if placed as usize == p {
                                    set[q.words[to as usize] + at as usize / 64] |= 1 << (at % 64);
                                }
                            }
                        });
                    }
                }
                set
            })
            .collect();
        // The sets of a layer after one more piece, by [set][piece].
        let words = count.div_ceil(64);
        let mut moved = vec![0u64; last.sets.len() * 7 * words];
        for (set, moved) in last.sets.iter().zip(moved.chunks_mut(7 * words)) {
            for (p, t) in set.iter().flat_map(|&m| add[m as usize].iter().enumerate()) {
                moved[p * words + *t as usize / 64] |= 1 << (t % 64);
            }
        }
        let mut sets = vec![0u64; f.down[k + 1].len() * words];
        for field in 0..f.down[k].len() {
            for p in 0..7 {
                let from = &moved[(last.of[field] as usize * 7 + p) * words..][..words];
                for &t in f.down[k].of(field, p) {
                    let to = &mut sets[t as usize * words..][..words];
                    to.iter_mut().zip(from).for_each(|(t, f)| *t |= f);
                }
            }
        }
        let mut ids = HashMap::<&[u64], u32>::new();
        let mut distinct = Vec::new();
        let of = sets
            .chunks(words)
            .map(|set| {
                *ids.entry(set).or_insert_with(|| {
                    let mut list = Vec::new();
                    each(set, |m| list.push(m as u16));
                    distinct.push(list);
                    distinct.len() as u32 - 1
                })
            })
            .collect();
        out.push(Reach {
            of,
            sets: distinct,
            groups,
        });
    }
    out
}
