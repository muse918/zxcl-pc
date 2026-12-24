//! Option structures of the last four layers.
//!
//! With h <= 5 placements left in a section, all pieces that will still be placed are
//! visible before the reveal. A field and these pieces then matter only through a
//! structure. At level 1 it is the set of pieces that can be left over, at level h the
//! set of level h - 1 structures that one placement can lead to. A structure is dominated
//! by another one if each of its members is dominated by some member of the other.
//! Dominated members never change a maximum and are dropped.
//!
//! Few distinct structures remain, 7, 31, 254 and 4451 for layers 9 to 6 of the public
//! graph. The value of every structure and rest of the queue is computed once from the
//! terminal vector, in the same order of operations as in a sweep.
use crate::graph::{FieldGraph, FieldId, EMPTY_FIELD_ID, PIECE_COUNT};
use crate::groups::Groups;
use crate::qstate::{
    after_reveal_forward, decode_avail_pair, decode_tail5, encode_avail_pair, reverse_bag,
    QStateIndex,
};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub(super) const PAIRS: usize = 28;
/// Class of a field that cannot complete a section.
pub(super) const DEAD: u32 = u32::MAX;
/// No child for this reveal.
pub(super) const NO_REST: u16 = u16::MAX;

/// Classes that each placed piece can lead to.
type Kids = [Vec<u32>; PIECE_COUNT];

#[derive(Default, Clone, Copy)]
struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 29
    }
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(word));
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
}

type Map<K, V> = HashMap<K, V, BuildHasherDefault<Mix>>;

/// Queue of a group: pair, t0..t3 and the bag before the reveal.
#[derive(Clone, Copy, Default)]
pub(super) struct Key {
    pub pair: u8,
    pub tail: [u8; 4],
    pub bag: u8,
}

pub(super) fn keys(index: &QStateIndex, groups: &Groups) -> Result<Vec<Key>> {
    let mut keys = vec![Key::default(); groups.len()];
    for (s, &g) in index.states.iter().zip(&groups.by_qid) {
        let [a, b, c, d, reveal] = decode_tail5(s.tail5);
        keys[g as usize] = Key {
            pair: s.avail,
            tail: [a, b, c, d],
            bag: reverse_bag(s.bag_mask, reveal).context("invalid reveal")?,
        };
    }
    Ok(keys)
}

/// What level h cannot place: (t_{h-1}, .., t3, bag), numbered in group order.
pub(super) struct Rests {
    /// Rest of every group.
    pub of: Vec<u16>,
    /// Bag of every rest, and the rest one level down after each reveal.
    pub bags: Vec<u8>,
    pub child: Vec<[u16; 7]>,
}

impl Rests {
    pub fn new(keys: &[Key], h: usize, lower: Option<&Rests>) -> Result<Self> {
        let inner = |k: &Key, h: usize| (k.tail[h - 1..].to_vec(), k.bag);
        let mut below = Map::default();
        if let Some(lower) = lower {
            for (k, &id) in keys.iter().zip(&lower.of) {
                below.insert(inner(k, h - 1), id);
            }
        }
        let mut ids = Map::default();
        let (mut of, mut bags, mut child) = (Vec::new(), Vec::new(), Vec::new());
        for k in keys {
            let next = ids.len() as u16;
            let id = *ids.entry(inner(k, h)).or_insert(next);
            of.push(id);
            if id < next {
                continue;
            }
            bags.push(k.bag);
            let mut row = [NO_REST; 7];
            for r in (0..7).filter(|r| k.bag >> r & 1 != 0 && lower.is_some()) {
                let (mut tail, _) = inner(k, h);
                tail.push(r);
                let key = (tail, after_reveal_forward(k.bag, r));
                row[r as usize] = *below.get(&key).context("missing rest")?;
            }
            child.push(row);
        }
        Ok(Self { of, bags, child })
    }

    /// Sum over the reveals, in ascending order, of the best member of every set.
    pub fn sums(&self, sets: &[Box<[u16]>], lower: &Level) -> Vec<f32> {
        let mut out = vec![0f32; self.bags.len() * sets.len()];
        for (out, child) in out.chunks_mut(sets.len()).zip(&self.child) {
            for &c in child.iter().filter(|&&c| c != NO_REST) {
                let row = lower.row(c);
                for (sum, set) in out.iter_mut().zip(sets) {
                    *sum += set.iter().fold(0f32, |a, &i| a.max(row[usize::from(i)]));
                }
            }
        }
        out
    }

    /// Discounted expectation from the sums.
    fn scale(&self, mut sums: Vec<f32>, gamma: f32) -> Vec<f32> {
        let width = sums.len() / self.bags.len();
        for (sums, bag) in sums.chunks_mut(width).zip(&self.bags) {
            for v in sums {
                *v = (gamma * *v) / bag.count_ones() as f32;
            }
        }
        sums
    }
}

/// Structures of all field classes of layer 10 - h.
#[derive(Default)]
pub(super) struct Level {
    /// Per class: sorted prefix slots, (t0 + 7 t1 + ..) * 28 + pair over the h - 1 tail
    /// pieces that can be placed, with their structures.
    start: Vec<u32>,
    slot: Vec<u16>,
    id: Vec<u16>,
    /// Members of every structure. Structure 0 is empty.
    pub sets: Vec<Box<[u16]>>,
    /// Bit b of row a tells that b is at least as good as a. Rows of `words` words.
    pub words: usize,
    pub below: Vec<u32>,
    /// Value before the reveal per (rest, structure).
    pub values: Vec<f32>,
}

impl Level {
    #[inline(always)]
    pub fn below(&self, a: u32, b: u32) -> bool {
        self.below[a as usize * self.words + b as usize / 32] >> (b % 32) & 1 != 0
    }

    /// Slots and structures of a class.
    #[inline(always)]
    pub fn of(&self, class: u32) -> (&[u16], &[u16]) {
        let c = class as usize;
        let range = self.start[c] as usize..self.start[c + 1] as usize;
        (&self.slot[range.clone()], &self.id[range])
    }

    fn row(&self, rest: u16) -> &[f32] {
        &self.values[usize::from(rest) * self.sets.len()..][..self.sets.len()]
    }
}

/// Class of every field of layers 6 to 9, and the levels of these layers from last to
/// first. `rests` starts with level 1.
pub(super) fn build(
    graph: &FieldGraph,
    keys: &[Key],
    rests: &[Rests],
    terminal: &[f32],
    gamma: f32,
) -> (Vec<u32>, Vec<Level>) {
    let (class, kids) = classes(graph);
    let mut levels: Vec<Level> = Vec::new();
    for (kids, rests) in kids.iter().zip(rests) {
        let mut level = level(kids, levels.last());
        let sums = match levels.last() {
            None => first_sums(&level, rests, keys, terminal),
            Some(lower) => rests.sums(&level.sets, lower),
        };
        level.values = rests.scale(sums, gamma);
        levels.push(level);
    }
    (class, levels)
}

/// Level 1. A completed section leaves one piece o, and the next one starts with {o, t0}.
fn first_sums(level: &Level, rests: &Rests, keys: &[Key], terminal: &[f32]) -> Vec<f32> {
    let mut find = Map::default();
    for (k, &v) in keys.iter().zip(terminal) {
        find.insert((k.pair, u32::from_le_bytes(k.tail), k.bag), v);
    }
    let width = level.sets.len();
    let mut known = vec![false; rests.bags.len()];
    let mut out = vec![0f32; rests.bags.len() * width];
    for (k, &rest) in keys.iter().zip(&rests.of) {
        let rest = usize::from(rest);
        if std::mem::replace(&mut known[rest], true) {
            continue;
        }
        let [t0, a, b, c] = k.tail;
        for r in (0..7).filter(|r| k.bag >> r & 1 != 0) {
            let tail = u32::from_le_bytes([a, b, c, r]);
            let bag = after_reveal_forward(k.bag, r);
            // A piece that cannot be in hold here is never looked up.
            let value: [f32; 7] = std::array::from_fn(|o| {
                let key = (encode_avail_pair(o as u8, t0), tail, bag);
                find.get(&key).copied().unwrap_or(0.0)
            });
            for (sum, set) in out[rest * width..].iter_mut().zip(&level.sets) {
                let pieces = set.first().copied().unwrap_or(0);
                let left = (0..7).filter(|o| pieces >> o & 1 != 0);
                *sum += left.fold(0f32, |a, o| a.max(value[o]));
            }
        }
    }
    out
}

/// Classes of the fields of layers 6 to 9, and the children of every class for layers 9
/// down to 6. Fields whose placements lead to the same sets of classes have the same
/// values.
fn classes(graph: &FieldGraph) -> (Vec<u32>, Vec<Vec<Kids>>) {
    let mut fields = vec![Vec::new(); 11];
    for (f, h) in graph.hashes.iter().enumerate() {
        // Four cells per piece. Anything else is not a field of a section.
        if h.count_ones() % 4 == 0 && h.count_ones() <= 40 {
            fields[h.count_ones() as usize / 4].push(f as FieldId);
        }
    }
    let mut of = vec![DEAD; graph.hashes.len()];
    of[EMPTY_FIELD_ID as usize] = 0;
    let mut out = Vec::new();
    for k in (6..10).rev() {
        let mut kids: Vec<Kids> = Vec::new();
        let mut known = Map::default();
        for &f in &fields[k] {
            let lists: Kids = std::array::from_fn(|p| {
                let targets = graph.edges(f, p as u8).iter();
                let alive = targets.map(|&t| of[t as usize]).filter(|&c| c != DEAD);
                let mut list: Vec<u32> = alive.collect();
                list.sort_unstable();
                list.dedup();
                list
            });
            if lists.iter().any(|l| !l.is_empty()) {
                let next = kids.len() as u32;
                of[f as usize] = *known.entry(lists.join(&DEAD)).or_insert_with(|| {
                    kids.push(lists);
                    next
                });
            }
        }
        out.push(kids);
    }
    (of, out)
}

/// Structures of all classes of a layer from those of the next one.
fn level(kids: &[Kids], lower: Option<&Level>) -> Level {
    // Every task numbers the sets of members that it meets on its own.
    #[derive(Default)]
    struct Part {
        counts: Vec<u32>,
        slot: Vec<u16>,
        set: Vec<u32>,
        sets: Vec<Vec<u16>>,
    }
    let step = (kids.len() / (16 * rayon::current_num_threads())).clamp(1, 4096);
    let parts: Vec<Part> = kids
        .par_chunks(step)
        .map(|kids| {
            let mut part = Part::default();
            let mut known: Map<Vec<u16>, u32> = Map::default();
            let (mut found, mut set) = (Vec::new(), Vec::new());
            for class in kids {
                found.clear();
                for (p, next) in class.iter().enumerate() {
                    members(p as u8, next, lower, &mut found);
                }
                found.sort_unstable();
                found.dedup();
                let before = part.slot.len();
                for same in found.chunk_by(|a, b| a >> 16 == b >> 16) {
                    set.clear();
                    set.extend(same.iter().map(|&x| x as u16));
                    let id = known.get(&set).copied().unwrap_or_else(|| {
                        let next = part.sets.len() as u32;
                        part.sets.push(set.clone());
                        known.insert(set.clone(), next);
                        next
                    });
                    part.slot.push((same[0] >> 16) as u16);
                    part.set.push(id);
                }
                part.counts.push((part.slot.len() - before) as u32);
            }
            part
        })
        .collect();

    // Drop dominated members and number what remains.
    let canonical = |raw: Vec<u16>| match lower {
        None => vec![raw.iter().fold(0, |a, b| a | b)],
        Some(lower) => {
            // Two different structures never dominate each other.
            let worse = |a: u16| {
                let better = |&b: &u16| a != b && lower.below(a.into(), b.into());
                raw.iter().any(better)
            };
            raw.iter().copied().filter(|&a| !worse(a)).collect()
        }
    };
    let mut sets: Vec<Box<[u16]>> = vec![[].into()];
    let mut known: Map<Vec<u16>, u16> = Map::default();
    let (mut start, mut slot, mut id) = (vec![0], Vec::new(), Vec::new());
    for part in parts {
        let ids: Vec<u16> = (part.sets.into_iter())
            .map(|raw| {
                *known.entry(canonical(raw)).or_insert_with_key(|set| {
                    sets.push(set.as_slice().into());
                    (sets.len() - 1) as u16
                })
            })
            .collect();
        for n in part.counts {
            start.push(start[start.len() - 1] + n);
        }
        slot.extend_from_slice(&part.slot);
        id.extend(part.set.iter().map(|&i| ids[i as usize]));
    }

    // Frequent structures come first, which keeps the used part of all tables small.
    let mut uses = vec![0u64; sets.len()];
    id.iter().for_each(|&i| uses[usize::from(i)] += 1);
    let mut order: Vec<usize> = (0..sets.len()).collect();
    order[1..].sort_by_key(|&i| Reverse(uses[i]));
    let mut rank = vec![0u16; sets.len()];
    for (new, &old) in order.iter().enumerate() {
        rank[old] = new as u16;
    }
    id.par_iter_mut().for_each(|i| *i = rank[usize::from(*i)]);
    let sets: Vec<Box<[u16]>> = order
        .iter()
        .map(|&i| std::mem::take(&mut sets[i]))
        .collect();

    let words = sets.len().div_ceil(32);
    let dominates = |a: usize, b: usize| match lower {
        None => sets[a][0] & !sets[b][0] == 0,
        Some(lower) => {
            let covered = |&x: &u16| sets[b].iter().any(|&y| lower.below(x.into(), y.into()));
            sets[a].iter().all(covered)
        }
    };
    let below = (0..sets.len())
        .into_par_iter()
        .flat_map_iter(|a| {
            let mut row = vec![0u32; words];
            for b in (1..sets.len()).filter(|&b| a != 0 && dominates(a, b)) {
                row[b / 32] |= 1 << (b % 32);
            }
            row
        })
        .collect();
    Level {
        start,
        slot,
        id,
        sets,
        words,
        below,
        values: Vec::new(),
    }
}

/// Append `slot << 16 | structure` for every way to place p towards one of `classes`.
fn members(p: u8, classes: &[u32], lower: Option<&Level>, found: &mut Vec<u32>) {
    let pair = |o: u8| u32::from(encode_avail_pair(p, o));
    let Some(lower) = lower else {
        // Placing p completes the section and leaves o. Sets of pieces are masks.
        if !classes.is_empty() {
            found.extend((0..7).map(|o| pair(o) << 16 | 1 << o));
        }
        return;
    };
    for &class in classes {
        let (slots, ids) = lower.of(class);
        for (&slot, &id) in slots.iter().zip(ids) {
            // The next pair holds the other piece and t0.
            let (x, y) = decode_avail_pair((usize::from(slot) % PAIRS) as u8);
            let tail = 7 * (u32::from(slot) / PAIRS as u32);
            let mut add = |o: u8, t0: u8| {
                let slot = (tail + u32::from(t0)) * PAIRS as u32 + pair(o);
                found.push(slot << 16 | u32::from(id));
            };
            add(x, y);
            if x != y {
                add(y, x);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::Mapping;
    use crate::{build_qforward_graph, enumerate_qstates, enumerate_states};

    /// Levels of random classes against a plain backup over all transitions.
    #[test]
    fn values_match_a_plain_backup() -> Result<()> {
        let index = enumerate_qstates(&enumerate_states());
        let groups = Groups::new(&index)?;
        let qfwd = build_qforward_graph(&index);
        let map = Mapping::init(&index);
        let keys = keys(&index, &groups)?;
        let mut rests: Vec<Rests> = Vec::new();
        for h in 1..=4 {
            let next = Rests::new(&keys, h, rests.last())?;
            rests.push(next);
        }
        let mut seed = 7u64;
        let mut random = move |n: u64| {
            seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            (seed >> 33) % n
        };
        let terminal: Vec<f32> = keys
            .iter()
            .map(|_| 1.0 + random(900) as f32 / 7.0)
            .collect();
        let gamma = 0.83f32;
        let (mut lower, mut plain): (Option<Level>, Vec<Vec<f32>>) = (None, Vec::new());
        for (h, rests) in (1..).zip(&rests) {
            let children = plain.len().max(1) as u64;
            let kids: Vec<Kids> = (0..5)
                .map(|_| {
                    std::array::from_fn(|_| {
                        (0..children as u32).filter(|_| random(4) == 0).collect()
                    })
                })
                .collect();
            let mut now = level(&kids, lower.as_ref());
            let sums = match &lower {
                None => first_sums(&now, rests, &keys, &terminal),
                Some(lower) => rests.sums(&now.sets, lower),
            };
            now.values = rests.scale(sums, gamma);
            // Value per class and group from the definition.
            let next: Vec<Vec<f32>> = kids
                .iter()
                .map(|kids| {
                    let backup = |set: &crate::packed::Members| {
                        let n = set.full.count_ones() as usize;
                        // Descending chains are ascending reveals.
                        let sum = set.ids[..n].iter().rev().fold(0f32, |sum, &q| {
                            let mut best = 0f32;
                            for (p, kids) in kids.iter().enumerate() {
                                let Some(r) = qfwd.records_for(q, p as u8).first() else {
                                    continue;
                                };
                                let g = groups.id(r.child_qid) as usize;
                                for &c in kids {
                                    let v = plain.get(c as usize).map_or(terminal[g], |v| v[g]);
                                    best = best.max(v);
                                }
                            }
                            sum + best
                        });
                        (gamma * sum) / n as f32
                    };
                    map.sets.iter().map(backup).collect()
                })
                .collect();
            let modulus = 7usize.pow(h - 1);
            for (class, plain) in next.iter().enumerate() {
                let mut ids = vec![0; modulus * PAIRS];
                let (slots, structures) = now.of(class as u32);
                assert!(slots.windows(2).all(|w| w[0] < w[1]));
                for (&s, &i) in slots.iter().zip(structures) {
                    ids[usize::from(s)] = i;
                }
                for (g, (k, &want)) in keys.iter().zip(plain).enumerate() {
                    let tail = k.tail.iter().rev().fold(0, |a, &t| 7 * a + usize::from(t));
                    let id = ids[tail % modulus * PAIRS + usize::from(k.pair)];
                    let got = now.row(rests.of[g])[usize::from(id)];
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "level {h} class {class} group {g}"
                    );
                }
            }
            (lower, plain) = (Some(now), next);
        }
        Ok(())
    }
}
