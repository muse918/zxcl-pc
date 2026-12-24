//! Greedy kernel for layers 5 to 8 that reads no next-layer values.
//!
//! The options of a state are the structures that its placements lead to, see
//! [`super::structures`]. All float operations of a backup are monotone, so an option
//! that is dominated by an earlier edge never wins the strict comparison. Most groups
//! keep a single option. Its edge is then the policy for every reveal, so the codes of a
//! whole row are the same for all of its runs of chains, and the value of the group is
//! one table read. The few other groups compare their options per reveal.
//!
//! The next layer must hold exactly the reachable states that can complete a section,
//! as the builders produce it. [`Late::fits`] checks this on fields of every layer.
use super::structures::{build, keys, Key, Level, Rests, DEAD, NO_REST, PAIRS};
use super::*;
use crate::groups::Groups;
use crate::qstate::{decode_avail_pair, encode_avail_pair, reverse_bag};
use std::ops::RangeInclusive;

/// Layers that this kernel can sweep.
const LAYERS: RangeInclusive<usize> = 5..=8;
/// Fields per layer that `fits` looks at.
const CHECKED: usize = 64;

// A table entry is `stamp << 25 | policy code << 13 | structure`, or, for slots with
// several options, `stamp << 25 | MANY | number of the list`. Entries with another stamp
// belong to earlier fields.
const STAMP_SHIFT: u32 = 25;
const STAMPS: u32 = 127;
const MANY: u32 = 1 << 24;
const CODE_SHIFT: u32 = 13;
const CODE: u32 = 0x7FF;
const STRUCTURE: u32 = (1 << CODE_SHIFT) - 1;
const REST_SHIFT: u32 = 17;
const SLOT: u32 = (1 << REST_SHIFT) - 1;
/// No reveal.
const NO_ROW: u32 = u32::MAX;

#[inline(always)]
fn code_of(option: u32) -> u16 {
    (option >> CODE_SHIFT & CODE) as u16
}

/// Tables of one swept layer.
struct Stage {
    /// Per group: slot of each action, the first one together with `rest << 17`.
    slots: Vec<[u32; 2]>,
    /// Slots per placed piece.
    part: usize,
    /// Per (rest, structure of the only option): sum and maximum over the reveals.
    only: Vec<[f32; 2]>,
    /// Per rest and reveal: first value of the next rest one level down, or NO_ROW.
    rows: Vec<[u32; 8]>,
}

impl Stage {
    /// Tables for h placements left, from the level of the next layer.
    fn new(h: usize, keys: &[Key], lower: &Level, rests: &Rests) -> Self {
        let part = PAIRS * 7usize.pow(h as u32 - 2);
        let slots = keys.iter().zip(&rests.of).map(|(k, &rest)| {
            let tail = k.tail[1..h - 1].iter().rev();
            let tail = tail.fold(0, |a, &t| 7 * a + usize::from(t));
            // Placing p leaves {o, t0}.
            let slot = |p: u8, o: u8| {
                let pair = usize::from(encode_avail_pair(o, k.tail[0]));
                (usize::from(p) * part + tail * PAIRS + pair) as u32
            };
            let (x, y) = decode_avail_pair(k.pair);
            [slot(x, y) | u32::from(rest) << REST_SHIFT, slot(y, x)]
        });
        let width = lower.sets.len();
        let rows = rests.child.iter().map(|child| {
            std::array::from_fn(|r| match child.get(r) {
                None | Some(&NO_REST) => NO_ROW,
                Some(&c) => u32::from(c) * width as u32,
            })
        });
        let rows: Vec<[u32; 8]> = rows.collect();
        let mut single: Vec<Box<[u16]>> = (0..width as u16).map(|i| [i].into()).collect();
        single[0] = [].into();
        let sums = rests.sums(&single, lower);
        let top = |(i, sum): (usize, f32)| {
            let live = rows[i / width].iter().filter(|&&r| r != NO_ROW);
            let values = live.map(|&r| lower.values[r as usize + i % width]);
            [sum, values.fold(0.0, f32::max)]
        };
        Self {
            slots: slots.collect(),
            part,
            only: sums.into_iter().enumerate().map(top).collect(),
            rows,
        }
    }
}

pub(crate) struct Late {
    /// Class of every field of layers 6 to 9.
    class: Vec<u32>,
    /// Levels 1 to 4 and rests of levels 1 to 5.
    levels: Vec<Level>,
    rests: Vec<Rests>,
    /// One per layer in `LAYERS`.
    stages: Vec<Stage>,
    /// Runs of consecutive chains (bag, t4) in order, as the position of the bag before
    /// the reveal and t4, and the set of runs that each of these bags leads to.
    runs: Vec<(u8, u8)>,
    leads: Vec<[u64; 7]>,
    /// Layers that `fits` accepted.
    ready: [bool; 10],
}

impl Late {
    /// Tables for the terminal vector `terminal`, which holds one value per group.
    /// `None` if the argument above does not apply to any layer.
    pub fn new(
        mode: &Afterstate,
        full: &[FieldChainLayer],
        graph: &FieldGraph,
        index: &QStateIndex,
        terminal: &[f32],
        gamma: f32,
    ) -> Result<Option<Self>> {
        let Some(actions) = &mode.actions else {
            return Ok(None);
        };
        let positive = gamma > 0.0 && terminal.iter().all(|&v| v > 0.0 && v.is_finite());
        if !positive || !mode.packed() || cfg!(target_endian = "big") {
            return Ok(None);
        }
        let mut late = Self::tables(graph, index, &mode.groups, actions, terminal, gamma)?;
        let small = |l: &Level| l.sets.len() <= STRUCTURE as usize + 1;
        if late.levels.iter().all(small) {
            // The structures of a layer describe all layers after it as well.
            for k in LAYERS.rev() {
                late.ready[k] = late.fits(mode, full, graph, k)?;
                if !late.ready[k] {
                    break;
                }
            }
        }
        Ok(late.ready.contains(&true).then_some(late))
    }

    pub fn ready(&self, k: usize) -> bool {
        self.ready[k]
    }

    fn tables(
        graph: &FieldGraph,
        index: &QStateIndex,
        groups: &Groups,
        actions: &Actions,
        terminal: &[f32],
        gamma: f32,
    ) -> Result<Self> {
        let keys = keys(index, groups)?;
        let mut rests: Vec<Rests> = Vec::new();
        for h in 1..=5 {
            let next = Rests::new(&keys, h, rests.last())?;
            rests.push(next);
        }
        let (class, levels) = build(graph, &keys, &rests, terminal, gamma);
        let stages = LAYERS
            .map(|k| 10 - k)
            .map(|h| Stage::new(h, &keys, &levels[h - 2], &rests[h - 1]))
            .collect();
        let runs: Vec<(u8, u8)> = (1..128)
            .flat_map(|bag| (0..7).map(move |r| (bag, r)))
            .filter_map(|(bag, r)| Some((actions.numbering.position(reverse_bag(bag, r)?), r)))
            .collect();
        ensure!(runs.len() <= 7 * 64, "too many runs");
        let mut leads = vec![[0; 7]; 128];
        for (i, &(bag, _)) in runs.iter().enumerate() {
            leads[usize::from(bag)][i / 64] |= 1 << (i % 64);
        }
        Ok(Self {
            class,
            levels,
            rests,
            stages,
            runs,
            leads,
            ready: [false; 10],
        })
    }

    fn stage(&self, k: usize) -> &Stage {
        &self.stages[k - LAYERS.start()]
    }

    /// Whether the placements of fields spread over layer k lead exactly to the groups
    /// that the next layer holds.
    fn fits(
        &self,
        mode: &Afterstate,
        full: &[FieldChainLayer],
        graph: &FieldGraph,
        k: usize,
    ) -> Result<bool> {
        let (cur, next) = (&full[k], mode.compact(k + 1));
        let (Some(packed), Some(actions)) = (&cur.packed, &mode.actions) else {
            return Ok(false);
        };
        let (stage, level) = (self.stage(k), &self.levels[8 - k]);
        let mut alive = vec![false; stage.part];
        let mut stored = vec![false; actions.groups];
        let (mut ids, mut raw, mut groups) = (Vec::new(), Vec::new(), Vec::new());
        for bi in (0..cur.metas.len()).step_by(cur.metas.len().div_ceil(CHECKED)) {
            let meta = &cur.metas[bi];
            let mut whole = true;
            groups.clear();
            packed.visit(bi, meta, |g, mask, set| {
                whole &= mask == set.full;
                groups.push(g as usize);
            })?;
            if !whole {
                return Ok(false);
            }
            for p in 0..PIECE_COUNT {
                for &target in graph.edges(meta.field_id, p as u8) {
                    alive.fill(false);
                    stored.fill(false);
                    let class = self.class[target as usize];
                    if class != DEAD {
                        let (slots, _) = level.of(class);
                        slots.iter().for_each(|&s| alive[usize::from(s)] = true);
                    }
                    if let Ok(block) = next.metas.binary_search_by_key(&target, |m| m.field_id) {
                        decode_ids(next, block, actions.groups, &mut ids, &mut raw)?;
                        ids.iter().for_each(|&g| stored[g as usize] = true);
                    }
                    for &g in &groups {
                        let [a, b] = stage.slots[g].map(|s| (s & SLOT) as usize);
                        // Eight members with their first, then with their second action.
                        let row = actions.row(g);
                        for (slot, children) in [(a, &row[..8]), (b, &row[8..])] {
                            let here = slot / stage.part == p && alive[slot % stage.part];
                            let mine = children
                                .iter()
                                .filter(|&&c| c >> PIECE_SHIFT == p as u32 + 1);
                            if mine
                                .clone()
                                .any(|&c| here != stored[(c & ((1 << PIECE_SHIFT) - 1)) as usize])
                            {
                                return Ok(false);
                            }
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    /// Compact values of all fields that `layer` lists, for k from 6 to 9.
    pub fn values(
        &self,
        layer: &FieldChainLayer,
        k: usize,
        index: &QStateIndex,
    ) -> Result<Vec<f32>> {
        let h = 10 - k;
        let (level, rests) = (&self.levels[h - 1], &self.rests[h - 1]);
        let modulus = 7u32.pow(h as u32 - 1);
        // Any member of a group has the same pair and visible tail.
        let slot = |s: &crate::packed::Members| {
            let q = index.states[s.ids[0] as usize];
            (q.tail5 % modulus) as usize * PAIRS + usize::from(q.avail)
        };
        let slots: Vec<usize> = Mapping::init(index).sets.iter().map(slot).collect();
        let mut structure = vec![0u16; modulus as usize * PAIRS];
        let mut out = Vec::with_capacity(layer.total_states as usize);
        let (mut ids, mut raw) = (Vec::new(), Vec::new());
        for (bi, m) in layer.metas.iter().enumerate() {
            decode_ids(layer, bi, slots.len(), &mut ids, &mut raw)?;
            let class = self.class[m.field_id as usize];
            ensure!(
                class != DEAD,
                "field {} cannot complete a section",
                m.field_id
            );
            structure.fill(0);
            let (used, structures) = level.of(class);
            for (&s, &i) in used.iter().zip(structures) {
                structure[usize::from(s)] = i;
            }
            for &g in &ids {
                let rest = usize::from(rests.of[g as usize]);
                let i = usize::from(structure[slots[g as usize]]);
                out.push(level.values[rest * level.sets.len() + i]);
            }
        }
        Ok(out)
    }
}

/// Per-thread buffers.
#[derive(Default)]
struct Scratch {
    /// Options per slot.
    table: Vec<u32>,
    stamp: u32,
    lists: Lists,
    ids: Vec<u32>,
    starts: Vec<(u32, u32)>,
    masks: Vec<u8>,
    sums: Vec<f32>,
    /// Policy code per group with a single option.
    fixed: Vec<u16>,
    open: Open,
    codes: Vec<u16>,
    pending: [Vec<u8>; 2],
}

thread_local! { static SCRATCH: RefCell<Scratch> = RefCell::default(); }

/// Options of the slots that keep more than one, in edge order. List i consists of the
/// nonzero entries `round[0][i]`, `round[1][i]` and so on.
#[derive(Default)]
struct Lists {
    round: Vec<Vec<u32>>,
}

impl Lists {
    fn clear(&mut self) {
        self.round.iter_mut().for_each(|r| r.clear());
    }

    /// Length of the longest list.
    fn longest(&self) -> usize {
        self.round.iter().take_while(|r| !r.is_empty()).count()
    }

    fn of(&self, entry: u32, stamp: u32) -> impl Iterator<Item = u32> + '_ {
        let live = entry >> STAMP_SHIFT == stamp;
        let one = (live && entry & MANY == 0).then_some(entry);
        let list = (live && entry & MANY != 0).then_some((entry & (MANY - 1)) as usize);
        let many = list.into_iter().flat_map(|i| {
            let options = self.round.iter().map_while(move |r| r.get(i).copied());
            options.take_while(|&o| o != 0)
        });
        one.into_iter().chain(many)
    }

    /// Add a later option to a slot unless an earlier one dominates it.
    #[cold]
    fn join(&mut self, entry: &mut u32, new: u32, level: &Level) {
        let stamp = new >> STAMP_SHIFT;
        let mut known = 0;
        for o in self.of(*entry, stamp) {
            if level.below(new & STRUCTURE, o & STRUCTURE) {
                return;
            }
            known += 1;
        }
        if *entry & MANY == 0 {
            let next = self.round.first().map_or(0, |r| r.len());
            self.put(0, next, *entry);
            *entry = stamp << STAMP_SHIFT | MANY | next as u32;
        }
        self.put(known, (*entry & (MANY - 1)) as usize, new);
    }

    fn put(&mut self, round: usize, list: usize, option: u32) {
        if self.round.len() == round {
            self.round.push(Vec::new());
        }
        let round = &mut self.round[round];
        if round.len() <= list {
            round.resize(list + 1, 0);
        }
        round[list] = option;
    }
}

/// Groups that keep several options: number, table entries of both slots and rest.
#[derive(Default)]
struct Open {
    group: Vec<u32>,
    entry: [Vec<u32>; 2],
    rest: Vec<u32>,
}

impl Open {
    fn all(&mut self) -> [&mut Vec<u32>; 4] {
        let [a, b] = &mut self.entry;
        [&mut self.group, a, b, &mut self.rest]
    }
}

/// Offer one edge to all slots of its piece. `tag` holds the stamp and the code. The
/// first edge of a piece only meets entries of other fields.
fn offer<const FIRST: bool>(
    part: &mut [u32],
    (slots, structures): (&[u16], &[u16]),
    tag: u32,
    level: &Level,
    lists: &mut Lists,
) {
    for (&slot, &id) in slots.iter().zip(structures) {
        let entry = &mut part[usize::from(slot)];
        let new = tag | u32::from(id);
        if FIRST || *entry >> STAMP_SHIFT != tag >> STAMP_SHIFT {
            *entry = new;
        } else if *entry & MANY != 0 || !level.below(u32::from(id), *entry & STRUCTURE) {
            lists.join(entry, new, level);
        }
    }
}

/// Tables for the groups of one field.
struct Pass<'a> {
    stage: &'a Stage,
    level: &'a Level,
    table: &'a [u32],
    stamp: u32,
}

/// Sums and codes of all groups with one option. The others are added to `open`.
/// Returns the largest state value.
fn settle(p: &Pass, ids: &[u32], sums: &mut [f32], fixed: &mut [u16], open: &mut Open) -> f32 {
    let width = p.level.sets.len();
    let mut top = 0f32;
    for (i, &g) in ids.iter().enumerate() {
        let [a, b] = p.stage.slots[g as usize];
        let (a, rest) = (a & SLOT, a >> REST_SHIFT);
        let (x, y) = (p.table[a as usize], p.table[b as usize]);
        let has = |entry: u32| entry >> STAMP_SHIFT == p.stamp;
        let keep = match (has(x), has(y)) {
            (true, true) => {
                let single = (x | y) & MANY == 0;
                (single && p.level.below(y & STRUCTURE, x & STRUCTURE)).then_some(x)
            }
            (true, false) => Some(x),
            (false, true) => Some(y),
            (false, false) => None,
        };
        if let Some(only) = keep.filter(|e| e & MANY == 0) {
            let [sum, most] = p.stage.only[rest as usize * width + (only & STRUCTURE) as usize];
            top = top.max(most);
            (sums[i], fixed[i]) = (sum, code_of(only));
        } else {
            // The same piece twice is a single action.
            let y = if a == b { 0 } else { y };
            for (list, v) in open.all().into_iter().zip([i as u32, x, y, rest]) {
                list.push(v);
            }
        }
    }
    top
}

/// AVX-512 versions of the loops above.
#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use std::arch::x86_64::*;

    /// Longest list of options that `Batch` can hold.
    pub const LONGEST: usize = 8;

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
    unsafe fn has(entry: __m512i, live: u16, stamp: u32) -> u16 {
        let stamps = _mm512_srli_epi32::<STAMP_SHIFT>(entry);
        _mm512_mask_cmpeq_epi32_mask(live, stamps, _mm512_set1_epi32(stamp as i32))
    }

    /// `Level::below` for the lanes in `ask`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
    unsafe fn below(level: &Level, ask: u16, a: __m512i, b: __m512i) -> u16 {
        if ask == 0 {
            return 0;
        }
        let row = _mm512_mullo_epi32(a, _mm512_set1_epi32(level.words as i32));
        let at = _mm512_add_epi32(row, _mm512_srli_epi32::<5>(b));
        let zero = _mm512_setzero_si512();
        let words = _mm512_mask_i32gather_epi32::<4>(zero, ask, at, level.below.as_ptr().cast());
        let bit = _mm512_and_si512(b, _mm512_set1_epi32(31));
        _mm512_mask_test_epi32_mask(ask, _mm512_srlv_epi32(words, bit), _mm512_set1_epi32(1))
    }

    /// SAFETY: needs `rows::wide()`. Slots are indices of `part`, and the structures and
    /// those in entries with the current stamp are structures of `level`.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn offer<const FIRST: bool>(
        part: &mut [u32],
        (slots, structures): (&[u16], &[u16]),
        tag: u32,
        level: &Level,
        lists: &mut Lists,
    ) {
        let n = slots.len().min(structures.len());
        let base = part.as_mut_ptr().cast::<i32>();
        for i in (0..n).step_by(16) {
            let live = u16::MAX >> (16 - (n - i).min(16));
            let slot = _mm256_maskz_loadu_epi16(live, slots.as_ptr().add(i).cast());
            let slot = _mm512_cvtepu16_epi32(slot);
            let id = _mm256_maskz_loadu_epi16(live, structures.as_ptr().add(i).cast());
            let id = _mm512_cvtepu16_epi32(id);
            // The slots of one edge are distinct.
            let new = _mm512_or_si512(_mm512_set1_epi32(tag as i32), id);
            if FIRST {
                _mm512_mask_i32scatter_epi32::<4>(base, live, slot, new);
                continue;
            }
            let old = _mm512_mask_i32gather_epi32::<4>(new, live, slot, base);
            let known = has(old, live, tag >> STAMP_SHIFT);
            _mm512_mask_i32scatter_epi32::<4>(base, live & !known, slot, new);
            let one = _mm512_mask_testn_epi32_mask(known, old, _mm512_set1_epi32(MANY as i32));
            let old = _mm512_and_si512(old, _mm512_set1_epi32(STRUCTURE as i32));
            let mut left = known & !below(level, one, id, old);
            while left != 0 {
                let j = i + left.trailing_zeros() as usize;
                left &= left - 1;
                let new = tag | u32::from(structures[j]);
                lists.join(&mut part[usize::from(slots[j])], new, level);
            }
        }
    }

    /// SAFETY: needs `rows::wide()`. All ids are groups, and entries with the current
    /// stamp hold structures of the level.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn settle(
        p: &Pass,
        ids: &[u32],
        sums: &mut [f32],
        fixed: &mut [u16],
        open: &mut Open,
    ) -> f32 {
        let n = ids.len();
        assert!(sums.len() >= n && fixed.len() >= n);
        // Whole vectors are stored below.
        open.all().into_iter().for_each(|v| v.reserve(n + 16));
        let slots = p.stage.slots.as_ptr().cast::<i32>();
        let table = p.table.as_ptr().cast::<i32>();
        let only = p.stage.only.as_ptr().cast::<f32>();
        let many = _mm512_set1_epi32(MANY as i32);
        let low = _mm512_set1_epi32(STRUCTURE as i32);
        let width = _mm512_set1_epi32(p.level.sets.len() as i32);
        let zero = _mm512_setzero_si512();
        let none = _mm512_setzero_ps();
        let count = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let mut top = none;
        for i in (0..n).step_by(16) {
            for &g in ids.iter().skip(i + 32).take(16) {
                prefetch(&p.stage.slots[g as usize]);
            }
            let live = u16::MAX >> (16 - (n - i).min(16));
            let g = _mm512_maskz_loadu_epi32(live, ids.as_ptr().add(i).cast());
            let a = _mm512_mask_i32gather_epi32::<8>(zero, live, g, slots);
            let b = _mm512_mask_i32gather_epi32::<8>(zero, live, g, slots.add(1));
            let rest = _mm512_srli_epi32::<REST_SHIFT>(a);
            let a = _mm512_and_si512(a, _mm512_set1_epi32(SLOT as i32));
            let x = _mm512_mask_i32gather_epi32::<4>(zero, live, a, table);
            let y = _mm512_mask_i32gather_epi32::<4>(zero, live, b, table);
            let (first, second) = (has(x, live, p.stamp), has(y, live, p.stamp));
            let single = _mm512_mask_testn_epi32_mask(first & second, _mm512_or_si512(x, y), many);
            let worse = below(
                p.level,
                single,
                _mm512_and_si512(y, low),
                _mm512_and_si512(x, low),
            );
            let keep = _mm512_mask_mov_epi32(y, first, x);
            let settled = _mm512_mask_testn_epi32_mask(worse | (first ^ second), keep, many);
            let at = _mm512_add_epi32(_mm512_mullo_epi32(rest, width), _mm512_and_si512(keep, low));
            let sum = _mm512_mask_i32gather_ps::<8>(none, settled, at, only);
            let most = _mm512_mask_i32gather_ps::<8>(none, settled, at, only.add(1));
            _mm512_mask_storeu_ps(sums.as_mut_ptr().add(i), live, sum);
            top = _mm512_max_ps(top, most);
            let code = _mm512_srli_epi32::<CODE_SHIFT>(keep);
            let code = _mm512_and_si512(code, _mm512_set1_epi32(CODE as i32));
            let code = _mm512_cvtepi32_epi16(code);
            _mm256_mask_storeu_epi16(fixed.as_mut_ptr().add(i).cast(), live, code);
            let left = live & !settled;
            if left != 0 {
                // The same piece twice is a single action.
                let y = _mm512_mask_mov_epi32(y, _mm512_cmpeq_epi32_mask(a, b), zero);
                let number = _mm512_add_epi32(_mm512_set1_epi32(i as i32), count);
                for (to, v) in open.all().into_iter().zip([number, x, y, rest]) {
                    let v = _mm512_maskz_compress_epi32(left, v);
                    _mm512_storeu_si512(to.as_mut_ptr().add(to.len()).cast(), v);
                    to.set_len(to.len() + left.count_ones() as usize);
                }
            }
        }
        _mm512_reduce_max_ps(top)
    }

    /// Up to 16 open groups that are backed up together.
    pub struct Batch {
        live: u16,
        rest: __m512i,
        // Lanes with an option and the options, in edge order.
        rounds: [(u16, __m512i); 2 * (LONGEST + 1)],
        used: usize,
        sums: __m512,
        top: __m512,
    }

    impl Batch {
        /// The groups from `from` on. `longest` is at most `LONGEST`.
        /// SAFETY: needs `rows::wide()`. Entries refer to lists in `lists`.
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
        pub unsafe fn new(
            open: &Open,
            from: usize,
            lists: &Lists,
            longest: usize,
            stamp: u32,
        ) -> Self {
            let live = u16::MAX >> (16 - (open.group.len() - from).min(16));
            let mut batch = Batch {
                live,
                rest: _mm512_maskz_loadu_epi32(live, open.rest.as_ptr().add(from).cast()),
                rounds: [(0, _mm512_setzero_si512()); 2 * (LONGEST + 1)],
                used: 0,
                sums: _mm512_setzero_ps(),
                top: _mm512_setzero_ps(),
            };
            for entry in &open.entry {
                let entry = _mm512_maskz_loadu_epi32(live, entry.as_ptr().add(from).cast());
                let known = has(entry, live, stamp);
                let list =
                    _mm512_mask_test_epi32_mask(known, entry, _mm512_set1_epi32(MANY as i32));
                batch.push(known & !list, entry);
                let at = _mm512_and_si512(entry, _mm512_set1_epi32(MANY as i32 - 1));
                for options in lists.round[..longest].iter().filter(|_| list != 0) {
                    // Later rounds may cover fewer lists.
                    let covered = _mm512_set1_epi32(options.len() as i32);
                    let list = _mm512_mask_cmplt_epu32_mask(list, at, covered);
                    let zero = _mm512_setzero_si512();
                    let options = options.as_ptr().cast();
                    let options = _mm512_mask_i32gather_epi32::<4>(zero, list, at, options);
                    batch.push(_mm512_mask_test_epi32_mask(list, options, options), options);
                }
            }
            batch
        }

        fn push(&mut self, lanes: u16, options: __m512i) {
            if lanes == 0 {
                return;
            }
            self.rounds[self.used] = (lanes, options);
            self.used += 1;
        }

        /// Add the best values after reveal r. Returns the lanes that have this reveal
        /// and their options.
        /// SAFETY: needs `rows::wide()`. Rests are indices of `rows`, whose entries plus
        /// any structure are indices of `values`.
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
        pub unsafe fn reveal(
            &mut self,
            r: usize,
            rows: &[[u32; 8]],
            values: &[f32],
        ) -> (u16, [u32; 16]) {
            let gone = _mm512_set1_epi32(NO_ROW as i32);
            let at = _mm512_slli_epi32::<3>(self.rest);
            let rows = rows.as_ptr().cast::<i32>().add(r);
            let row = _mm512_mask_i32gather_epi32::<4>(gone, self.live, at, rows);
            let live = _mm512_cmpneq_epi32_mask(row, gone);
            let none = _mm512_setzero_ps();
            let (mut best, mut from) = (none, _mm512_setzero_si512());
            for &(lanes, options) in &self.rounds[..self.used] {
                let low = _mm512_and_si512(options, _mm512_set1_epi32(STRUCTURE as i32));
                let at = _mm512_add_epi32(row, low);
                let v = _mm512_mask_i32gather_ps::<4>(none, lanes & live, at, values.as_ptr());
                let wins = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v, best);
                best = _mm512_mask_mov_ps(best, wins, v);
                from = _mm512_mask_mov_epi32(from, wins, options);
            }
            self.sums = _mm512_add_ps(self.sums, best);
            self.top = _mm512_max_ps(self.top, best);
            let mut out = [0; 16];
            _mm512_storeu_si512(out.as_mut_ptr().cast(), from);
            (live, out)
        }

        /// Sums over the reveals and the largest value.
        /// SAFETY: needs `rows::wide()`.
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
        pub unsafe fn finish(self) -> ([f32; 16], f32) {
            let mut sums = [0.0; 16];
            _mm512_storeu_ps(sums.as_mut_ptr(), self.sums);
            (sums, _mm512_reduce_max_ps(self.top))
        }
    }
}

impl LayerSweep<'_> {
    /// One greedy backup of `range`, a part of layer 5 to 8, without next-layer values.
    pub(super) fn improve_late(
        &self,
        late: &Late,
        range: Range<usize>,
        out_file: &File,
        policy_file: Option<&File>,
    ) -> Result<FullMdpChunkResult> {
        let blocks = range.len();
        let mut stats = FullMdpLayerStats::default();
        if range.is_empty() {
            return Ok(FullMdpChunkResult { stats, blocks });
        }
        SCRATCH.with_borrow_mut(|w| {
            let pending = std::mem::take(&mut w.pending);
            let mut out = self.sinks(&range, out_file, policy_file, pending);
            for bi in range {
                self.fetch_classes(late, bi);
                self.late_field(late, w, bi, policy_file.is_some(), &mut stats)?;
                out.add(bi, &w.sums, &w.codes)?;
            }
            w.pending = out.finish()?;
            Ok(FullMdpChunkResult { stats, blocks })
        })
    }

    /// The lists of a class are far apart. Prefetch those of the next field.
    fn fetch_classes(&self, late: &Late, bi: usize) {
        let targets = |bi: usize| {
            let edges = |m: &FieldChainBlockMeta| {
                let offsets = &self.graph.offsets[m.field_id as usize];
                &self.graph.targets[offsets[0] as usize..offsets[PIECE_COUNT] as usize]
            };
            self.cur.metas.get(bi).map_or(&[][..], edges)
        };
        for &t in targets(bi + 2) {
            prefetch(&late.class[t as usize]);
        }
        let level = &late.levels[8 - self.k];
        for &t in targets(bi + 1) {
            let class = late.class[t as usize];
            if class != DEAD {
                let (slots, structures) = level.of(class);
                slots.chunks(32).for_each(|c| prefetch(&c[0]));
                structures.chunks(32).for_each(|c| prefetch(&c[0]));
            }
        }
    }

    /// Leaves the compact values in `sums` and the policy in `codes`.
    fn late_field(
        &self,
        late: &Late,
        w: &mut Scratch,
        bi: usize,
        policy: bool,
        stats: &mut FullMdpLayerStats,
    ) -> Result<()> {
        let numbering = &self.actions.numbering;
        let (stage, level) = (late.stage(self.k), &late.levels[8 - self.k]);
        let meta = &self.cur.metas[bi];
        let field = meta.field_id;

        // Options of every slot, by edge.
        let slots = 7 * stage.part;
        if w.table.len() < slots {
            w.table.resize(slots, 0);
        }
        w.stamp += 1;
        if w.stamp > STAMPS {
            w.table.fill(0);
            w.stamp = 1;
        }
        let stamp = w.stamp;
        w.lists.clear();
        for (p, part) in w.table[..slots].chunks_mut(stage.part).enumerate() {
            let mut first = true;
            for (ei, &target) in self.graph.edges(field, p as u8).iter().enumerate() {
                let class = late.class[target as usize];
                if class == DEAD {
                    continue;
                }
                let tag = stamp << STAMP_SHIFT | ((p << 8 | ei) as u32) << CODE_SHIFT;
                let (options, lists) = (level.of(class), &mut w.lists);
                match (std::mem::take(&mut first), self.wide) {
                    // SAFETY: `wide` implies the CPU features. The slots and structures
                    // of a level are in range by construction.
                    #[cfg(target_arch = "x86_64")]
                    (true, true) => unsafe {
                        wide::offer::<true>(part, options, tag, level, lists)
                    },
                    #[cfg(target_arch = "x86_64")]
                    (false, true) => unsafe {
                        wide::offer::<false>(part, options, tag, level, lists)
                    },
                    (true, _) => offer::<true>(part, options, tag, level, lists),
                    (false, _) => offer::<false>(part, options, tag, level, lists),
                }
            }
        }

        // Values and codes of the groups with a single option.
        let packed = self.cur.packed.as_ref().context("expected packed layer")?;
        let partial = packed.rows(
            bi,
            meta,
            numbering.first(),
            self.wide,
            &mut w.ids,
            &mut w.starts,
            &mut w.masks,
        )?;
        ensure!(
            !partial,
            "field {field} lost some reveals of a group. Set ZXCL_LATE=0"
        );
        let n = w.ids.len();
        w.sums.clear();
        w.sums.resize(n, 0.0);
        w.fixed.clear();
        w.fixed.resize(n, 0);
        w.open.all().into_iter().for_each(|v| v.clear());
        let pass = Pass {
            stage,
            level,
            table: &w.table[..slots],
            stamp,
        };
        let (ids, sums, fixed, open) = (&w.ids, &mut w.sums, &mut w.fixed, &mut w.open);
        let mut top = match self.wide {
            // SAFETY: `wide` implies the CPU features. `rows` checks the groups, and the
            // table was filled from the same level.
            #[cfg(target_arch = "x86_64")]
            true => unsafe { wide::settle(&pass, ids, sums, fixed, open) },
            _ => settle(&pass, ids, sums, fixed, open),
        };

        // The codes of a row repeat for each of its runs of chains.
        let mut rows = [(0, 0); 128];
        let mut alive = [0; 7];
        for (i, &(from, bag)) in w.starts.iter().enumerate() {
            let to = w.starts.get(i + 1).map_or(n as u32, |s| s.0);
            rows[bag as usize & 127] = (from, to);
            for (alive, lead) in alive.iter_mut().zip(&late.leads[bag as usize]) {
                *alive |= lead;
            }
        }
        // First chain per bag before the reveal and reveal.
        let mut first = [[0u32; 8]; 128];
        w.codes.clear();
        if policy {
            // Whole vectors are copied. The next run overwrites the excess.
            const STEP: usize = 32;
            w.codes.resize(meta.count as usize + STEP, 0);
            w.fixed.resize(n + STEP, 0);
            let mut at = 0;
            for (i, &alive) in alive.iter().enumerate() {
                let mut alive: u64 = alive;
                while alive != 0 {
                    let (bag, r) = late.runs[64 * i + alive.trailing_zeros() as usize];
                    alive &= alive - 1;
                    let (from, to) = rows[usize::from(bag) & 127];
                    let (from, len) = (from as usize, (to - from) as usize);
                    first[usize::from(bag) & 127][usize::from(r) & 7] = at as u32;
                    ensure!(
                        at + len <= meta.count as usize,
                        "state count changed at field {field}"
                    );
                    for i in (0..len).step_by(STEP) {
                        let codes: &[u16; STEP] = w.fixed[from + i..][..STEP].try_into().unwrap();
                        w.codes[at + i..][..STEP].copy_from_slice(codes);
                    }
                    at += len;
                }
            }
            ensure!(
                at == meta.count as usize,
                "state count changed at field {field}"
            );
            w.codes.truncate(at);
        }

        // Groups whose best option may depend on the reveal.
        let bags = &late.rests[9 - self.k].bags;
        let place = |group: u32, rest: u32| {
            let bag = usize::from(numbering.position(bags[rest as usize])) & 127;
            (&first[bag], group - rows[bag].0)
        };
        let mut done = 0;
        #[cfg(target_arch = "x86_64")]
        if self.wide && w.lists.longest() <= wide::LONGEST {
            let longest = w.lists.longest();
            for groups in w.open.group.chunks(16) {
                // Chain of every lane after every reveal.
                let mut at = [[0u32; 16]; 7];
                for (lane, (&i, &rest)) in groups.iter().zip(&w.open.rest[done..]).enumerate() {
                    let (first, i) = place(i, rest);
                    for (at, first) in at.iter_mut().zip(first) {
                        at[lane] = first + i;
                    }
                }
                // SAFETY: `wide` implies the CPU features. Entries, lists and rests were
                // written for this field from the tables of this layer.
                let (sums, most) = unsafe {
                    let mut batch = wide::Batch::new(&w.open, done, &w.lists, longest, stamp);
                    for (r, at) in at.iter().enumerate() {
                        let (mut live, options) = batch.reveal(r, &stage.rows, &level.values);
                        while policy && live != 0 {
                            let lane = live.trailing_zeros() as usize & 15;
                            live &= live - 1;
                            w.codes[at[lane] as usize] = code_of(options[lane]);
                        }
                    }
                    batch.finish()
                };
                top = top.max(most);
                for (&i, sum) in groups.iter().zip(sums) {
                    w.sums[i as usize] = sum;
                }
                done += groups.len();
            }
        }
        for j in done..w.open.group.len() {
            let (group, rest) = (w.open.group[j], w.open.rest[j]);
            let (first, i) = place(group, rest);
            let mut sum = 0f32;
            for (&row, &first) in stage.rows[rest as usize].iter().zip(first) {
                if row == NO_ROW {
                    continue;
                }
                let (mut best, mut option) = (0f32, 0);
                let entries = w.open.entry.iter().map(|e| e[j]);
                for o in entries.flat_map(|e| w.lists.of(e, stamp)) {
                    let v = level.values[(row + (o & STRUCTURE)) as usize];
                    if v > best {
                        (best, option) = (v, o);
                    }
                }
                sum += best;
                top = top.max(best);
                if policy {
                    w.codes[(first + i) as usize] = code_of(option);
                }
            }
            w.sums[group as usize] = sum;
        }
        ensure!(
            w.open.group.iter().all(|&i| w.sums[i as usize] > 0.0),
            "a state of field {field} cannot complete a section. Set ZXCL_LATE=0"
        );

        numbering.scale(&w.starts, &mut w.sums, self.gamma, stats, self.wide);
        stats.total_states += u64::from(meta.count);
        // Every option completes a section, so no value is zero.
        stats.nonzero += u64::from(meta.count);
        stats.max_v = stats.max_v.max(top);
        Ok(())
    }
}
