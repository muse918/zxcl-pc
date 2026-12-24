//! Greedy kernel for packed layers, one next-layer bag at a time.
//!
//! Group IDs are sorted by (B, t3, t2, t1, t0, pair) and quotient chains by (bag, t4,
//! t3, t2, t1, t0, pair), where B is the bag before the reveal. The groups of a field
//! that share B form a row. For every reveal r in B
//!
//! 1. the states of the row that revealed r are consecutive chains, and
//! 2. they read the next layer at bag B - r only. The slots they read have the same
//!    distance from a first slot that depends on (B, r) but not on the field.
//!
//! So a field needs one small table that is reused for every bag, and both loops, over
//! the entries of the targets and over the states of a row, run through long lists
//! without branches. Values and policies are bit-identical to the other kernels.
use super::*;
use crate::groups::Groups;
use crate::qstate::{
    after_reveal_forward, decode_avail_pair, encode_avail_pair, reverse_bag, QStateIndex,
};
use std::collections::HashMap;

const PAIRS: usize = 28;
/// At most this many (t1, t2, t3, t4) are possible with one bag.
const TAILS: usize = 840;
/// Slots of one placed piece: rank of the tail within its bag * 28 + pair.
const PART: usize = TAILS * PAIRS;
/// One part per piece.
const TABLE: usize = 1 << 18;
const BAGS: usize = 127;
/// Bag position that closes a list of runs.
const LAST: u32 = 127;
const RUN_SHIFT: u32 = 24;

// A table entry is `stamp << 48 | value bits << 16 | NO_CODE - 1 - code`. The largest
// entry of a slot is the best value and, among equal values, the first edge. The same
// holds for the two actions of a state, where the lower piece comes first. Entries of
// earlier bags and fields have a smaller stamp, so the table is never cleared.
const NO_CODE: u64 = POLICY_NONE_U16 as u64;
const VALUE: u64 = (1 << 48) - 1;
const STAMPS: u64 = 0x7FFF;

#[inline(always)]
fn value_of(entry: u64) -> f32 {
    f32::from_bits((entry >> 16) as u32)
}

/// Two (placed piece, next pair) in one word, with the first slot of (t1, t2, t3).
fn pack_actions(start: usize, [a, b]: [(u8, u8); 2]) -> u32 {
    debug_assert!(start < 1 << 13);
    let bits = |p: u8, pair: u8| u32::from(p) << 5 | u32::from(pair);
    start as u32 | bits(a.0, a.1) << 13 | bits(b.0, b.1) << 21
}

/// Table entries of both actions relative to the start of the row.
#[inline(always)]
fn unpack_actions(word: u32) -> [u32; 2] {
    let start = word & 0x1FFF;
    [13, 21].map(|by| {
        let action = word >> by & 0xFF;
        start + (action >> 5) * PART as u32 + (action & 31)
    })
}

/// Positions of groups and chains, shared by all layers.
pub(crate) struct Numbering {
    /// Slot of every group within its bag and part.
    slot: Vec<u16>,
    /// First group of every bag in group order, closed by the group count.
    first: [u32; BAGS + 1],
    /// Bags in group order and the position of every bag.
    bags: [u8; BAGS],
    position: [u8; 128],
    /// First slot that the row of bag B reads at bag B - r.
    child: Vec<[u16; 7]>,
    /// Per bag: its reveals in member order, that is descending, and the next bags.
    reveals: Vec<Vec<(u8, u8)>>,
    /// Per group: both actions, see `pack_actions`.
    actions: Huge<u32>,
    /// The run list of a target with all groups.
    all: Vec<u32>,
}

impl Numbering {
    pub fn new(index: &QStateIndex, groups: &Groups) -> Result<Self> {
        const TAIL3: u32 = 7 * 7 * 7;
        let n = groups.len();
        let mut keys = vec![(0u8, 0u32, 0u8); n];
        for (s, &g) in index.states.iter().zip(&groups.by_qid) {
            let bag = reverse_bag(s.bag_mask, (s.tail5 / (7 * TAIL3)) as u8);
            keys[g as usize] = (
                s.avail,
                s.tail5 % (7 * TAIL3),
                bag.context("invalid reveal")?,
            );
        }
        let (mut slot, mut cell) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut first, mut bags) = ([n as u32; BAGS + 1], [0; BAGS]);
        let mut position = [u8::MAX; 128];
        // Ranks within a bag of (t0, t1, t2, t3) as a tail and of (t1, t2, t3).
        let (mut tails, mut units_of) = (HashMap::new(), HashMap::new());
        let (mut seen, mut tail, mut unit) = (0, 0, 0);
        for (g, &(pair, t, bag)) in keys.iter().enumerate() {
            let last = g.checked_sub(1).map(|i| keys[i]);
            if last.is_none_or(|l| l.2 != bag) {
                ensure!(position[bag as usize] == u8::MAX, "scattered bag");
                (first[seen], bags[seen]) = (g as u32, bag);
                position[bag as usize] = seen as u8;
                (seen, tail, unit) = (seen + 1, 0, 0);
            }
            if last.is_none_or(|l| (l.1, l.2) != (t, bag)) {
                ensure!(tails.insert((t, bag), tail).is_none(), "scattered tail");
                tail += 1;
            } else {
                ensure!(last.is_some_and(|l| l.0 < pair), "unsorted pairs");
            }
            if last.is_none_or(|l| (l.1 / 7, l.2) != (t / 7, bag)) {
                ensure!(
                    units_of.insert((t / 7, bag), unit).is_none(),
                    "scattered unit"
                );
                unit += 1;
            }
            ensure!(tail <= TAILS, "too many tails");
            slot.push(((tail - 1) * PAIRS + pair as usize) as u16);
            cell.push(unit - 1);
        }
        ensure!(seen == BAGS, "missing bag");
        // For a fixed reveal, (t1, t2, t3) are in the same order as the tails that end
        // with this reveal at the next bag.
        let mut child = vec![[u16::MAX; 7]; 128];
        for (&(t, bag), &unit) in &units_of {
            for r in (0..7).filter(|r| bag >> r & 1 != 0) {
                let next = (t + TAIL3 * u32::from(r), after_reveal_forward(bag, r));
                let tail = *tails.get(&next).context("missing tail")?;
                let start = (tail.checked_sub(unit)).context("unexpected order")? * PAIRS;
                let known = &mut child[bag as usize][r as usize];
                ensure!(
                    *known == u16::MAX || *known == start as u16,
                    "unaligned rows"
                );
                *known = start as u16;
            }
        }
        let reveals = (0..128u8)
            .map(|bag| {
                let reveals = (0..7).rev().filter(|r| bag >> r & 1 != 0);
                reveals.map(|r| (r, after_reveal_forward(bag, r))).collect()
            })
            .collect();
        let mut actions = Huge::<u32>::zeroed(n)?;
        for ((out, &(pair, t, _)), &unit) in actions.iter_mut().zip(&keys).zip(&cell) {
            let (x, y) = decode_avail_pair(pair);
            // Placing p leaves {o, t0}.
            let next = |o: u8| encode_avail_pair(o, (t % 7) as u8);
            *out = pack_actions(unit * PAIRS, [(x, next(y)), (y, next(x))]);
        }
        let mut all: Vec<u32> = (0..BAGS as u32)
            .map(|b| b << RUN_SHIFT | first[b as usize])
            .collect();
        all.push(LAST << RUN_SHIFT | n as u32);
        Ok(Self {
            slot,
            first,
            bags,
            position,
            child,
            reveals,
            actions,
            all,
        })
    }

    pub(super) fn first(&self) -> &[u32] {
        &self.first
    }

    pub(super) fn position(&self, bag: u8) -> u8 {
        self.position[bag as usize]
    }

    /// Turn sums over the reveals into discounted expectations. `starts` lists the first
    /// group and the bag position of every row.
    pub(super) fn scale(
        &self,
        starts: &[(u32, u32)],
        sums: &mut [f32],
        gamma: f32,
        stats: &mut FullMdpLayerStats,
        wide: bool,
    ) {
        #[cfg(target_arch = "x86_64")]
        if wide {
            // SAFETY: promised by the caller.
            return unsafe { self.scale_wide(starts, sums, gamma, stats) };
        }
        let _ = wide;
        self.scale_all(starts, sums, gamma, stats)
    }

    #[inline(always)]
    fn scale_all(
        &self,
        starts: &[(u32, u32)],
        sums: &mut [f32],
        gamma: f32,
        stats: &mut FullMdpLayerStats,
    ) {
        for (i, &(from, bag)) in starts.iter().enumerate() {
            let to = starts.get(i + 1).map_or(sums.len(), |s| s.0 as usize);
            let sums = &mut sums[from as usize..to];
            // Eight partial sums, so that the loop is not a chain of additions.
            let mut parts = [0f64; 8];
            for c in sums.chunks(8) {
                for (p, &sum) in parts.iter_mut().zip(c) {
                    *p += f64::from(sum);
                }
            }
            stats.sum_v += parts.iter().sum::<f64>();
            let width = self.bags[bag as usize].count_ones() as f32;
            for v in sums {
                *v = (gamma * *v) / width;
            }
        }
    }

    /// `scale` compiled for AVX-512. SAFETY: needs `wide()`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    unsafe fn scale_wide(
        &self,
        starts: &[(u32, u32)],
        sums: &mut [f32],
        gamma: f32,
        stats: &mut FullMdpLayerStats,
    ) {
        self.scale_all(starts, sums, gamma, stats)
    }

    /// Append the slots of sorted groups and the runs of equal bags.
    fn runs(&self, groups: &[u32], slots: &mut impl Extend<u16>, runs: &mut Vec<u32>) {
        slots.extend(groups.iter().map(|&g| self.slot[g as usize]));
        let (mut b, mut end) = (0, 0);
        for (i, &g) in groups.iter().enumerate() {
            if g >= end {
                while self.first[b + 1] <= g {
                    b += 1;
                }
                end = self.first[b + 1];
                runs.push((b as u32) << RUN_SHIFT | i as u32);
            }
        }
        runs.push(LAST << RUN_SHIFT | groups.len() as u32);
    }
}

/// Slots of a whole layer, decoded once per sweep. Two bytes per value and four per
/// block and bag.
pub(super) struct SlotCache {
    slots: Huge<u16>,
    /// Part of `runs` and first entry of every block.
    at: Vec<(u32, u32)>,
    runs: Vec<Vec<u32>>,
}

impl SlotCache {
    pub fn new(layer: &FieldChainLayer, numbering: &Numbering) -> Result<Self> {
        let blocks = layer.metas.len();
        let mut slots = Huge::<u16>::zeroed(layer.total_states as usize)?;
        let mut at = vec![(0, 0); blocks];
        let step = (blocks / (8 * rayon::current_num_threads())).clamp(1, 4096);
        let mut jobs = Vec::new();
        let mut rest = &mut slots[..];
        for (part, (metas, at)) in layer
            .metas
            .chunks(step)
            .zip(at.chunks_mut(step))
            .enumerate()
        {
            let n = metas.iter().map(|m| m.count as usize).sum();
            let (now, later) = std::mem::take(&mut rest).split_at_mut(n);
            rest = later;
            jobs.push((part, now, at));
        }
        let groups = numbering.slot.len();
        let runs = jobs
            .into_par_iter()
            .map(|(part, slots, at)| -> Result<Vec<u32>> {
                let (mut ids, mut raw, mut runs) = (Vec::new(), Vec::new(), Vec::new());
                let mut one = Vec::new();
                let mut done = 0;
                for (i, at) in at.iter_mut().enumerate() {
                    decode_ids(layer, part * step + i, groups, &mut ids, &mut raw)?;
                    *at = (part as u32, u32::try_from(runs.len())?);
                    one.clear();
                    numbering.runs(&ids, &mut one, &mut runs);
                    slots[done..done + one.len()].copy_from_slice(&one);
                    done += one.len();
                }
                Ok(runs)
            })
            .collect::<Result<_>>()?;
        Ok(Self { slots, at, runs })
    }
}

/// One edge with a surviving target. Slots and values are sorted by bag.
struct Offer<'a> {
    slots: &'a [u16],
    values: &'a [f32],
    runs: &'a [u32],
    /// First table entry of the placed piece.
    part: usize,
    code: u64,
}

/// Entries of one target at one bag.
#[derive(Clone, Copy, Default)]
struct Hit {
    from: u32,
    to: u32,
    offer: u16,
    bag: u16,
}

/// Groups of the current field with the same bag.
#[derive(Clone, Copy)]
struct Row {
    from: u32,
    to: u32,
    bag: u8,
    /// Surviving states per reveal.
    alive: [u32; 7],
}

/// Per-thread buffers.
pub(super) struct Scratch {
    table: Huge<u64>,
    stamp: u64,
    ids: Vec<u32>,
    starts: Vec<(u32, u32)>,
    masks: Vec<u8>,
    rows: Vec<Row>,
    /// Table entries per group for the first and for the second action.
    actions: [Vec<u32>; 2],
    sums: Vec<f32>,
    codes: Vec<u16>,
    found: Vec<Hit>,
    hits: Vec<Hit>,
    // Targets of the current field unless they are cached for the whole layer.
    slots: Vec<u16>,
    runs: Vec<u32>,
    values: Vec<f32>,
    raw: Vec<u8>,
    pending: [Vec<u8>; 2],
}

impl Scratch {
    fn new() -> Result<Self> {
        Ok(Self {
            table: Huge::zeroed(TABLE)?,
            stamp: 0,
            ids: Vec::new(),
            starts: Vec::new(),
            masks: Vec::new(),
            rows: Vec::new(),
            actions: Default::default(),
            sums: Vec::new(),
            codes: Vec::new(),
            found: Vec::new(),
            hits: Vec::new(),
            slots: Vec::new(),
            runs: Vec::new(),
            values: Vec::new(),
            raw: Vec::new(),
            pending: Default::default(),
        })
    }
}

thread_local! { static SCRATCH: RefCell<Option<Scratch>> = const { RefCell::new(None) }; }

/// Contiguous output, written in pieces that are small enough to stay in cache.
struct Sink<'a> {
    file: &'a File,
    at: u64,
    end: u64,
    pending: Vec<u8>,
}

impl Sink<'_> {
    const LIMIT: usize = 1 << 18;

    fn flush(&mut self) -> Result<()> {
        write_all_at_file(self.file, &self.pending, self.at)?;
        self.at += self.pending.len() as u64;
        self.pending.clear();
        Ok(())
    }

    fn add<T: Plain>(&mut self, items: &[T]) -> Result<()> {
        // SAFETY: plain numbers without padding, viewed as bytes. These kernels are only
        // selected on little-endian machines.
        let bytes = unsafe {
            std::slice::from_raw_parts(items.as_ptr().cast::<u8>(), std::mem::size_of_val(items))
        };
        if self.pending.len() + bytes.len() > Self::LIMIT {
            self.flush()?;
        }
        if bytes.len() > Self::LIMIT {
            write_all_at_file(self.file, bytes, self.at)?;
            self.at += bytes.len() as u64;
        } else {
            self.pending.extend_from_slice(bytes);
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<u8>> {
        self.flush()?;
        ensure!(self.at == self.end, "incomplete output");
        Ok(self.pending)
    }
}

/// Compact values and optionally the policy of a range of fields.
pub(super) struct Sinks<'a> {
    values: Sink<'a>,
    policy: Option<Sink<'a>>,
    compact: &'a [FieldChainBlockMeta],
}

impl Sinks<'_> {
    pub fn add(&mut self, bi: usize, values: &[f32], codes: &[u16]) -> Result<()> {
        let meta = &self.compact[bi];
        ensure!(
            values.len() == meta.count as usize,
            "group count mismatch at field {}",
            meta.field_id
        );
        self.values.add(values)?;
        match &mut self.policy {
            Some(policy) => policy.add(codes),
            None => Ok(()),
        }
    }

    /// Write the rest and return the buffers.
    pub fn finish(self) -> Result<[Vec<u8>; 2]> {
        let policy = self.policy.map(|p| p.finish()).transpose()?;
        Ok([self.values.finish()?, policy.unwrap_or_default()])
    }
}

/// Largest value and number of zeros among the surviving states.
#[derive(Default)]
struct Seen {
    top: u64,
    zeros: u64,
}

/// The states of a row that revealed the same piece.
struct States<'a> {
    actions: [&'a [u32]; 2],
    /// Member masks and the bit of this reveal, unless all states survive.
    masks: Option<(&'a [u8], u32)>,
    sums: &'a mut [f32],
    /// One entry per surviving state after a spare one. Empty without a policy.
    codes: &'a mut [u16],
}

/// Raise the slots of one part. The first run of a part at a bag only meets entries
/// with a smaller stamp.
#[inline(always)]
fn offer<const FIRST: bool>(part: &mut [u64; 1 << 16], slots: &[u16], values: &[f32], tag: u64) {
    for (&slot, &v) in slots.iter().zip(values) {
        // Negative values never win. Their bits are negative as integers too.
        let entry = tag | u64::from((v.to_bits() as i32).max(0) as u32) << 16;
        let at = &mut part[slot as usize];
        *at = if FIRST { entry } else { (*at).max(entry) };
    }
}

/// Back up one run of states. `floor` wins against entries of other bags.
#[inline(always)]
fn back_up<const POLICY: bool>(
    table: &[u64; TABLE],
    start: u32,
    run: States,
    floor: u64,
    seen: &mut Seen,
) {
    let States {
        actions,
        masks,
        sums,
        codes,
    } = run;
    let mut top = floor;
    // Backwards, so that a pruned state only writes to an entry that a surviving
    // state or an earlier run overwrites.
    let mut at = codes.len();
    for i in (0..sums.len()).rev() {
        let [a, b] = actions.map(|s| table[(start + s[i]) as usize & (TABLE - 1)]);
        let keep = masks.is_none_or(|(m, bit)| m[i] >> bit & 1 != 0);
        let best = if keep { a.max(b).max(floor) } else { floor };
        sums[i] += value_of(best);
        top = top.max(best);
        seen.zeros += u64::from(keep & (best == floor));
        if POLICY {
            codes[at - 1] = (NO_CODE - 1).wrapping_sub(best) as u16;
            at -= usize::from(keep);
        }
    }
    seen.top = seen.top.max(top & VALUE);
}

/// AVX-512 versions of the loops over entries, states and masks.
#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vbmi2")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("popcnt")
    }

    #[inline(always)]
    fn lanes(left: usize) -> u8 {
        u8::MAX >> (8 - left.min(8))
    }

    /// SAFETY: needs `available()`. Every slot is an index of `part`.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn offer<const FIRST: bool>(
        part: &mut [u64; 1 << 16],
        slots: &[u16],
        values: &[f32],
        tag: u64,
    ) {
        let base = part.as_mut_ptr().cast::<i64>();
        let tag = _mm512_set1_epi64(tag as i64);
        let n = slots.len().min(values.len());
        for i in (0..n).step_by(8) {
            let live = lanes(n - i);
            let slot = _mm_maskz_loadu_epi16(live, slots.as_ptr().add(i).cast());
            let slot = _mm256_cvtepu16_epi32(slot);
            let v = _mm256_maskz_loadu_epi32(live, values.as_ptr().add(i).cast());
            let v = _mm512_cvtepu32_epi64(_mm256_max_epi32(v, _mm256_setzero_si256()));
            let mut entry = _mm512_or_si512(tag, _mm512_slli_epi64::<16>(v));
            if !FIRST {
                let old = _mm512_mask_i32gather_epi64::<8>(entry, live, slot, base);
                entry = _mm512_max_epu64(old, entry);
            }
            // The slots of one target are distinct.
            _mm512_mask_i32scatter_epi64::<8>(base, live, slot, entry);
        }
    }

    /// SAFETY: needs `available()`. `start` plus any action is an index of `table`,
    /// and `codes` holds one spare entry and one entry per surviving state.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn back_up<const POLICY: bool>(
        table: &[u64; TABLE],
        start: u32,
        run: States,
        floor: u64,
        seen: &mut Seen,
    ) {
        let States {
            actions,
            masks,
            sums,
            codes,
        } = run;
        let base = table.as_ptr().add(start as usize).cast::<i64>();
        let floor = _mm512_set1_epi64(floor as i64);
        let flip = _mm_set1_epi16((NO_CODE - 1) as i16);
        let n = sums.len();
        assert!(actions.iter().all(|a| a.len() == n));
        let (mut top, mut zeros, mut at) = (floor, 0, 1);
        for i in (0..n).step_by(8) {
            let live = lanes(n - i);
            let keep = match masks {
                Some((m, bit)) => {
                    let m = _mm_maskz_loadu_epi8(live.into(), m[i..].as_ptr().cast());
                    _mm_test_epi8_mask(m, _mm_set1_epi8(1 << bit)) as u8
                }
                None => live,
            };
            let [a, b] = actions.map(|a| {
                let slot = _mm256_maskz_loadu_epi32(keep, a.as_ptr().add(i).cast());
                _mm512_mask_i32gather_epi64::<8>(floor, keep, slot, base)
            });
            let best = _mm512_max_epu64(_mm512_max_epu64(a, b), floor);
            let v = _mm512_maskz_cvtepi64_epi32(keep, _mm512_srli_epi64::<16>(best));
            let sum = sums.as_mut_ptr().add(i);
            let new = _mm256_add_ps(_mm256_maskz_loadu_ps(live, sum), _mm256_castsi256_ps(v));
            _mm256_mask_storeu_ps(sum, live, new);
            top = _mm512_max_epu64(top, best);
            zeros += _mm512_mask_cmpeq_epi64_mask(keep, best, floor).count_ones();
            if POLICY {
                let count = keep.count_ones() as usize;
                let code = _mm_sub_epi16(flip, _mm512_cvtepi64_epi16(best));
                let code = _mm_maskz_compress_epi16(keep, code);
                let out = codes[at..at + count].as_mut_ptr();
                _mm_mask_storeu_epi16(out.cast(), ((1u32 << count) - 1) as u8, code);
                at += count;
            }
        }
        seen.top = seen.top.max(_mm512_reduce_max_epu64(top) & VALUE);
        seen.zeros += u64::from(zeros);
    }

    /// Append the actions of `ids` in order.
    /// SAFETY: needs `available()`. The ids are indices of `packed`.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn expand(packed: &[u32], ids: &[u32], out: &mut [Vec<u32>; 2]) {
        let parts = _mm512_mullo_epi32(
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7),
            _mm512_set1_epi32(PART as i32),
        );
        let n = ids.len();
        out.iter_mut().for_each(|o| o.reserve(n + 16));
        for i in (0..n).step_by(16) {
            for &g in ids.iter().skip(i + 32).take(16) {
                prefetch(&packed[g as usize]);
            }
            let live = u16::MAX >> (16 - (n - i).min(16));
            let id = _mm512_maskz_loadu_epi32(live, ids.as_ptr().add(i).cast());
            let zero = _mm512_setzero_si512();
            let word = _mm512_mask_i32gather_epi32::<4>(zero, live, id, packed.as_ptr().cast());
            let start = _mm512_and_si512(word, _mm512_set1_epi32(0x1FFF));
            let words = [_mm512_srli_epi32::<13>(word), _mm512_srli_epi32::<21>(word)];
            for (out, action) in out.iter_mut().zip(words) {
                let pair = _mm512_and_si512(action, _mm512_set1_epi32(31));
                // Only the low four bits of an index count. Bit 3 of the piece is zero.
                let piece = _mm512_and_si512(_mm512_srli_epi32::<5>(action), _mm512_set1_epi32(7));
                let part = _mm512_permutexvar_epi32(piece, parts);
                let slot = _mm512_add_epi32(_mm512_add_epi32(start, pair), part);
                _mm512_storeu_si512(out.as_mut_ptr().add(i).cast(), slot);
            }
        }
        out.iter_mut().for_each(|o| o.set_len(n));
    }

    /// SAFETY: needs `available()`.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn count(masks: &[u8]) -> [u32; 8] {
        let mut counts = [0; 8];
        for m in masks.chunks(64) {
            let live = u64::MAX >> (64 - m.len());
            let m = _mm512_maskz_loadu_epi8(live, m.as_ptr().cast());
            for (bit, count) in counts.iter_mut().enumerate().take(7) {
                let one = _mm512_set1_epi8(1 << bit);
                *count += _mm512_test_epi8_mask(m, one).count_ones();
            }
        }
        counts
    }
}

/// Write the actions of all `ids` to two empty lists. `wide` promises that `wide()`
/// holds.
fn expand(packed: &[u32], ids: &[u32], out: &mut [Vec<u32>; 2], wide: bool) {
    debug_assert!(out.iter().all(|o| o.is_empty()));
    #[cfg(target_arch = "x86_64")]
    if wide {
        // SAFETY: promised by the caller, and the ids of a record are checked groups.
        return unsafe { wide::expand(packed, ids, out) };
    }
    let _ = wide;
    for (i, &g) in ids.iter().enumerate() {
        if let Some(&g) = ids.get(i + 24) {
            prefetch(&packed[g as usize]);
        }
        for (out, slot) in out.iter_mut().zip(unpack_actions(packed[g as usize])) {
            out.push(slot);
        }
    }
}

/// Number of masks with each bit. `wide` promises that `wide()` holds.
fn count(masks: &[u8], wide: bool) -> [u32; 8] {
    #[cfg(target_arch = "x86_64")]
    if wide {
        // SAFETY: promised by the caller.
        return unsafe { wide::count(masks) };
    }
    let _ = wide;
    // One byte counter per member.
    static SPREAD: [u64; 128] = {
        let mut t = [0; 128];
        let mut m = 0;
        while m < 128 {
            let mut bit = 0;
            while bit < 7 {
                t[m] |= (m as u64 >> bit & 1) << (8 * bit);
                bit += 1;
            }
            m += 1;
        }
        t
    };
    let mut counts = [0; 8];
    for part in masks.chunks(255) {
        let sum: u64 = part.iter().map(|&m| SPREAD[m as usize & 127]).sum();
        for (c, b) in counts.iter_mut().zip(sum.to_le_bytes()) {
            *c += u32::from(b);
        }
    }
    counts
}

/// Whether to use the AVX-512 loops, here and in [`super::late`]. `ZXCL_AVX512=0` turns
/// them off.
pub(super) fn wide() -> bool {
    #[cfg(target_arch = "x86_64")]
    return wide::available() && std::env::var("ZXCL_AVX512").as_deref() != Ok("0");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

impl LayerSweep<'_> {
    /// One greedy backup of `range` in a packed layer. Writes compact values and
    /// optionally the policy.
    pub(super) fn improve_rows(
        &self,
        range: Range<usize>,
        out_file: &File,
        policy_file: Option<&File>,
    ) -> Result<FullMdpChunkResult> {
        let blocks = range.len();
        let mut stats = FullMdpLayerStats::default();
        if range.is_empty() {
            return Ok(FullMdpChunkResult { stats, blocks });
        }
        SCRATCH.with_borrow_mut(|slot| {
            if slot.is_none() {
                *slot = Some(Scratch::new()?);
            }
            let w = slot.as_mut().unwrap();
            let pending = std::mem::take(&mut w.pending);
            let mut out = self.sinks(&range, out_file, policy_file, pending);
            for bi in range {
                match (policy_file.is_some(), self.wide) {
                    (true, true) => self.improve_field::<true, true>(w, bi, &mut stats)?,
                    (true, false) => self.improve_field::<true, false>(w, bi, &mut stats)?,
                    (false, true) => self.improve_field::<false, true>(w, bi, &mut stats)?,
                    (false, false) => self.improve_field::<false, false>(w, bi, &mut stats)?,
                }
                out.add(bi, &w.sums, &w.codes[1..])?;
            }
            w.pending = out.finish()?;
            Ok(FullMdpChunkResult { stats, blocks })
        })
    }

    /// Outputs for a nonempty range of fields. `pending` are buffers to reuse.
    pub(super) fn sinks<'b>(
        &'b self,
        range: &Range<usize>,
        out_file: &'b File,
        policy_file: Option<&'b File>,
        pending: [Vec<u8>; 2],
    ) -> Sinks<'b> {
        let [mut a, mut b] = pending;
        a.clear();
        b.clear();
        let compact = &self.mode.compact(self.k).metas;
        let sink = |file, metas: &[FieldChainBlockMeta], bytes: u64, pending| {
            let last = &metas[range.end - 1];
            Sink {
                file,
                at: bytes * metas[range.start].chain_offset,
                end: bytes * (last.chain_offset + u64::from(last.count)),
                pending,
            }
        };
        Sinks {
            values: sink(out_file, compact, 4, a),
            policy: policy_file.map(|f| sink(f, &self.cur.metas, 2, b)),
            compact,
        }
    }

    /// Leaves the compact values in `sums` and the policy codes, after a spare entry,
    /// in `codes`.
    fn improve_field<const POLICY: bool, const WIDE: bool>(
        &self,
        w: &mut Scratch,
        bi: usize,
        stats: &mut FullMdpLayerStats,
    ) -> Result<()> {
        let numbering = &self.actions.numbering;
        let meta = &self.cur.metas[bi];
        let field = meta.field_id;
        // Edges with a surviving target.
        struct Edge {
            part: usize,
            code: u64,
            // None for the terminal, else block, first value and length.
            block: Option<(usize, usize, usize)>,
            // Where the block starts in the local buffers.
            local: [usize; 3],
        }
        let mut edges: Vec<Edge> = Vec::new();
        w.slots.clear();
        w.runs.clear();
        w.values.clear();
        for p in 0..PIECE_COUNT {
            for (ei, &target) in self.graph.edges(field, p as u8).iter().enumerate() {
                let local = [w.slots.len(), w.runs.len(), w.values.len()];
                let block = if self.terminal_field == Some(target) {
                    None
                } else {
                    let Some(next) = &self.next else { continue };
                    let block = next.block[target as usize];
                    if block == NO_BLOCK {
                        continue;
                    }
                    let block = block as usize;
                    let m = &next.layer.metas[block];
                    let (at, len) = (m.chain_offset as usize, m.count as usize);
                    if next.slots.is_none() {
                        let groups = self.actions.groups;
                        decode_ids(next.layer, block, groups, &mut w.ids, &mut w.raw)?;
                        numbering.runs(&w.ids, &mut w.slots, &mut w.runs);
                    }
                    if let Some(file) = &next.file {
                        w.raw.resize(4 * len, 0);
                        read_exact_at_file(file, &mut w.raw, 4 * at as u64)?;
                        let le = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
                        w.values.extend(w.raw.chunks_exact(4).map(le));
                    }
                    Some((block, at, len))
                };
                edges.push(Edge {
                    part: p * PART,
                    code: NO_CODE - 1 - (p << 8 | ei) as u64,
                    block,
                    local,
                });
            }
        }
        let offers: Vec<Offer> = edges
            .iter()
            .map(|e| {
                let (Some((block, at, len)), Some(next)) = (e.block, &self.next) else {
                    return Offer {
                        slots: &numbering.slot,
                        values: self.terminal,
                        runs: &numbering.all,
                        part: e.part,
                        code: e.code,
                    };
                };
                let (slots, runs) = match &next.slots {
                    Some(c) => {
                        let (part, run) = c.at[block];
                        (
                            &c.slots[at..at + len],
                            &c.runs[part as usize][run as usize..],
                        )
                    }
                    None => (&w.slots[e.local[0]..][..len], &w.runs[e.local[1]..]),
                };
                Offer {
                    slots,
                    values: match &next.file {
                        None => &next.values[at..at + len],
                        Some(_) => &w.values[e.local[2]..][..len],
                    },
                    runs,
                    part: e.part,
                    code: e.code,
                }
            })
            .collect();

        // Rows of the field and the slots of both actions of every group, relative to
        // the start of the row.
        let packed = self.cur.packed.as_ref().context("expected packed layer")?;
        let partial = packed.rows(
            bi,
            meta,
            &numbering.first,
            WIDE,
            &mut w.ids,
            &mut w.starts,
            &mut w.masks,
        )?;
        let n = w.ids.len();
        w.actions.iter_mut().for_each(|a| a.clear());
        expand(&numbering.actions, &w.ids, &mut w.actions, WIDE);
        w.rows.clear();
        let mut row_of = [u8::MAX; 128];
        let mut bags = [0u64; 2];
        for (i, &(from, b)) in w.starts.iter().enumerate() {
            let to = w.starts.get(i + 1).map_or(n as u32, |r| r.0);
            let bag = numbering.bags[b as usize];
            let counts = if partial {
                count(&w.masks[from as usize..to as usize], WIDE)
            } else {
                [to - from; 8]
            };
            let mut alive = [0; 7];
            for (&(r, next), &count) in numbering.reveals[bag as usize].iter().zip(&counts) {
                alive[usize::from(r)] = count;
                bags[usize::from(next / 64) & 1] |= u64::from(count != 0) << (next % 64);
            }
            row_of[bag as usize] = i as u8;
            w.rows.push(Row {
                from,
                to,
                bag,
                alive,
            });
        }

        let mut bags = u128::from(bags[1]) << 64 | u128::from(bags[0]);
        // The runs of all targets at the bags this field needs, sorted by bag.
        let mut need = [0u8; 128];
        for (need, &bag) in need.iter_mut().zip(&numbering.bags) {
            *need = (bags >> bag & 1) as u8;
        }
        let mut heads = [0u32; 129];
        let mut len = 0;
        for (i, o) in offers.iter().enumerate() {
            if w.found.len() < len + BAGS {
                w.found.resize(2 * (len + BAGS), Hit::default());
            }
            let mut run = o.runs[0];
            for &end in &o.runs[1..] {
                let bag = run >> RUN_SHIFT;
                let wanted = need[bag as usize & 127];
                w.found[len] = Hit {
                    from: run & ((1 << RUN_SHIFT) - 1),
                    to: end & ((1 << RUN_SHIFT) - 1),
                    offer: i as u16,
                    bag: bag as u16,
                };
                len += usize::from(wanted);
                heads[(bag as usize & 127) + 1] += u32::from(wanted);
                run = end;
                if end >> RUN_SHIFT == LAST {
                    break;
                }
            }
        }
        for b in 0..128 {
            heads[b + 1] += heads[b];
        }
        let mut fill = heads;
        w.hits.clear();
        w.hits.resize(len, Hit::default());
        for h in &w.found[..len] {
            let at = &mut fill[h.bag as usize & 127];
            w.hits[*at as usize] = *h;
            *at += 1;
        }
        let hits = &w.hits;
        // The entries come from all over the next layer, so fetch them one bag ahead.
        let fetch = |bag: usize| {
            let b = numbering.position[bag] as usize;
            let range = heads[b] as usize..heads[b + 1] as usize;
            for h in &hits[range.clone()] {
                let o = &offers[h.offer as usize];
                let run = h.from as usize..h.to as usize;
                let (slots, values) = (&o.slots[run.clone()], &o.values[run]);
                slots.chunks(32).for_each(|c| prefetch(&c[0]));
                values.chunks(16).for_each(|c| prefetch(&c[0]));
                slots.last().into_iter().for_each(prefetch);
                values.last().into_iter().for_each(prefetch);
            }
            range
        };

        w.sums.clear();
        w.sums.resize(n, 0.0);
        w.codes.clear();
        w.codes
            .resize(if POLICY { meta.count as usize + 1 } else { 1 }, 0);
        let table: &mut [u64; TABLE] = (&mut w.table[..]).try_into().expect("fixed table size");
        let mut seen = Seen::default();
        let mut end = meta.count as usize + 1;
        let highest = |bags: u128| 127 - bags.leading_zeros() as usize;
        let mut ahead = if bags != 0 {
            fetch(highest(bags))
        } else {
            0..0
        };
        // Descending bags visit the reveals of a group in ascending order, which is the
        // order of the reference sum, and the chains from last to first.
        while bags != 0 {
            let bag = highest(bags);
            bags ^= 1 << bag;
            let now = std::mem::replace(
                &mut ahead,
                if bags != 0 {
                    fetch(highest(bags))
                } else {
                    0..0
                },
            );
            w.stamp += 1;
            if w.stamp > STAMPS {
                table.fill(0);
                w.stamp = 1;
            }
            let stamp = w.stamp << 48;
            let mut last = usize::MAX;
            for h in &hits[now] {
                let o = &offers[h.offer as usize];
                let run = h.from as usize..h.to as usize;
                let (slots, values) = (&o.slots[run.clone()], &o.values[run]);
                let first = std::mem::replace(&mut last, o.part) != o.part;
                let part = (&mut table[o.part..o.part + (1 << 16)]).try_into().unwrap();
                let tag = stamp | o.code;
                #[cfg(target_arch = "x86_64")]
                if WIDE {
                    // SAFETY: WIDE implies the CPU features and slots are 16 bits.
                    unsafe {
                        if first {
                            wide::offer::<true>(part, slots, values, tag);
                        } else {
                            wide::offer::<false>(part, slots, values, tag);
                        }
                    }
                    continue;
                }
                if first {
                    offer::<true>(part, slots, values, tag);
                } else {
                    offer::<false>(part, slots, values, tag);
                }
            }
            for r in (0..7u8).rev() {
                // Rows from which this reveal leads to this bag.
                let Some(from) = reverse_bag(bag as u8, r) else {
                    continue;
                };
                let Some(row) = w.rows.get(row_of[from as usize] as usize) else {
                    continue;
                };
                let alive = row.alive[r as usize] as usize;
                if alive == 0 {
                    continue;
                }
                let range = row.from as usize..row.to as usize;
                let whole = alive == range.len();
                let run = States {
                    actions: w.actions.each_ref().map(|a| &a[range.clone()]),
                    masks: (!whole)
                        .then(|| (&w.masks[range.clone()], (from >> r).count_ones() - 1)),
                    sums: &mut w.sums[range],
                    codes: if POLICY {
                        &mut w.codes[end - alive - 1..end]
                    } else {
                        &mut []
                    },
                };
                end -= alive;
                let start = u32::from(numbering.child[from as usize][r as usize]);
                let floor = stamp | NO_CODE;
                #[cfg(target_arch = "x86_64")]
                if WIDE {
                    // SAFETY: WIDE implies the CPU features. All actions of a row stay
                    // within their part when moved by `start`.
                    unsafe { wide::back_up::<POLICY>(table, start, run, floor, &mut seen) };
                    continue;
                }
                back_up::<POLICY>(table, start, run, floor, &mut seen);
            }
        }
        ensure!(end == 1, "state count changed at field {field}");

        numbering.scale(&w.starts, &mut w.sums, self.gamma, stats, WIDE);
        stats.total_states += u64::from(meta.count);
        stats.nonzero += u64::from(meta.count) - seen.zeros;
        stats.max_v = stats.max_v.max(value_of(seen.top));
        if self.has_terminal(field) {
            let mut qids = Vec::new();
            self.cur
                .read_block_chains_into_with_buf(bi, &mut qids, &mut w.raw);
            self.count_terminal(field, &qids, stats);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_qforward_graph, enumerate_qstates, enumerate_states};

    /// Every action of every chain reads the slot of the group it leads to, and the
    /// states of all rows are consecutive chains.
    #[test]
    fn rows_follow_all_transitions() -> Result<()> {
        let index = enumerate_qstates(&enumerate_states());
        let groups = Groups::new(&index)?;
        let qfwd = build_qforward_graph(&index);
        let map = Mapping::init(&index);
        let n = Numbering::new(&index, &groups)?;
        let bag_of = |g: usize| n.bags[n.first[1..].partition_point(|&f| f as usize <= g)];
        for (g, set) in map.sets.iter().enumerate() {
            let bag = usize::from(bag_of(g));
            let members = &set.ids[..set.full.count_ones() as usize];
            assert_eq!(members.len(), n.reveals[bag].len());
            for (&q, &(r, next)) in members.iter().zip(&n.reveals[bag]) {
                let start = u32::from(n.child[bag][usize::from(r)]);
                let mut want = Vec::new();
                for p in 0..PIECE_COUNT {
                    if let Some(record) = qfwd.records_for(q, p as u8).first() {
                        let child = groups.id(record.child_qid) as usize;
                        assert_eq!(bag_of(child), next);
                        want.push((p * PART) as u32 + u32::from(n.slot[child]) - start);
                    }
                }
                // The same piece twice is listed twice.
                want.resize(2, want[0]);
                assert_eq!(unpack_actions(n.actions[g])[..], want[..], "chain {q}");
            }
        }
        let mut chain = 0;
        for bag in 1..128u8 {
            for r in 0..7 {
                let Some(from) = reverse_bag(bag, r) else {
                    continue;
                };
                let row = usize::from(n.position(from));
                let member = (from >> r).count_ones() as usize - 1;
                for g in n.first[row]..n.first[row + 1] {
                    assert_eq!(map.sets[g as usize].ids[member], chain);
                    chain += 1;
                }
            }
        }
        assert_eq!(chain as usize, index.states.len());
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vector_loops_match_scalar_loops() {
        if !wide::available() {
            return;
        }
        let mut seed = 3u64;
        let mut random = move |n: u64| {
            seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            (seed >> 33) % n
        };
        let mut tables = [vec![0u64; TABLE], vec![0u64; TABLE]];
        for round in 1..200u64 {
            let stamp = round << 48;
            for edge in 0..3 {
                let part = random(3) as usize * PART;
                let mut slots: Vec<u16> = (0..random(90)).map(|_| random(300) as u16).collect();
                slots.sort_unstable();
                slots.dedup();
                let value = |_: &u16| [-1.5, 0.0, 2.5, 7.0][random(4) as usize];
                let values: Vec<f32> = slots.iter().map(value).collect();
                let tag = stamp | (NO_CODE - 1 - edge);
                let [a, b] = &mut tables;
                let a = (&mut a[part..part + (1 << 16)]).try_into().unwrap();
                let b = (&mut b[part..part + (1 << 16)]).try_into().unwrap();
                // SAFETY: checked above.
                if edge == 0 {
                    offer::<true>(a, &slots, &values, tag);
                    unsafe { wide::offer::<true>(b, &slots, &values, tag) };
                } else {
                    offer::<false>(a, &slots, &values, tag);
                    unsafe { wide::offer::<false>(b, &slots, &values, tag) };
                }
            }
            assert!(tables[0] == tables[1]);
            let n = random(70) as usize;
            let slot = |random: &mut dyn FnMut(u64) -> u64| {
                (random(3) as usize * PART) as u32 + random(250) as u32
            };
            let mut list = || -> Vec<u32> { (0..n).map(|_| slot(&mut random)).collect() };
            let actions = [list(), list()];
            let masks: Vec<u8> = (0..n).map(|_| random(128) as u8).collect();
            let some = random(2) == 0;
            let bit = random(7) as u32;
            let alive = masks
                .iter()
                .filter(|&&m| !some || m >> bit & 1 != 0)
                .count();
            let start = random(40) as u32;
            let run = |sums, codes| States {
                actions: actions.each_ref().map(|a| &a[..]),
                masks: some.then_some((&masks[..], bit)),
                sums,
                codes,
            };
            let mut sums = [vec![1f32; n], vec![1f32; n]];
            let mut codes = [vec![0u16; alive + 1], vec![0u16; alive + 1]];
            let mut seen = [Seen::default(), Seen::default()];
            let table: &[u64; TABLE] = tables[0][..].try_into().unwrap();
            let ([s, t], [c, d]) = (&mut sums, &mut codes);
            back_up::<true>(table, start, run(s, c), stamp | NO_CODE, &mut seen[0]);
            // SAFETY: checked above.
            unsafe {
                wide::back_up::<true>(table, start, run(t, d), stamp | NO_CODE, &mut seen[1])
            };
            assert_eq!(sums[0], sums[1]);
            assert_eq!(codes[0][1..], codes[1][1..]);
            assert_eq!(seen[0].top, seen[1].top);
            assert_eq!(seen[0].zeros, seen[1].zeros);
            assert_eq!(count(&masks, false), count(&masks, true));
            let packed: Vec<u32> = (0..500)
                .map(|_| {
                    let mut action = || (random(7) as u8, random(28) as u8);
                    let both = [action(), action()];
                    pack_actions(random(210) as usize * PAIRS, both)
                })
                .collect();
            let ids: Vec<u32> = (0..n).map(|_| random(500) as u32).collect();
            let mut out = [<[Vec<u32>; 2]>::default(), Default::default()];
            expand(&packed, &ids, &mut out[0], false);
            expand(&packed, &ids, &mut out[1], true);
            assert_eq!(out[0], out[1]);
        }
    }
}
