//! Field-at-a-time Bellman kernels for the compact afterstate layers.
//!
//! The value of placing piece p depends only on (field, p, group of the first
//! reveal child), never on the parent chain itself. For every field we therefore
//! build one table best[p][group] = max over edges of W(target, group) by
//! streaming each target block once. A state is then two table reads. The
//! per-state kernels instead probe a block cache and search its group list for
//! every (state, edge) pair.
//!
//! Values and policies are bit-identical to the per-state kernels: edges are
//! visited in graph order with a strict comparison, the lower placed piece wins
//! ties, and reveal children are summed in the same order.
//!
//! Greedy sweeps of packed layers use two faster kernels with the same result:
//! [`rows`] for all layers and [`late`] for layers 5 to 8. The code in this file
//! remains for the boundary, unpacked layers, winner bits and stored policies.
use crate::afterstate::{Afterstate, Fold};
use crate::graph::{FieldGraph, FieldId, EMPTY_FIELD_ID};
use crate::groups::Groups;
use crate::huge::{Huge, Plain};
use crate::layer_store::{FieldChainBlockMeta, FieldChainLayer};
use crate::packed::Mapping;
use crate::qstate::QStateIndex;
use crate::{
    append_block_output_and_maybe_flush, append_block_output_and_maybe_flush_stride,
    flush_chunk_output, read_exact_at_file, write_all_at_file, FullMdpChunkResult,
    FullMdpLayerStats, QForwardGraph, SharedF32Out, NUM_FIELDS, PIECE_COUNT, POLICY_NONE_U16,
};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::cell::RefCell;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};

mod late;
mod rows;
mod structures;
pub(crate) use late::Late;
use rows::{Numbering, SlotCache};

// A slot is `(placed + 1) << 18 | group`. Slot 0 always holds zero and stands
// for a missing action.
const PIECE_SHIFT: u32 = 18;
const SLOTS: usize = 8 << PIECE_SHIFT;
const NONE: u32 = 0;
const BANK: usize = 1 << 16;
const NO_BLOCK: u32 = u32::MAX;
const UNSET: u16 = u16::MAX;

/// A table over all slots. Masked and 16-bit bank indexing need no bounds checks.
struct Table<T>(Huge<T>);

impl<T: Plain> Table<T> {
    fn new(v: T) -> Result<Self> {
        let mut table = Huge::zeroed(SLOTS)?;
        table.fill(v);
        Ok(Self(table))
    }
    #[inline(always)]
    fn all(&self) -> &[T; SLOTS] {
        self.0[..].try_into().expect("fixed table size")
    }
    #[inline(always)]
    fn at(&self, slot: u32) -> T {
        self.all()[slot as usize & (SLOTS - 1)]
    }
    #[inline(always)]
    fn at_mut(&mut self, slot: u32) -> &mut T {
        &mut self.0[slot as usize]
    }
    #[inline(always)]
    fn bank(&mut self, p: usize, b: usize) -> &mut [T; BANK] {
        let from = ((p + 1) << PIECE_SHIFT) + b * BANK;
        (&mut self.0[from..from + BANK]).try_into().unwrap()
    }
    fn piece(&mut self, p: usize, groups: usize) -> &mut [T] {
        let from = (p + 1) << PIECE_SHIFT;
        &mut self.0[from..from + groups]
    }
}

/// The (at most two) actions of every chain, lower placed piece first.
pub(crate) struct Actions {
    groups: usize,
    by_qid: Vec<[u32; 2]>,
    // 16 slots per group: first, then second action of its members in ascending
    // order, padded with NONE.
    rows: Huge<u32>,
    // 8 qids per group. Unused entries point one past the last qid.
    members: Huge<u32>,
    widths: Vec<u8>,
    numbering: Numbering,
}

impl Actions {
    pub fn new(
        index: &QStateIndex,
        groups: &Groups,
        qfwd: &QForwardGraph,
        map: &Mapping,
    ) -> Result<Self> {
        assert!(groups.len() <= 1 << PIECE_SHIFT);
        let qids = groups.by_qid.len();
        let by_qid: Vec<[u32; 2]> = (0..qids as u32)
            .map(|q| {
                let mut row = [NONE; 2];
                let mut used = 0;
                for p in 0..PIECE_COUNT as u32 {
                    if let Some(first) = qfwd.records_for(q, p as u8).first() {
                        row[used] = (p + 1) << PIECE_SHIFT | groups.id(first.child_qid);
                        used += 1;
                    }
                }
                row
            })
            .collect();
        let mut rows = Huge::<u32>::zeroed(16 * groups.len())?;
        let mut members = Huge::<u32>::zeroed(8 * groups.len())?;
        members.fill(qids as u32);
        for (g, set) in map.sets.iter().enumerate() {
            for (r, &q) in set.ids[..set.full.count_ones() as usize].iter().enumerate() {
                [rows[16 * g + r], rows[16 * g + 8 + r]] = by_qid[q as usize];
                members[8 * g + r] = q;
            }
        }
        Ok(Self {
            groups: groups.len(),
            by_qid,
            rows,
            members,
            widths: groups.widths.clone(),
            numbering: Numbering::new(index, groups)?,
        })
    }

    #[inline(always)]
    fn row(&self, g: usize) -> &[u32; 16] {
        self.rows[16 * g..16 * g + 16].try_into().unwrap()
    }

    #[inline(always)]
    fn ids(&self, g: usize) -> &[u32; 8] {
        self.members[8 * g..8 * g + 8].try_into().unwrap()
    }

    /// Terminal contribution per group, from the per-chain table.
    pub fn terminal(&self, table: &[[f32; 7]]) -> Vec<f32> {
        let mut out = vec![0.0; self.groups];
        for (row, actions) in table.iter().zip(&self.by_qid) {
            for &slot in actions.iter().filter(|&&s| s != NONE) {
                let p = slot >> PIECE_SHIFT;
                out[(slot - (p << PIECE_SHIFT)) as usize] = row[p as usize - 1];
            }
        }
        out
    }
}

/// Sorted group IDs split into runs that share their upper bits.
#[derive(Clone, Copy)]
struct Ids<'a> {
    low: &'a [u16],
    cut: [u32; 3],
}

impl Ids<'_> {
    #[inline(always)]
    fn runs(&self) -> [(usize, Range<usize>); 4] {
        let [a, b, c] = self.cut.map(|x| x as usize);
        [(0, 0..a), (1, a..b), (2, b..c), (3, c..self.low.len())]
    }
}

fn split_ids(ids: &[u32], low: &mut [u16]) -> [u32; 3] {
    for (d, &g) in low.iter_mut().zip(ids) {
        *d = g as u16;
    }
    [1, 2, 3].map(|b| ids.partition_point(|&g| (g as usize) < b * BANK) as u32)
}

/// Decoded group IDs of a whole layer. Two bytes per value, built once per
/// sweep, instead of decoding a block again for each of its parents.
struct IdCache {
    low: Huge<u16>,
    cut: Vec<[u32; 3]>,
}

impl IdCache {
    fn new(layer: &FieldChainLayer, groups: usize) -> Result<Self> {
        let blocks = layer.metas.len();
        let mut low = Huge::<u16>::zeroed(layer.total_states as usize)?;
        let mut cut = vec![[0u32; 3]; blocks];
        let step = (blocks / (8 * rayon::current_num_threads())).clamp(1, 4096);
        let mut jobs = Vec::new();
        let (mut rest, mut cuts) = (&mut low[..], cut.as_mut_slice());
        for from in (0..blocks).step_by(step) {
            let range = from..(from + step).min(blocks);
            let n: usize = layer.metas[range.clone()]
                .iter()
                .map(|m| m.count as usize)
                .sum();
            let (a, b) = std::mem::take(&mut rest).split_at_mut(n);
            let (c, d) = std::mem::take(&mut cuts).split_at_mut(range.len());
            (rest, cuts) = (b, d);
            jobs.push((range, a, c));
        }
        jobs.into_par_iter()
            .try_for_each(|(range, mut low, cut)| -> Result<()> {
                let (mut ids, mut raw) = (Vec::new(), Vec::new());
                for (bi, cut) in range.zip(cut) {
                    decode_ids(layer, bi, groups, &mut ids, &mut raw)?;
                    let (now, later) = low.split_at_mut(ids.len());
                    *cut = split_ids(&ids, now);
                    low = later;
                }
                Ok(())
            })?;
        Ok(Self { low, cut })
    }
}

fn decode_ids(
    layer: &FieldChainLayer,
    bi: usize,
    groups: usize,
    ids: &mut Vec<u32>,
    raw: &mut Vec<u8>,
) -> Result<()> {
    ids.clear();
    if let Some(packed) = &layer.packed {
        packed.group_ids(bi, ids)?;
    } else {
        layer.read_block_chains_into_with_buf(bi, ids, raw);
    }
    ensure!(
        ids.len() == layer.metas[bi].count as usize
            && ids.windows(2).all(|w| w[0] < w[1])
            && ids.last().is_some_and(|&g| (g as usize) < groups),
        "invalid group list at field {}",
        layer.metas[bi].field_id
    );
    Ok(())
}

/// A target block that has been written to `best` and must be undone.
struct Span {
    placed: usize,
    block: usize,
    cut: [u32; 3],
    // Start in Work::low when the layer has no IdCache.
    local: usize,
    len: usize,
}

/// Per-thread buffers. `best` is zero between fields.
struct Work {
    best: Table<f32>,
    // Edge that produced `best`. UNSET before each field of `evaluate`.
    edge: Table<u16>,
    stale_edges: bool,
    ids: Vec<u32>,
    low: Vec<u16>,
    spans: Vec<Span>,
    full: [bool; PIECE_COUNT],
    // All ones for piece p at p + 1 if any target survives, else zero.
    active: [u32; 8],
    // Current block as group << 8 | member mask.
    list: Vec<u32>,
    vals: Vec<f32>,
    raw: Vec<u8>,
    qids: Vec<u32>,
    out: Vec<u8>,
    codes: Vec<u8>,
    code_of: Vec<u16>,
    marks: Vec<u64>,
    occupied: Vec<u64>,
    picks: Vec<u32>,
    bits: Bits,
    // Set while a field is in flight, so an error cannot leak stale entries.
    dirty: bool,
}

impl Work {
    fn new(qids: usize) -> Result<Self> {
        Ok(Self {
            best: Table::new(0.0)?,
            edge: Table::new(UNSET)?,
            stale_edges: false,
            ids: Vec::new(),
            low: Vec::new(),
            spans: Vec::new(),
            full: [false; PIECE_COUNT],
            active: [0; 8],
            list: Vec::new(),
            vals: Vec::new(),
            raw: Vec::new(),
            qids: Vec::new(),
            out: Vec::new(),
            codes: Vec::new(),
            code_of: vec![POLICY_NONE_U16; qids + 1],
            marks: vec![0; (qids + 1).div_ceil(64)],
            occupied: vec![0; (qids + 1).div_ceil(4096)],
            picks: Vec::new(),
            bits: Bits::default(),
            dirty: false,
        })
    }

    fn begin(&mut self) {
        if std::mem::replace(&mut self.dirty, true) {
            self.best.0.fill(0.0);
            self.marks.fill(0);
            self.occupied.fill(0);
            self.stale_edges = true;
        }
        self.low.clear();
        self.spans.clear();
        self.full = [false; PIECE_COUNT];
        self.active = [0; 8];
        self.out.clear();
    }

    /// Undo every write to `best`.
    fn finish(&mut self, cache: Option<(&FieldChainLayer, &IdCache)>, groups: usize) {
        for p in 0..PIECE_COUNT {
            if self.full[p] {
                self.best.piece(p, groups).fill(0.0);
            }
        }
        for s in self.spans.drain(..) {
            if self.full[s.placed] {
                continue;
            }
            let low = match cache {
                Some((layer, c)) => &c.low[layer.metas[s.block].chain_offset as usize..][..s.len],
                None => &self.low[s.local..s.local + s.len],
            };
            for (b, run) in (Ids { low, cut: s.cut }).runs() {
                let best = self.best.bank(s.placed, b);
                for &g in &low[run] {
                    best[g as usize] = 0.0;
                }
            }
        }
        self.dirty = false;
    }
}

thread_local! { static WORK: RefCell<Option<Work>> = const { RefCell::new(None) }; }

pub(crate) enum Values<'a> {
    Ram(&'a [f32]),
    Disk(&'a Path),
}

impl<'a> Values<'a> {
    pub fn pick(ram: Option<&'a [f32]>, path: Option<&'a Path>) -> Option<Self> {
        ram.map(Self::Ram).or(path.map(Self::Disk))
    }

    /// Whether pinned values plus two bytes per value of group IDs fit a limit.
    pub fn ids_fit(ram: Option<&[f32]>, limit: u64) -> bool {
        ram.is_some_and(|v| 6 * v.len() as u64 <= limit)
    }
}

struct Next<'a> {
    layer: &'a FieldChainLayer,
    // Block number of every field, NO_BLOCK if absent.
    block: Vec<u32>,
    // At most one of the two, for the kernels in this file or for `rows`.
    ids: Option<IdCache>,
    slots: Option<SlotCache>,
    values: &'a [f32],
    file: Option<File>,
}

/// A greedy policy as winner bits, in the exact order the kernels consume them.
///
/// Per field: one bit per state (0 = lower placed piece), then for every placed
/// piece with two or more surviving targets one bit per target entry telling
/// whether that edge won its group. Every list starts on a byte boundary. Sizes
/// follow from the graph and the layer index, so no offsets are stored.
/// Within a group the members are in descending order. Layer 0 is in qid order.
pub(crate) struct Replay {
    offsets: Vec<u64>,
    map: Option<memmap2::Mmap>,
}

const REPLAY_MAGIC: &[u8; 8] = b"ZXCLPB01";
const REPLAY_HEADER: u64 = 32;

pub(crate) fn replay_path(dir: &Path, k: usize) -> PathBuf {
    dir.join(format!("layer{k}.policy.bits.bin"))
}

/// Little-endian bit stream.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    word: u64,
    used: u32,
}

impl Bits {
    #[inline(always)]
    fn push(&mut self, bit: bool, count: u32) {
        // `count` is zero or one, so skipped entries need no branch.
        self.word |= u64::from(bit) << self.used;
        self.used += count;
        if self.used == 64 {
            self.bytes.extend_from_slice(&self.word.to_le_bytes());
            (self.word, self.used) = (0, 0);
        }
    }
    fn align(&mut self) {
        let n = self.used.div_ceil(8) as usize;
        self.bytes.extend_from_slice(&self.word.to_le_bytes()[..n]);
        (self.word, self.used) = (0, 0);
    }
}

/// Everything needed to sweep one layer. Shared by all worker threads.
pub(crate) struct LayerSweep<'a> {
    mode: &'a Afterstate,
    actions: &'a Actions,
    k: usize,
    cur: &'a FieldChainLayer,
    graph: &'a FieldGraph,
    next: Option<Next<'a>>,
    terminal: &'a [f32],
    terminal_field: Option<FieldId>,
    gamma: f32,
    // `improve` goes row by row, with AVX-512 loops if `wide`, and without next-layer
    // values if `late` is set.
    by_row: bool,
    wide: bool,
    late: Option<&'a Late>,
}

/// One target of a field: terminal vector or a stored block.
struct Target<'b> {
    ids: Option<Ids<'b>>,
    vals: &'b [f32],
    // No earlier target of this piece has written to the table.
    first: bool,
}

impl<'a> LayerSweep<'a> {
    /// `None` unless the compact mode is active with the field kernels.
    /// `cache_ids` may hold two bytes per next-layer value in RAM. `greedy` prepares
    /// for `improve` without winner bits, otherwise for all other sweeps. `late` must
    /// be ready for layer k. A greedy sweep then needs no `next_values`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mode: Option<&'a Afterstate>,
        k: usize,
        full: &'a [FieldChainLayer],
        graph: &'a FieldGraph,
        terminal: &'a [f32],
        two_line_field: FieldId,
        next_values: Option<Values<'a>>,
        cache_ids: bool,
        greedy: bool,
        late: Option<&'a Late>,
        gamma: f32,
    ) -> Result<Option<Self>> {
        let Some((mode, actions)) = mode.and_then(|m| Some((m, m.actions.as_ref()?))) else {
            return Ok(None);
        };
        // The boundary has no groups, and unpacked layers have no rows.
        let by_row = greedy && k != 0 && full[k].packed.is_some() && cfg!(target_endian = "little");
        let late = late.filter(|late| by_row && late.ready(k));
        let next = if k < 9 && late.is_none() {
            let layer = mode.compact(k + 1);
            let mut block = vec![NO_BLOCK; NUM_FIELDS];
            for (i, m) in layer.metas.iter().enumerate() {
                block[m.field_id as usize] = i as u32;
            }
            let (values, file) = match next_values.context("missing next-layer values")? {
                Values::Ram(v) => {
                    ensure!(
                        v.len() as u64 == layer.total_states,
                        "next-layer value count mismatch"
                    );
                    (v, None)
                }
                Values::Disk(path) => {
                    let file = File::open(path)
                        .with_context(|| format!("failed to open {}", path.display()))?;
                    ensure!(
                        file.metadata()?.len() == 4 * layer.total_states,
                        "next-layer value size mismatch at {}",
                        path.display()
                    );
                    (&[][..], Some(file))
                }
            };
            Some(Next {
                layer,
                block,
                ids: (cache_ids && !by_row)
                    .then(|| IdCache::new(layer, actions.groups))
                    .transpose()?,
                slots: (cache_ids && by_row)
                    .then(|| SlotCache::new(layer, &actions.numbering))
                    .transpose()?,
                values,
                file,
            })
        } else {
            None
        };
        Ok(Some(Self {
            mode,
            actions,
            k,
            cur: &full[k],
            graph,
            next,
            terminal,
            terminal_field: match k {
                4 => Some(two_line_field),
                9 => Some(EMPTY_FIELD_ID),
                _ => None,
            },
            gamma,
            by_row,
            wide: by_row && rows::wide(),
            late,
        }))
    }

    /// Groups in a target that contributes to this layer, if any.
    fn live(&self, target: FieldId) -> Option<usize> {
        if self.terminal_field == Some(target) {
            return Some(self.terminal.len());
        }
        let next = self.next.as_ref()?;
        let bi = next.block[target as usize];
        (bi != NO_BLOCK).then(|| next.layer.metas[bi as usize].count as usize)
    }

    /// Placed pieces with several surviving targets, the ones that need edge bits.
    fn contested(&self, field: FieldId) -> [bool; PIECE_COUNT] {
        std::array::from_fn(|p| {
            let edges = self.graph.edges(field, p as u8);
            edges.len() > 1 && edges.iter().filter(|&&t| self.live(t).is_some()).count() > 1
        })
    }

    fn replay_layout(&self) -> Replay {
        let mut offsets: Vec<u64> = self
            .cur
            .metas
            .par_iter()
            .map(|m| {
                let mut bytes = (m.count as usize).div_ceil(8);
                for (p, _) in self
                    .contested(m.field_id)
                    .iter()
                    .enumerate()
                    .filter(|(_, &c)| c)
                {
                    let edges = self.graph.edges(m.field_id, p as u8);
                    bytes += edges
                        .iter()
                        .filter_map(|&t| self.live(t))
                        .map(|n| n.div_ceil(8))
                        .sum::<usize>();
                }
                bytes as u64
            })
            .collect();
        let mut at = REPLAY_HEADER;
        for x in &mut offsets {
            at += std::mem::replace(x, at);
        }
        offsets.push(at);
        Replay { offsets, map: None }
    }

    fn replay_header(&self, replay: &Replay) -> [u8; REPLAY_HEADER as usize] {
        let mut h = [0; REPLAY_HEADER as usize];
        h[..8].copy_from_slice(REPLAY_MAGIC);
        h[8..12].copy_from_slice(&(self.k as u32).to_le_bytes());
        h[12..16].copy_from_slice(&(self.cur.metas.len() as u32).to_le_bytes());
        h[16..24].copy_from_slice(&self.cur.total_states.to_le_bytes());
        h[24..].copy_from_slice(&replay.offsets.last().unwrap().to_le_bytes());
        h
    }

    /// Winner bits follow the group order, which needs every layer packed.
    pub fn can_replay(&self) -> bool {
        self.mode.packed()
    }

    /// Create an unpublished file for `improve`. `finish_replay` validates it.
    pub fn create_replay(&self, path: &Path) -> Result<(Replay, File)> {
        let replay = self.replay_layout();
        let file =
            File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
        file.set_len(*replay.offsets.last().unwrap())?;
        Ok((replay, file))
    }

    pub fn finish_replay(&self, replay: &Replay, file: &File) -> Result<()> {
        write_all_at_file(file, &self.replay_header(replay), 0)
    }

    pub fn open_replay(&self, path: &Path) -> Result<Replay> {
        let mut replay = self.replay_layout();
        let file =
            File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        // SAFETY: written once by `improve` and only read afterwards.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        ensure!(
            map.len() as u64 == *replay.offsets.last().unwrap()
                && map[..REPLAY_HEADER as usize] == self.replay_header(&replay),
            "{} is incomplete or belongs to another index",
            path.display()
        );
        replay.map = Some(map);
        Ok(replay)
    }

    fn with_work<T>(&self, f: impl FnOnce(&mut Work) -> Result<T>) -> Result<T> {
        WORK.with_borrow_mut(|slot| {
            if slot.is_none() {
                *slot = Some(Work::new(self.actions.by_qid.len())?);
            }
            f(slot.as_mut().unwrap())
        })
    }

    fn finish(&self, w: &mut Work) {
        let cache = self.next.as_ref();
        let cache = cache.and_then(|n| Some((n.layer, n.ids.as_ref()?)));
        w.finish(cache, self.actions.groups);
    }

    /// Call `f(tables, placed, edge index, target)` for every wanted edge with a
    /// surviving target, in graph order.
    fn targets(
        &self,
        w: &mut Work,
        field: FieldId,
        mut wanted: impl FnMut(usize, usize) -> bool,
        mut f: impl FnMut(&mut Table<f32>, &mut Table<u16>, usize, u16, Target<'_>),
    ) -> Result<()> {
        let groups = self.actions.groups;
        for p in 0..PIECE_COUNT {
            let mut listed = 0;
            for (ei, &target) in self.graph.edges(field, p as u8).iter().enumerate() {
                if !wanted(p, ei) {
                    continue;
                }
                let first = listed == 0 && !w.full[p];
                let (best, edge) = (&mut w.best, &mut w.edge);
                if self.terminal_field == Some(target) {
                    let t = Target {
                        ids: None,
                        vals: self.terminal,
                        first,
                    };
                    f(best, edge, p, ei as u16, t);
                    w.active[p + 1] = u32::MAX;
                    w.full[p] = true;
                    continue;
                }
                let Some(next) = &self.next else { continue };
                let bi = next.block[target as usize];
                if bi == NO_BLOCK {
                    continue;
                }
                let bi = bi as usize;
                let meta = &next.layer.metas[bi];
                let (at, len) = (meta.chain_offset as usize, meta.count as usize);
                let local = w.low.len();
                let ids = match &next.ids {
                    Some(c) => Ids {
                        low: &c.low[at..at + len],
                        cut: c.cut[bi],
                    },
                    None => {
                        decode_ids(next.layer, bi, groups, &mut w.ids, &mut w.raw)?;
                        w.low.resize(local + len, 0);
                        let cut = split_ids(&w.ids, &mut w.low[local..]);
                        Ids {
                            low: &w.low[local..],
                            cut,
                        }
                    }
                };
                let vals = match &next.file {
                    None => &next.values[at..at + len],
                    Some(file) => {
                        w.raw.resize(4 * len, 0);
                        read_exact_at_file(file, &mut w.raw, 4 * at as u64)?;
                        w.vals.clear();
                        w.vals.extend(
                            w.raw
                                .chunks_exact(4)
                                .map(|b| f32::from_le_bytes(b.try_into().unwrap())),
                        );
                        &w.vals
                    }
                };
                let cut = ids.cut;
                let t = Target {
                    ids: Some(ids),
                    vals,
                    first,
                };
                f(best, edge, p, ei as u16, t);
                listed += len;
                w.active[p + 1] = u32::MAX;
                // A plain fill is cheaper than walking long lists a second time.
                w.full[p] |= listed > groups / 5;
                w.spans.push(Span {
                    placed: p,
                    block: bi,
                    cut,
                    local,
                    len,
                });
            }
        }
        Ok(())
    }

    fn fill_best(&self, w: &mut Work, field: FieldId, policy: bool) -> Result<()> {
        self.targets(
            w,
            field,
            |_, _| true,
            |best, edge, p, ei, t| {
                if policy {
                    offer(best, edge, p, ei, &t);
                } else {
                    offer_values(best, p, &t);
                }
            },
        )
    }

    fn count_terminal(&self, field: FieldId, qids: &[u32], stats: &mut FullMdpLayerStats) {
        let Some(terminal) = self.terminal_field else {
            return;
        };
        let mut hits = [0u64; PIECE_COUNT + 1];
        for (p, h) in hits.iter_mut().skip(1).enumerate() {
            let edges = self.graph.edges(field, p as u8);
            *h = edges.iter().filter(|&&t| t == terminal).count() as u64;
        }
        let total: u64 = qids
            .iter()
            .flat_map(|&q| self.actions.by_qid[q as usize])
            .map(|slot| hits[(slot >> PIECE_SHIFT) as usize])
            .sum();
        self.add_terminal(stats, total);
    }

    fn add_terminal(&self, stats: &mut FullMdpLayerStats, hits: u64) {
        if self.k == 4 {
            stats.terminal_2_edges += hits;
        } else {
            stats.terminal_4_edges += hits;
        }
    }

    fn has_terminal(&self, field: FieldId) -> bool {
        self.terminal_field.is_some_and(|t| {
            (0..PIECE_COUNT as u8).any(|p| self.graph.edges(field, p).contains(&t))
        })
    }

    /// One greedy backup of `range`. Writes compact values (full values at layer
    /// 0) and optionally the policy, also as winner bits. `old_l0` enables the
    /// layer-0 deltas.
    pub fn improve(
        &self,
        range: Range<usize>,
        out_file: &File,
        policy_file: Option<&File>,
        replay: Option<&(Replay, File)>,
        old_l0: Option<&[f32]>,
    ) -> Result<FullMdpChunkResult> {
        ensure!(
            replay.is_none() || (policy_file.is_some() && self.can_replay()),
            "winner bits need a policy and packed layers"
        );
        if self.by_row && replay.is_none() && old_l0.is_none() {
            return match self.late {
                Some(late) => self.improve_late(late, range, out_file, policy_file),
                None => self.improve_rows(range, out_file, policy_file),
            };
        }
        ensure!(
            self.late.is_none(),
            "late layers support plain greedy sweeps"
        );
        let first = range.start;
        let blocks = range.len();
        let mut stats = FullMdpLayerStats::default();
        let policy = policy_file.is_some();
        // Packed layers above the boundary are visited group by group, which is
        // already the output order. Everything else goes through the qid list.
        let by_group = self.k != 0 && self.cur.packed.is_some();
        let mut fold = (!by_group)
            .then(|| Fold::new(Some(self.mode), self.k, range.clone()))
            .flatten();
        let (mut buf, mut start, mut next_off) = (Vec::new(), None, 0);
        let (mut pbuf, mut pstart, mut pnext) = (Vec::new(), None, 0);
        self.with_work(|w| {
            w.stale_edges |= policy;
            w.bits.bytes.clear();
            for bi in range {
                let meta = &self.cur.metas[bi];
                let field = meta.field_id;
                w.begin();
                w.codes.clear();
                self.fill_best(w, field, policy)?;
                stats.total_states += u64::from(meta.count);
                let terminal = self.has_terminal(field);
                if !by_group || terminal {
                    self.cur
                        .read_block_chains_into_with_buf(bi, &mut w.qids, &mut w.raw);
                }
                if terminal {
                    self.count_terminal(field, &w.qids, &mut stats);
                }
                let value_meta = if by_group {
                    if policy {
                        self.improve_groups::<true>(w, bi, &mut stats)?;
                    } else {
                        self.improve_groups::<false>(w, bi, &mut stats)?;
                    }
                    &self.mode.compact(self.k).metas[bi]
                } else {
                    self.improve_chains(w, policy, old_l0, &mut stats);
                    match fold.as_mut() {
                        Some(f) => f.finish_block(bi, &w.qids, &mut w.out, self.gamma)?,
                        None => meta,
                    }
                };
                w.bits.align();
                if let Some((replay, _)) = replay {
                    self.edge_bits(w, field);
                    ensure!(
                        replay.offsets[first] + w.bits.bytes.len() as u64 == replay.offsets[bi + 1],
                        "winner bit count mismatch at field {field}"
                    );
                } else {
                    w.bits.bytes.clear();
                }
                self.finish(w);
                append_block_output_and_maybe_flush(
                    out_file,
                    value_meta,
                    &w.out,
                    &mut start,
                    &mut next_off,
                    &mut buf,
                )?;
                if let Some(file) = policy_file {
                    append_block_output_and_maybe_flush_stride(
                        file,
                        meta,
                        &w.codes,
                        2,
                        &mut pstart,
                        &mut pnext,
                        &mut pbuf,
                    )?;
                }
            }
            if let Some((replay, file)) = replay {
                write_all_at_file(file, &w.bits.bytes, replay.offsets[first])?;
            }
            Ok(())
        })?;
        flush_chunk_output(out_file, start, &mut buf)?;
        if let Some(file) = policy_file {
            flush_chunk_output(file, pstart, &mut pbuf)?;
        }
        Ok(FullMdpChunkResult { stats, blocks })
    }

    /// Append which entry of each contested target won its group.
    fn edge_bits(&self, w: &mut Work, field: FieldId) {
        for (p, _) in self.contested(field).iter().enumerate().filter(|(_, &c)| c) {
            let mut spans = w.spans.iter().filter(|s| s.placed == p);
            for (ei, &target) in self.graph.edges(field, p as u8).iter().enumerate() {
                if self.live(target).is_none() {
                    continue;
                }
                let won = |b: f32, e: u16| b > 0.0 && e == ei as u16;
                if self.terminal_field == Some(target) {
                    let n = self.terminal.len();
                    let edge = w.edge.piece(p, n);
                    for (&b, &e) in w.best.piece(p, n).iter().zip(edge.iter()) {
                        w.bits.push(won(b, e), 1);
                    }
                } else {
                    let span = spans.next().expect("recorded by targets");
                    let low = self.span_ids(&w.low, span);
                    for (b, run) in (Ids { low, cut: span.cut }).runs() {
                        let (best, edge) = (w.best.bank(p, b), w.edge.bank(p, b));
                        for &g in &low[run] {
                            w.bits.push(won(best[g as usize], edge[g as usize]), 1);
                        }
                    }
                }
                w.bits.align();
            }
        }
    }

    fn span_ids<'b>(&'b self, local: &'b [u16], span: &Span) -> &'b [u16] {
        match self.next.as_ref().and_then(|n| Some((n, n.ids.as_ref()?))) {
            Some((n, c)) => &c.low[n.layer.metas[span.block].chain_offset as usize..][..span.len],
            None => &local[span.local..span.local + span.len],
        }
    }

    fn list_groups(&self, w: &mut Work, bi: usize) -> Result<()> {
        let packed = self.cur.packed.as_ref().context("expected packed layer")?;
        w.list.clear();
        w.list.reserve(packed.count(bi) as usize);
        packed.masks(bi, &self.cur.metas[bi], |g, mask| {
            w.list.push(g << 8 | u32::from(mask));
        })
    }

    fn improve_groups<const POLICY: bool>(
        &self,
        w: &mut Work,
        bi: usize,
        stats: &mut FullMdpLayerStats,
    ) -> Result<()> {
        self.list_groups(w, bi)?;
        let Work {
            best,
            edge,
            out,
            codes,
            code_of,
            marks,
            occupied,
            list,
            active,
            bits,
            ..
        } = w;
        let (mut nonzero, mut max_v, mut sum_v) = (0u32, stats.max_v, 0f64);
        out.reserve(4 * list.len());
        for (i, &entry) in list.iter().enumerate() {
            if let Some(&ahead) = list.get(i + AHEAD) {
                prefetch(self.actions.row((ahead >> 8) as usize));
                if POLICY {
                    prefetch(self.actions.ids((ahead >> 8) as usize));
                }
            }
            let (g, mask) = ((entry >> 8) as usize, entry & 255);
            let row = self.actions.row(g);
            let ids = self.actions.ids(g);
            let mut sum = 0.0f32;
            // Descending members are ascending reveals, the reference order.
            // Pruned and unused members add an exact zero.
            for r in (0..7).rev() {
                let (v, slot, second) = choose(best, active, row[r], row[r + 8]);
                let keep = mask >> r & 1;
                let v = if keep != 0 { v } else { 0.0 };
                sum += v;
                max_v = if v > max_v { v } else { max_v };
                nonzero += u32::from(v != 0.0);
                if POLICY {
                    bits.push(second && keep != 0, keep);
                    code_of[ids[r] as usize] = policy_code(v, slot, edge);
                }
            }
            if POLICY {
                let mut left = mask;
                while left != 0 {
                    let q = ids[left.trailing_zeros() as usize] as usize;
                    marks[q / 64] |= 1 << (q % 64);
                    occupied[q / 4096] |= 1 << (q / 64 % 64);
                    left &= left - 1;
                }
            }
            sum_v += f64::from(sum);
            let value = (self.gamma * sum) / self.actions.widths[g] as f32;
            out.extend_from_slice(&value.to_le_bytes());
        }
        if POLICY {
            codes.reserve(2 * self.cur.metas[bi].count as usize);
            for (i, top) in occupied.iter_mut().enumerate() {
                let mut top = std::mem::take(top);
                while top != 0 {
                    let j = 64 * i + top.trailing_zeros() as usize;
                    top &= top - 1;
                    let mut bits = std::mem::take(&mut marks[j]);
                    while bits != 0 {
                        let q = 64 * j + bits.trailing_zeros() as usize;
                        codes.extend_from_slice(&code_of[q].to_le_bytes());
                        bits &= bits - 1;
                    }
                }
            }
        }
        stats.nonzero += u64::from(nonzero);
        stats.max_v = max_v;
        stats.sum_v += sum_v;
        Ok(())
    }

    fn improve_chains(
        &self,
        w: &mut Work,
        policy: bool,
        old_l0: Option<&[f32]>,
        stats: &mut FullMdpLayerStats,
    ) {
        for &q in &w.qids {
            let [a, b] = self.actions.by_qid[q as usize];
            let (v, slot, second) = choose(&w.best, &w.active, a, b);
            stats.nonzero += u64::from(v != 0.0);
            stats.max_v = stats.max_v.max(v);
            stats.sum_v += f64::from(v);
            if let Some(old) = old_l0 {
                let delta = (v - old[q as usize]).abs();
                stats.max_delta = stats.max_delta.max(delta);
                stats.sum_abs_delta += f64::from(delta);
            }
            w.out.extend_from_slice(&v.to_le_bytes());
            if policy {
                w.bits.push(second, 1);
                let code = policy_code(v, slot, &w.edge);
                w.codes.extend_from_slice(&code.to_le_bytes());
            }
        }
    }

    /// One application of a greedy policy stored as winner bits. Values may be
    /// signed. Identical to `evaluate` with the policy file of the same sweep.
    pub fn replay(
        &self,
        range: Range<usize>,
        replay: &Replay,
        out_file: Option<&File>,
        ram_out: Option<SharedF32Out>,
    ) -> Result<FullMdpChunkResult> {
        let map = replay.map.as_ref().context("winner bits are not open")?;
        let blocks = range.len();
        let mut stats = FullMdpLayerStats::default();
        let (mut buf, mut start, mut next_off) = (Vec::new(), None, 0);
        self.with_work(|w| {
            for bi in range {
                let meta = &self.cur.metas[bi];
                let record = replay.offsets[bi] as usize..replay.offsets[bi + 1] as usize;
                let (picks, mut edges) = map[record].split_at((meta.count as usize).div_ceil(8));
                w.begin();
                let contested = self.contested(meta.field_id);
                self.targets(
                    w,
                    meta.field_id,
                    |_, _| true,
                    |best, _, p, _, t| {
                        let bits = contested[p].then(|| {
                            let (now, later) = edges.split_at(t.vals.len().div_ceil(8));
                            edges = later;
                            now
                        });
                        copy_winners(best, p, &t, bits);
                    },
                )?;
                if self.k == 0 {
                    self.cur
                        .read_block_chains_into_with_buf(bi, &mut w.qids, &mut w.raw);
                    for (i, &q) in w.qids.iter().enumerate() {
                        let second = picks[i / 8] >> (i % 8) & 1;
                        let v = w.best.at(self.actions.by_qid[q as usize][second as usize]);
                        stats.sum_v += f64::from(v);
                        stats.max_v = stats.max_v.max(v);
                        w.out.extend_from_slice(&v.to_le_bytes());
                    }
                } else {
                    self.list_groups(w, bi)?;
                    w.out.reserve(4 * w.list.len());
                    let mut at = 0usize;
                    for (j, &entry) in w.list.iter().enumerate() {
                        if let Some(&ahead) = w.list.get(j + AHEAD) {
                            prefetch(self.actions.row((ahead >> 8) as usize));
                        }
                        let g = (entry >> 8) as usize;
                        let row = self.actions.row(g);
                        // At most seven bits, so two bytes always cover a group.
                        let i = at / 8;
                        let mut word = u32::from(picks[i]);
                        word |= u32::from(*picks.get(i + 1).unwrap_or(&0)) << 8;
                        word >>= at % 8;
                        let mut sum = 0.0f32;
                        for r in (0..7).rev() {
                            let keep = entry >> r & 1;
                            let v = w.best.at(row[r + 8 * (word & 1) as usize]);
                            sum += if keep != 0 { v } else { 0.0 };
                            word >>= keep;
                            at += keep as usize;
                        }
                        stats.sum_v += f64::from(sum);
                        let value = (self.gamma * sum) / self.actions.widths[g] as f32;
                        stats.max_v = stats.max_v.max(value);
                        w.out.extend_from_slice(&value.to_le_bytes());
                    }
                    ensure!(at == meta.count as usize, "state count changed");
                }
                stats.total_states += u64::from(meta.count);
                self.finish(w);
                let meta = if self.k == 0 {
                    meta
                } else {
                    &self.mode.compact(self.k).metas[bi]
                };
                self.store(
                    meta,
                    &w.out,
                    out_file,
                    ram_out,
                    &mut start,
                    &mut next_off,
                    &mut buf,
                )?;
            }
            Ok(())
        })?;
        if let Some(file) = out_file {
            flush_chunk_output(file, start, &mut buf)?;
        }
        Ok(FullMdpChunkResult { stats, blocks })
    }

    #[allow(clippy::too_many_arguments)]
    fn store(
        &self,
        meta: &FieldChainBlockMeta,
        values: &[u8],
        out_file: Option<&File>,
        ram_out: Option<SharedF32Out>,
        start: &mut Option<u64>,
        next_off: &mut u64,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        if let Some(ram) = ram_out {
            let at = meta.chain_offset as usize;
            ensure!(at + values.len() / 4 <= ram.len, "RAM output overflow");
            for (i, b) in values.chunks_exact(4).enumerate() {
                // SAFETY: bounds checked above. Block ranges are disjoint and each
                // block belongs to exactly one task.
                unsafe {
                    *ram.ptr.add(at + i) = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
            return Ok(());
        }
        let file = out_file.context("fixed-policy sweep needs an output")?;
        append_block_output_and_maybe_flush(file, meta, values, start, next_off, buf)
    }

    /// One application of a stored policy to `range`. Values may be signed.
    pub fn evaluate(
        &self,
        range: Range<usize>,
        policy_file: &File,
        out_file: Option<&File>,
        ram_out: Option<SharedF32Out>,
    ) -> Result<FullMdpChunkResult> {
        ensure!(
            out_file.is_some() || ram_out.is_some(),
            "fixed-policy sweep needs an output"
        );
        let blocks = range.len();
        let mut stats = FullMdpLayerStats::default();
        let mut fold = Fold::new(Some(self.mode), self.k, range.clone());
        let (mut buf, mut start, mut next_off) = (Vec::new(), None, 0);
        self.with_work(|w| {
            for bi in range {
                let meta = &self.cur.metas[bi];
                w.begin();
                if std::mem::take(&mut w.stale_edges) {
                    w.edge.0.fill(UNSET);
                }
                self.cur
                    .read_block_chains_into_with_buf(bi, &mut w.qids, &mut w.raw);
                let mut codes = std::mem::take(&mut w.codes);
                codes.resize(2 * meta.count as usize, 0);
                read_exact_at_file(policy_file, &mut codes, 2 * meta.chain_offset)?;
                let result = self.evaluate_field(w, meta.field_id, &codes, &mut stats);
                w.codes = codes;
                result?;
                let meta = match fold.as_mut() {
                    Some(f) => f.finish_block(bi, &w.qids, &mut w.out, self.gamma)?,
                    None => meta,
                };
                self.store(
                    meta,
                    &w.out,
                    out_file,
                    ram_out,
                    &mut start,
                    &mut next_off,
                    &mut buf,
                )?;
            }
            Ok(())
        })?;
        if let Some(file) = out_file {
            flush_chunk_output(file, start, &mut buf)?;
        }
        Ok(FullMdpChunkResult { stats, blocks })
    }

    fn evaluate_field(
        &self,
        w: &mut Work,
        field: FieldId,
        codes: &[u8],
        stats: &mut FullMdpLayerStats,
    ) -> Result<()> {
        let mut used = [[0u64; 4]; PIECE_COUNT];
        // States whose edge differs from another state in the same slot. A greedy
        // policy never has any, an arbitrary policy file may.
        let mut odd: Vec<(usize, u32, FieldId)> = Vec::new();
        w.picks.clear();
        for (i, (&q, code)) in w.qids.iter().zip(codes.chunks_exact(2)).enumerate() {
            let code = u16::from_le_bytes([code[0], code[1]]);
            if code == POLICY_NONE_U16 {
                w.picks.push(NONE);
                continue;
            }
            let (p, ei) = (u32::from(code >> 8), code & 255);
            let row = self.actions.by_qid[q as usize];
            let slot = row
                .into_iter()
                .find(|&s| s >> PIECE_SHIFT == p + 1)
                .with_context(|| {
                    format!("invalid policy code {code:#06x} at field {field}, chain {q}")
                })?;
            let seen = w.edge.at_mut(slot);
            if *seen == UNSET {
                *seen = ei;
                used[p as usize][ei as usize / 64] |= 1 << (ei % 64);
            }
            if *seen == ei {
                w.picks.push(slot);
            } else {
                let target = self.graph.edges(field, p as u8).get(ei as usize);
                let target = *target.context("policy edge out of range")?;
                odd.push((i, slot - ((p + 1) << PIECE_SHIFT), target));
                w.picks.push(NONE);
            }
        }
        for (p, words) in used.iter().enumerate() {
            let edges = self.graph.edges(field, p as u8);
            for ei in (0..256).filter(|ei| words[ei / 64] >> (ei % 64) & 1 != 0) {
                let target = *edges.get(ei).context("policy edge out of range")?;
                ensure!(
                    self.k != 9 || target == EMPTY_FIELD_ID,
                    "layer 9 policy misses the terminal at field {field}"
                );
            }
        }
        let single = used.map(|w| w.iter().map(|x| x.count_ones()).sum::<u32>() == 1);
        self.targets(
            w,
            field,
            |p, ei| ei < 256 && used[p][ei / 64] >> (ei % 64) & 1 != 0,
            |best, edge, p, ei, t| match t.ids {
                Some(ids) => {
                    for (b, run) in ids.runs() {
                        let (best, edge) = (best.bank(p, b), edge.bank(p, b));
                        for (&g, &v) in ids.low[run.clone()].iter().zip(&t.vals[run]) {
                            if single[p] || edge[g as usize] == ei {
                                best[g as usize] = v;
                            }
                        }
                    }
                }
                None => {
                    let n = t.vals.len();
                    for ((b, &e), &v) in best
                        .piece(p, n)
                        .iter_mut()
                        .zip(edge.piece(p, n).iter())
                        .zip(t.vals)
                    {
                        if e == ei {
                            *b = v;
                        }
                    }
                }
            },
        )?;
        for &slot in &w.picks {
            let v = w.best.at(slot);
            stats.nonzero += u64::from(v != 0.0);
            stats.max_v = stats.max_v.max(v);
            stats.sum_v += f64::from(v);
            w.out.extend_from_slice(&v.to_le_bytes());
        }
        for (i, group, target) in odd {
            let v = self.lookup(w, target, group)?;
            w.out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        for &q in &w.qids {
            for slot in self.actions.by_qid[q as usize] {
                *w.edge.at_mut(slot) = UNSET;
            }
        }
        self.finish(w);
        stats.total_states += w.qids.len() as u64;
        if let Some(terminal) = self.terminal_field.filter(|_| self.has_terminal(field)) {
            let hits = codes.chunks_exact(2).filter(|c| {
                (c[1] as usize) < PIECE_COUNT
                    && self.graph.edges(field, c[1]).get(c[0] as usize) == Some(&terminal)
            });
            self.add_terminal(stats, hits.count() as u64);
        }
        Ok(())
    }

    /// Value of one group of one target, for policies that are not greedy.
    fn lookup(&self, w: &mut Work, target: FieldId, group: u32) -> Result<f32> {
        if self.terminal_field == Some(target) {
            return Ok(self.terminal[group as usize]);
        }
        let Some(next) = &self.next else {
            return Ok(0.0);
        };
        let bi = next.block[target as usize];
        if bi == NO_BLOCK {
            return Ok(0.0);
        }
        let bi = bi as usize;
        decode_ids(next.layer, bi, self.actions.groups, &mut w.ids, &mut w.raw)?;
        let Ok(i) = w.ids.binary_search(&group) else {
            return Ok(0.0);
        };
        let at = next.layer.metas[bi].chain_offset as usize + i;
        match &next.file {
            None => Ok(next.values[at]),
            Some(file) => {
                let mut raw = [0; 4];
                read_exact_at_file(file, &mut raw, 4 * at as u64)?;
                Ok(f32::from_le_bytes(raw))
            }
        }
    }
}

/// Raise `best` to the target's values and record the winning edge. Ties keep
/// the earlier edge.
#[inline(always)]
fn offer(best: &mut Table<f32>, edge: &mut Table<u16>, p: usize, ei: u16, t: &Target<'_>) {
    let Some(ids) = t.ids else {
        let n = t.vals.len();
        for ((b, e), &v) in best
            .piece(p, n)
            .iter_mut()
            .zip(edge.piece(p, n))
            .zip(t.vals)
        {
            if v > *b {
                (*b, *e) = (v, ei);
            }
        }
        return;
    };
    for (b, run) in ids.runs() {
        let (best, edge) = (best.bank(p, b), edge.bank(p, b));
        let block = ids.low[run.clone()].iter().zip(&t.vals[run]);
        if t.first {
            for (&g, &v) in block {
                best[g as usize] = v;
                edge[g as usize] = ei;
            }
        } else {
            for (&g, &v) in block {
                let (b, e) = (&mut best[g as usize], &mut edge[g as usize]);
                let wins = v > *b;
                *e = if wins { ei } else { *e };
                *b = if wins { v } else { *b };
            }
        }
    }
}

#[inline(always)]
fn offer_values(best: &mut Table<f32>, p: usize, t: &Target<'_>) {
    let Some(ids) = t.ids else {
        for (b, &v) in best.piece(p, t.vals.len()).iter_mut().zip(t.vals) {
            *b = if v > *b { v } else { *b };
        }
        return;
    };
    for (b, run) in ids.runs() {
        let best = best.bank(p, b);
        let block = ids.low[run.clone()].iter().zip(&t.vals[run]);
        if t.first {
            for (&g, &v) in block {
                best[g as usize] = v;
            }
        } else {
            for (&g, &v) in block {
                let b = &mut best[g as usize];
                *b = if v > *b { v } else { *b };
            }
        }
    }
}

/// Write the entries whose bit is set, or all of them.
#[inline(always)]
fn copy_winners(best: &mut Table<f32>, p: usize, t: &Target<'_>, bits: Option<&[u8]>) {
    let bit = |bits: &[u8], i: usize| bits[i / 8] >> (i % 8) & 1 != 0;
    let Some(ids) = t.ids else {
        for (i, (b, &v)) in best
            .piece(p, t.vals.len())
            .iter_mut()
            .zip(t.vals)
            .enumerate()
        {
            if bits.is_none_or(|bits| bit(bits, i)) {
                *b = v;
            }
        }
        return;
    };
    for (b, run) in ids.runs() {
        let best = best.bank(p, b);
        let from = run.start;
        let block = ids.low[run.clone()].iter().zip(&t.vals[run]);
        if let Some(bits) = bits {
            for (i, (&g, &v)) in block.enumerate() {
                let b = &mut best[g as usize];
                *b = if bit(bits, from + i) { v } else { *b };
            }
        } else {
            for (&g, &v) in block {
                best[g as usize] = v;
            }
        }
    }
}

/// The better of two actions, the first one on ties. Pieces without a surviving
/// target are redirected to slot 0 instead of touching untouched table lines.
#[inline(always)]
fn choose(best: &Table<f32>, active: &[u32; 8], a: u32, b: u32) -> (f32, u32, bool) {
    let a = a & active[(a >> PIECE_SHIFT) as usize & 7];
    let b = b & active[(b >> PIECE_SHIFT) as usize & 7];
    let (x, y) = (best.at(a), best.at(b));
    if y > x {
        (y, b, true)
    } else {
        (x, a, false)
    }
}

#[inline(always)]
fn policy_code(v: f32, slot: u32, edge: &Table<u16>) -> u16 {
    let code = ((slot >> PIECE_SHIFT).wrapping_sub(1) << 8) as u16 | edge.at(slot);
    if v > 0.0 {
        code
    } else {
        POLICY_NONE_U16
    }
}

// Groups of prefetch distance for the scattered action rows.
const AHEAD: usize = 12;

#[inline(always)]
fn prefetch<T>(at: &T) {
    // SAFETY: a prefetch of a valid reference has no architectural effect.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch((at as *const T).cast(), _MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = at;
}
