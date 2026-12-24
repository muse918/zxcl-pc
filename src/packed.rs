//! Lossless field blocks. The logical offsets in FCHNIDX1 always count qids.
//! Each physical record contains a sorted set of reveal groups and, only
//! for partially retained groups, the surviving members in ascending qid order.
use crate::groups::Groups;
use crate::layer_store::{read_u24_le_at, FieldChainBlockMeta};
use crate::qstate::QStateIndex;
use crate::{enumerate_qstates, enumerate_states, CHECK_QSTATE_COUNT};
use anyhow::{ensure, Context, Result};
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;

pub const EXT: &str = "chains.g1.bin";
const MAGIC: &[u8; 8] = b"ZXCGID01";
const ENTRY: usize = 20;
const BITMAP: u8 = 1;
const MASKS: u8 = 2;

#[derive(Default)]
pub struct Members {
    pub ids: [u32; 7],
    pub full: u8,
}

pub struct Mapping {
    pub sets: Vec<Members>,
    // sets[g].full, dense enough to stay in cache while decoding.
    full: Vec<u8>,
    by_qid: Vec<(u32, u8)>,
}
static MAPPING: OnceLock<Mapping> = OnceLock::new();
impl Mapping {
    fn new(index: &QStateIndex) -> Self {
        let g = Groups::new(index).expect("invalid reveal enumeration");
        let mut sets: Vec<Members> = (0..g.len()).map(|_| Members::default()).collect();
        let mut by_qid = Vec::with_capacity(index.states.len());
        for i in 0..index.states.len() as u32 {
            let id = g.id(i);
            let set = &mut sets[id as usize];
            let n = set.full.count_ones();
            set.ids[n as usize] = i;
            set.full |= 1 << n;
            by_qid.push((id, 1 << n));
        }
        let full = sets.iter().map(|s| s.full).collect();
        Self { sets, full, by_qid }
    }
    pub fn init(index: &QStateIndex) -> &'static Self {
        MAPPING.get_or_init(|| Self::new(index))
    }
    pub fn get() -> &'static Self {
        MAPPING.get_or_init(|| Self::new(&enumerate_qstates(&enumerate_states())))
    }
}

#[derive(Default)]
pub struct Row {
    pub states: u32,
    groups: u32,
    pub bytes: Vec<u8>,
}
impl Row {
    pub fn raw(bytes: Vec<u8>) -> Self {
        Self {
            states: (bytes.len() / 3) as u32,
            groups: 0,
            bytes,
        }
    }
}

#[derive(Default)]
pub struct Encoder {
    prev: u32,
    masks: Vec<(u8, u8)>,
    partial: bool,
    bytes: Vec<u8>,
    states: u32,
    by_group: Vec<u8>,
    occupied: Vec<u64>,
}
impl Encoder {
    #[inline]
    pub fn add(&mut self, id: u32, mask: u8, full: u8) {
        debug_assert!(mask != 0 && mask & !full == 0 && id >= self.prev);
        let mut gap = id - self.prev;
        self.prev = id + 1;
        while gap >= 128 {
            self.bytes.push((gap as u8) | 128);
            gap >>= 7;
        }
        self.bytes.push(gap as u8);
        self.masks.push((mask, full));
        self.partial |= mask != full;
        self.states += mask.count_ones();
    }
    pub fn finish(&mut self, map: &Mapping) -> Row {
        let groups = self.masks.len() as u32;
        if groups == 0 {
            return Row::default();
        }
        let n = map.sets.len().div_ceil(8);
        let dense = self.bytes.len() >= n;
        let mut bytes = Vec::with_capacity(
            1 + self.bytes.len().min(n) + if self.partial { groups as usize } else { 0 },
        );
        bytes.push((if dense { BITMAP } else { 0 }) | (if self.partial { MASKS } else { 0 }));
        if dense {
            bytes.resize(n + 1, 0);
            let mut next = 0;
            let mut shift = 0;
            for &b in &self.bytes {
                next += ((b & 127) as usize) << shift;
                if b < 128 {
                    bytes[1 + next / 8] |= 1 << (next % 8);
                    next += 1;
                    shift = 0;
                } else {
                    shift += 7;
                }
            }
        } else {
            bytes.extend_from_slice(&self.bytes);
        }
        if self.partial {
            // Width is implied by the group enumeration. A singleton can
            // only survive in full. Pack the other masks least bit first.
            let start = bytes.len();
            let mut word = 0u16;
            let mut bits = 0;
            for &(mask, full) in &self.masks {
                if full == 1 {
                    continue;
                }
                word |= u16::from(mask) << bits;
                bits += full.count_ones();
                if bits >= 8 {
                    bytes.push(word as u8);
                    word >>= 8;
                    bits -= 8;
                }
            }
            if bits != 0 {
                bytes.push(word as u8);
            }
            bytes.extend_from_slice(&(start as u32).to_le_bytes());
        }
        self.masks.clear();
        self.bytes.clear();
        self.prev = 0;
        self.partial = false;
        Row {
            states: std::mem::take(&mut self.states),
            groups,
            bytes,
        }
    }
    pub fn encode_u24(&mut self, map: &Mapping, raw: &[u8]) -> Result<Row> {
        ensure!(raw.len() % 3 == 0, "truncated u24 input");
        self.by_group.resize(map.sets.len(), 0);
        self.occupied.resize(map.sets.len().div_ceil(64), 0);
        let mut last = None;
        for i in 0..raw.len() / 3 {
            let q = read_u24_le_at(raw, i as u64);
            ensure!(last.is_none_or(|x| q > x), "unsorted or duplicate qid");
            last = Some(q);
            let &(g, b) = map.by_qid.get(q as usize).context("invalid qid")?;
            self.by_group[g as usize] |= b;
            self.occupied[g as usize / 64] |= 1 << (g % 64);
        }
        for i in 0..self.occupied.len() {
            let mut w = std::mem::take(&mut self.occupied[i]);
            while w != 0 {
                let g = 64 * i + w.trailing_zeros() as usize;
                let mask = std::mem::take(&mut self.by_group[g]);
                self.add(g as u32, mask, map.sets[g].full);
                w &= w - 1;
            }
        }
        Ok(self.finish(map))
    }
}

// A small deterministic error check, independent of platform endianness.
// Shared records must always compare equal byte for byte, including masks.
fn check(bytes: &[u8]) -> u32 {
    let mut h = 0x9e37_79b9u32;
    let mut words = bytes.chunks_exact(4);
    for b in words.by_ref() {
        h = h
            .rotate_left(7)
            .wrapping_add(u32::from_le_bytes(b.try_into().unwrap()))
            ^ 0x1b87_3593;
    }
    for &b in words.remainder() {
        h = h.rotate_left(5) ^ u32::from(b);
    }
    h
}

#[derive(Default)]
struct Slot {
    offset: u64,
    bytes: Vec<u8>,
}
pub struct Writer {
    data: BufWriter<File>,
    metas: Vec<FieldChainBlockMeta>,
    entries: Vec<u8>,
    slots: Vec<Slot>,
    offset: u64,
    states: u64,
    index: std::path::PathBuf,
    reused: usize,
}
impl Writer {
    pub fn new(path: &Path) -> Result<Self> {
        let mut data = BufWriter::with_capacity(4 << 20, File::create(path.with_extension(EXT))?);
        data.write_all(MAGIC)?;
        Ok(Self {
            data,
            metas: Vec::new(),
            entries: Vec::new(),
            slots: (0..4096).map(|_| Slot::default()).collect(),
            offset: 8,
            states: 0,
            index: path.with_extension("field_index.bin"),
            reused: 0,
        })
    }
    pub fn push(&mut self, f: u32, row: Row) -> Result<()> {
        ensure!(
            row.states > 0 && row.groups > 0 && self.metas.last().is_none_or(|m| m.field_id < f),
            "invalid packed block"
        );
        let hash = check(&row.bytes);
        let slot = &mut self.slots[(hash as usize ^ row.bytes.len()) & 4095];
        let at = if row.bytes == slot.bytes {
            self.reused += 1;
            slot.offset
        } else {
            let off = self.offset;
            self.data.write_all(&row.bytes)?;
            self.offset += row.bytes.len() as u64;
            // Bound retained payload to 32 MiB regardless of layer size.
            if row.bytes.len() <= 8192 {
                slot.bytes.clear();
                slot.bytes.extend_from_slice(&row.bytes);
                slot.offset = off;
            }
            off
        };
        self.entries.extend_from_slice(&at.to_le_bytes());
        self.entries
            .extend_from_slice(&(row.bytes.len() as u32).to_le_bytes());
        self.entries.extend_from_slice(&row.groups.to_le_bytes());
        self.entries.extend_from_slice(
            &(hash ^ f ^ row.states.rotate_left(13) ^ row.groups.rotate_left(25)).to_le_bytes(),
        );
        self.metas.push(FieldChainBlockMeta {
            field_id: f,
            count: row.states,
            chain_offset: self.states,
        });
        self.states += u64::from(row.states);
        Ok(())
    }
    pub fn finish(mut self) -> Result<u64> {
        self.data.write_all(&self.entries)?;
        self.data.flush()?;
        crate::layer_store::write_field_index(&self.index, &self.metas, self.states)?;
        eprintln!(
            "packed states={} rows={} shared={} bytes={} u24_bytes={}",
            self.states,
            self.metas.len(),
            self.reused,
            self.offset + self.entries.len() as u64,
            self.states * 3
        );
        Ok(self.states)
    }
}

/// Append the group IDs of a gap list.
fn read_gaps(codes: &[u8], ids: &mut Vec<u32>) -> Result<()> {
    const MORE: u64 = 0x8080_8080_8080_8080;
    let (mut next, mut i) = (0u32, 0);
    while let Some(word) = codes.get(i..i + 8) {
        let word = u64::from_le_bytes(word.try_into().unwrap());
        // Gaps below 128 take one byte. Decode eight and keep those before the
        // first longer one.
        let mut eight = [0; 8];
        for (j, x) in eight.iter_mut().enumerate() {
            next += (word >> (8 * j)) as u32 & 127;
            *x = next;
            next += 1;
        }
        if word & MORE == 0 {
            ids.extend_from_slice(&eight);
            i += 8;
            continue;
        }
        let short = (word & MORE).trailing_zeros() as usize / 8;
        ids.extend_from_slice(&eight[..short]);
        i += short;
        next = eight[short] - u32::from(codes[i] & 127);
        read_gap(codes, &mut i, &mut next, ids)?;
    }
    while i < codes.len() {
        read_gap(codes, &mut i, &mut next, ids)?;
    }
    Ok(())
}

fn read_gap(codes: &[u8], i: &mut usize, next: &mut u32, ids: &mut Vec<u32>) -> Result<()> {
    for shift in [0, 7, 14] {
        let b = *codes.get(*i).context("truncated group gap")?;
        *i += 1;
        *next += u32::from(b & 127) << shift;
        if b < 128 {
            ids.push(*next);
            *next += 1;
            return Ok(());
        }
    }
    anyhow::bail!("invalid group gap")
}

/// Eight bit fields of equal width, one per byte.
#[inline(always)]
fn read_fields(word: u64, full: u8) -> u64 {
    let width = full.count_ones();
    (0..8).fold(0, |out, j| {
        out | (word >> (j * width) & u64::from(full)) << (8 * j)
    })
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use std::arch::x86_64::*;

    /// SAFETY: needs BMI2.
    #[target_feature(enable = "bmi2")]
    pub unsafe fn read_fields(word: u64, full: u8) -> u64 {
        _pdep_u64(word, u64::from(full) * 0x0101_0101_0101_0101)
    }

    /// `read_gaps` for 64 bytes at a time.
    /// SAFETY: needs AVX-512 F, BW and VBMI2, BMI2 and POPCNT.
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn read_gaps(codes: &[u8], ids: &mut Vec<u32>) -> Result<()> {
        // Each ID takes at least one byte, and every store writes 16 IDs.
        ids.reserve(codes.len() + 64);
        let low = _mm512_set1_epi8(127);
        let one = _mm512_set1_epi32(1);
        let zero = _mm512_setzero_si512();
        let top = _mm512_set1_epi32(15);
        let mut last = _mm512_set1_epi32(-1);
        // One if the first byte of the block does not start a gap.
        let mut inside = 0;
        let mut bad = 0;
        for at in (0..codes.len()).step_by(64) {
            let left = codes.len() - at;
            // The bytes of the block, and those one and two positions later.
            let load = |by: usize| {
                let live = match left.saturating_sub(by) {
                    0 => 0,
                    n => u64::MAX >> (64 - n.min(64)),
                };
                _mm512_maskz_loadu_epi8(live, codes.as_ptr().wrapping_add(at + by).cast())
            };
            let bytes = [load(0), load(1), load(2)];
            let more = bytes.map(|b| _mm512_movepi8_mask(b));
            let starts = !(more[0] << 1 | inside) & (u64::MAX >> (64 - left.min(64)));
            inside = more[0] >> 63;
            let two = starts & more[0];
            let three = two & more[1];
            bad |= three & more[2];
            let part = [starts, two, three];
            let part: [__m512i; 3] = std::array::from_fn(|i| {
                let b = _mm512_maskz_and_epi32(u16::MAX, bytes[i], low);
                _mm512_maskz_compress_epi8(starts, _mm512_maskz_mov_epi8(part[i], b))
            });
            let count = starts.count_ones() as usize;
            for from in (0..count).step_by(16) {
                let quarter = |v: __m512i| {
                    _mm512_cvtepu8_epi32(match from / 16 {
                        0 => _mm512_castsi512_si128(v),
                        1 => _mm512_extracti32x4_epi32::<1>(v),
                        2 => _mm512_extracti32x4_epi32::<2>(v),
                        _ => _mm512_extracti32x4_epi32::<3>(v),
                    })
                };
                let gap = _mm512_or_si512(
                    quarter(part[0]),
                    _mm512_or_si512(
                        _mm512_slli_epi32::<7>(quarter(part[1])),
                        _mm512_slli_epi32::<14>(quarter(part[2])),
                    ),
                );
                // Running sum of gap + 1.
                let live = u16::MAX >> (16 - (count - from).min(16));
                let mut sum = _mm512_maskz_add_epi32(live, gap, one);
                sum = _mm512_add_epi32(sum, _mm512_alignr_epi32::<15>(sum, zero));
                sum = _mm512_add_epi32(sum, _mm512_alignr_epi32::<14>(sum, zero));
                sum = _mm512_add_epi32(sum, _mm512_alignr_epi32::<12>(sum, zero));
                sum = _mm512_add_epi32(sum, _mm512_alignr_epi32::<8>(sum, zero));
                sum = _mm512_add_epi32(sum, last);
                last = _mm512_permutexvar_epi32(top, sum);
                _mm512_storeu_si512(ids.as_mut_ptr().add(ids.len() + from).cast(), sum);
            }
            ids.set_len(ids.len() + count);
        }
        ensure!(bad == 0, "invalid group gap");
        ensure!(codes.last().is_none_or(|b| b < &128), "truncated group gap");
        Ok(())
    }
}

#[derive(Debug)]
pub struct Packed {
    data: memmap2::Mmap,
    end: usize,
    view: bool,
}
fn u32_at(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}
impl Packed {
    pub fn open(file: &File, metas: &[FieldChainBlockMeta]) -> Result<Self> {
        // SAFETY: packed files are published once. Neither the builder nor
        // converters modify a published layer while it can be mapped.
        let data = unsafe { memmap2::Mmap::map(file)? };
        ensure!(
            data.len() >= 8 + ENTRY * metas.len() && &data[..8] == MAGIC,
            "invalid g1 header"
        );
        let end = data.len() - ENTRY * metas.len();
        let layer = Self {
            data,
            end,
            view: false,
        };
        let map = Mapping::get();
        for (i, m) in metas.iter().enumerate() {
            let (off, len, n, _) = layer.entry(i);
            ensure!(
                off >= 8
                    && off <= end
                    && len > 1
                    && len <= end - off
                    && n > 0
                    && n <= m.count
                    && n as usize <= map.sets.len()
                    && m.count <= 7 * n
                    && m.count as usize <= CHECK_QSTATE_COUNT,
                "invalid g1 directory at {i}"
            );
        }
        Ok(layer)
    }
    #[inline]
    fn entry(&self, i: usize) -> (usize, usize, u32, u32) {
        let e = &self.data[self.end + ENTRY * i..][..ENTRY];
        (
            u64::from_le_bytes(e[..8].try_into().unwrap()) as usize,
            u32_at(&e[8..]) as usize,
            u32_at(&e[12..]),
            u32_at(&e[16..]),
        )
    }
    pub fn size(&self, i: usize) -> usize {
        self.entry(i).1
    }
    pub fn count(&self, i: usize) -> u32 {
        self.entry(i).2
    }
    pub fn groups(&mut self, metas: &mut [FieldChainBlockMeta]) -> u64 {
        self.view = true;
        let mut offset = 0;
        for (i, m) in metas.iter_mut().enumerate() {
            m.chain_offset = offset;
            m.count = self.count(i);
            offset += u64::from(m.count);
        }
        offset
    }
    /// Append the sorted group IDs of record i, skipping masks and the record
    /// check. `visit` verifies the same record when its own layer is swept.
    pub fn group_ids(&self, i: usize, ids: &mut Vec<u32>) -> Result<()> {
        let (off, len, n, _) = self.entry(i);
        let buf = &self.data[off..off + len];
        let from = ids.len();
        ids.reserve(n as usize);
        let codes = if buf[0] & MASKS != 0 {
            ensure!(len >= 7, "truncated mask record");
            let start = u32_at(&buf[len - 4..]) as usize;
            ensure!(start >= 2 && start < len - 4, "invalid mask offset");
            &buf[1..start]
        } else {
            &buf[1..]
        };
        if buf[0] & BITMAP != 0 {
            for (j, b) in codes.chunks(8).enumerate() {
                let mut word = [0; 8];
                word[..b.len()].copy_from_slice(b);
                let mut w = u64::from_le_bytes(word);
                while w != 0 {
                    ids.push(64 * j as u32 + w.trailing_zeros());
                    w &= w - 1;
                }
            }
        } else {
            let (mut next, mut gap, mut shift) = (0u32, 0u32, 0);
            for &b in codes {
                gap |= u32::from(b & 127) << shift;
                if b < 128 {
                    next += gap;
                    ids.push(next);
                    next += 1;
                    (gap, shift) = (0, 0);
                } else {
                    shift += 7;
                    ensure!(shift <= 14, "invalid group gap");
                }
            }
        }
        ensure!(ids.len() - from == n as usize, "invalid g1 block {i}");
        Ok(())
    }
    pub fn visit(
        &self,
        i: usize,
        m: &FieldChainBlockMeta,
        mut f: impl FnMut(u32, u8, &Members),
    ) -> Result<()> {
        let sets = &Mapping::get().sets;
        self.masks(i, m, |g, mask| f(g, mask, &sets[g as usize]))
    }
    /// Decode and verify record i as (group, surviving member mask).
    pub fn masks(
        &self,
        i: usize,
        m: &FieldChainBlockMeta,
        mut f: impl FnMut(u32, u8),
    ) -> Result<()> {
        let (off, len, n, hash) = self.entry(i);
        let buf = &self.data[off..off + len];
        let mode = buf[0];
        ensure!(mode <= 3, "invalid packed mode");
        let (codes, masks) = if mode & MASKS != 0 {
            ensure!(buf.len() >= 7, "truncated mask record");
            let end = buf.len() - 4;
            let start = u32_at(&buf[end..]) as usize;
            ensure!(start >= 2 && start < end, "invalid mask offset");
            (&buf[1..start], &buf[start..end])
        } else {
            (&buf[1..], &[][..])
        };
        let mut mask_bits = 0usize;
        let map = Mapping::get();
        let mut groups = 0usize;
        let mut states = 0u32;
        let mut emit = |g: usize| -> Result<()> {
            let full = *map.full.get(g).context("group out of range")?;
            let mask = if masks.is_empty() || full == 1 {
                full
            } else {
                let pos = mask_bits / 8;
                let shift = mask_bits % 8;
                let width = full.count_ones() as usize;
                let mut x = *masks.get(pos).context("truncated mask")? >> shift;
                if shift + width > 8 {
                    x |= *masks.get(pos + 1).context("truncated mask")? << (8 - shift);
                }
                mask_bits += width;
                x & full
            };
            ensure!(mask != 0 && mask & !full == 0, "invalid member mask");
            states += mask.count_ones();
            groups += 1;
            f(g as u32, mask);
            Ok(())
        };
        if mode & BITMAP != 0 {
            ensure!(
                codes.len() == map.sets.len().div_ceil(8),
                "wrong bitmap size"
            );
            for (j, &b) in codes.iter().enumerate() {
                let mut w = b;
                while w != 0 {
                    emit(8 * j + w.trailing_zeros() as usize)?;
                    w &= w - 1;
                }
            }
        } else {
            let mut shift = 0;
            let mut next = 0usize;
            for &b in codes {
                next += ((b & 127) as usize) << shift;
                if b < 128 {
                    emit(next)?;
                    next += 1;
                    shift = 0;
                } else {
                    shift += 7;
                    ensure!(shift <= 14, "invalid group gap");
                }
            }
            ensure!(shift == 0, "truncated group gap");
        }
        ensure!(
            mask_bits.div_ceil(8) == masks.len()
                && groups == n as usize
                && (self.view || states == m.count)
                && check(buf) ^ m.field_id ^ states.rotate_left(13) ^ n.rotate_left(25) == hash,
            "invalid g1 block {i}"
        );
        Ok(())
    }
    /// Decode and verify record i as a whole: the sorted group IDs, the runs of groups
    /// with the same bag as (first entry, position of the bag), and one member mask
    /// per group if some group is partially retained. `first` lists the first group
    /// of every bag in group order, closed by the group count. `fast` needs BMI2 and
    /// AVX-512 F, BW and VBMI2. Returns whether there are masks.
    #[allow(clippy::too_many_arguments)]
    pub fn rows(
        &self,
        i: usize,
        m: &FieldChainBlockMeta,
        first: &[u32],
        fast: bool,
        ids: &mut Vec<u32>,
        rows: &mut Vec<(u32, u32)>,
        masks: &mut Vec<u8>,
    ) -> Result<bool> {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = fast;
        ensure!(!self.view, "rows need the original layer");
        let (off, len, n, hash) = self.entry(i);
        let buf = &self.data[off..off + len];
        ensure!(
            check(buf) ^ m.field_id ^ m.count.rotate_left(13) ^ n.rotate_left(25) == hash,
            "invalid g1 block {i}"
        );
        let mode = buf[0];
        ensure!(mode <= 3, "invalid packed mode");
        let (codes, fields) = if mode & MASKS != 0 {
            ensure!(buf.len() >= 7, "truncated mask record");
            let end = buf.len() - 4;
            let start = u32_at(&buf[end..]) as usize;
            ensure!(start >= 2 && start < end, "invalid mask offset");
            (&buf[1..start], &buf[start..end])
        } else {
            (&buf[1..], &[][..])
        };
        let map = Mapping::get();
        ids.clear();
        if mode & BITMAP != 0 {
            ensure!(
                codes.len() == map.sets.len().div_ceil(8),
                "wrong bitmap size"
            );
            ids.reserve(n as usize);
            for (j, b) in codes.chunks(8).enumerate() {
                let mut word = [0; 8];
                word[..b.len()].copy_from_slice(b);
                let mut w = u64::from_le_bytes(word);
                while w != 0 {
                    ids.push(64 * j as u32 + w.trailing_zeros());
                    w &= w - 1;
                }
            }
        } else {
            #[cfg(target_arch = "x86_64")]
            if fast {
                // SAFETY: promised by the caller.
                unsafe { wide::read_gaps(codes, ids)? }
            } else {
                read_gaps(codes, ids)?;
            }
            #[cfg(not(target_arch = "x86_64"))]
            read_gaps(codes, ids)?;
        }
        let count = ids.len();
        ensure!(
            count == n as usize && ids.last().is_some_and(|&g| (g as usize) < map.sets.len()),
            "invalid g1 block {i}"
        );
        rows.clear();
        // Masks are written in full words of eight.
        masks.clear();
        masks.resize(if fields.is_empty() { 0 } else { count + 8 }, 0);
        let (mut states, mut bit, mut bad) = (0, 0, false);
        let (mut from, mut bag) = (0, 0);
        while from < count {
            while first[bag + 1] <= ids[from] {
                bag += 1;
            }
            let end = first[bag + 1];
            let to = from + ids[from..].iter().take_while(|&&g| g < end).count();
            rows.push((from as u32, bag as u32));
            // All groups of a bag have the same number of members.
            let full = map.full[ids[from] as usize];
            let width = full.count_ones() as usize;
            if fields.is_empty() {
                states += (to - from) * width;
            } else if width == 1 {
                // A singleton can only survive in full and is not stored.
                masks[from..to].fill(1);
                states += to - from;
            } else {
                for at in (from..to).step_by(8) {
                    // Eight fields take at most 7 + 56 bits.
                    let word = match fields.get(bit / 8..bit / 8 + 8) {
                        Some(w) => u64::from_le_bytes(w.try_into().unwrap()),
                        None => {
                            let rest = fields.get(bit / 8..).context("truncated mask")?;
                            let mut word = [0; 8];
                            word[..rest.len()].copy_from_slice(rest);
                            u64::from_le_bytes(word)
                        }
                    } >> (bit % 8);
                    #[cfg(target_arch = "x86_64")]
                    let eight = if fast {
                        // SAFETY: promised by the caller.
                        unsafe { wide::read_fields(word, full) }
                    } else {
                        read_fields(word, full)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let eight = read_fields(word, full);
                    let take = (to - at).min(8);
                    let used = u64::MAX >> (64 - 8 * take);
                    states += (eight & used).count_ones() as usize;
                    // Adding 127 carries into the top bit of every nonzero byte.
                    let some = (eight & used) + 0x7f7f_7f7f_7f7f_7f7f;
                    bad |= !some & used & 0x8080_8080_8080_8080 != 0;
                    masks[at..at + 8].copy_from_slice(&(eight & used).to_le_bytes());
                    bit += take * width;
                }
            }
            from = to;
        }
        masks.truncate(count);
        ensure!(!bad, "invalid member mask");
        ensure!(
            bit.div_ceil(8) == fields.len() && states == m.count as usize,
            "invalid g1 block {i}"
        );
        Ok(!fields.is_empty())
    }
    pub fn read(&self, i: usize, m: &FieldChainBlockMeta, mut emit: impl FnMut(u32)) -> Result<()> {
        if self.view {
            return self.visit(i, m, |g, _, _| emit(g));
        }
        BITS.with_borrow_mut(|bits| {
            let result = self.visit(i, m, |_, mut mask, set| {
                while mask != 0 {
                    let q = set.ids[mask.trailing_zeros() as usize] as usize;
                    bits[q / 64] |= 1 << (q % 64);
                    mask &= mask - 1;
                }
            });
            if let Err(e) = result {
                bits.fill(0);
                return Err(e);
            }
            for (j, v) in bits.iter_mut().enumerate() {
                let mut w = std::mem::take(v);
                while w != 0 {
                    emit((64 * j) as u32 + w.trailing_zeros());
                    w &= w - 1;
                }
            }
            Ok(())
        })
    }
}
thread_local! {static BITS:RefCell<Vec<u64>>=RefCell::new(vec![0;CHECK_QSTATE_COUNT.div_ceil(64)]);}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer_store::FieldChainLayer;
    use std::fs;

    #[test]
    fn exact_group_and_qid_views() -> Result<()> {
        let map = Mapping::get();
        let dir = std::env::temp_dir().join(format!("zxcl-g1-test-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let path = dir.join("layer");
        let mut w = Writer::new(&path)?;
        let mut encoder = Encoder::default();
        let mut expected = Vec::new();
        let mut group_ids = Vec::new();
        for (i, step) in [100003, 100003, 5, 1, 707].into_iter().enumerate() {
            let ids: Vec<u32> = (0..CHECK_QSTATE_COUNT as u32).step_by(step).collect();
            let bytes: Vec<u8> = ids
                .iter()
                .flat_map(|id| id.to_le_bytes().into_iter().take(3))
                .collect();
            let mut groups: Vec<u32> = ids.iter().map(|&id| map.by_qid[id as usize].0).collect();
            groups.sort_unstable();
            groups.dedup();
            group_ids.push(groups);
            expected.push(ids);
            let row = encoder.encode_u24(map, &bytes)?;
            w.push(i as u32, row)?;
        }
        assert!(w.reused >= 1);
        w.finish()?;
        let layer = FieldChainLayer::open_index_only(&path)?;
        for (i, ids) in expected.iter().enumerate() {
            assert_eq!(layer.read_block_chains(i), *ids);
        }
        let mut raw = Vec::new();
        let base = layer.read_block_range_chains_bytes_into_with_buf(1, 4, &mut raw);
        assert_eq!(base, expected[0].len() as u64);
        assert!(expected[1..4]
            .iter()
            .flatten()
            .copied()
            .eq((0..raw.len() / 3).map(|i| read_u24_le_at(&raw, i as u64))));
        // Whole records, with rows wherever the number of members changes.
        let mut first = vec![0];
        first.extend(
            (1..map.sets.len() as u32)
                .filter(|&g| map.full[g as usize] != map.full[g as usize - 1]),
        );
        first.push(map.sets.len() as u32);
        #[cfg(target_arch = "x86_64")]
        let fast = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vbmi2")
            && is_x86_feature_detected!("bmi2");
        #[cfg(not(target_arch = "x86_64"))]
        let fast = false;
        let packed = layer.packed.as_ref().unwrap();
        for (i, m) in layer.metas.iter().enumerate() {
            let mut want = Vec::new();
            packed.masks(i, m, |g, mask| want.push((g, mask)))?;
            for fast in [false, fast] {
                let (mut ids, mut rows, mut masks) = (Vec::new(), Vec::new(), Vec::new());
                let partial = packed.rows(i, m, &first, fast, &mut ids, &mut rows, &mut masks)?;
                assert_eq!(partial, want.iter().any(|w| w.1 != map.full[w.0 as usize]));
                if !partial {
                    masks = ids.iter().map(|&g| map.full[g as usize]).collect();
                }
                assert!(want.iter().copied().eq(ids.iter().copied().zip(masks)));
                for (j, &(from, bag)) in rows.iter().enumerate() {
                    let to = rows.get(j + 1).map_or(ids.len(), |r| r.0 as usize);
                    let range = first[bag as usize]..first[bag as usize + 1];
                    assert!(ids[from as usize..to].iter().all(|g| range.contains(g)));
                    assert!(to == ids.len() || !range.contains(&ids[to]));
                }
            }
        }
        // Every gap length, and gap lists that end within or between vectors.
        #[cfg(target_arch = "x86_64")]
        for n in (1..300).filter(|_| fast) {
            let gaps = (0..n).map(|i| [0, 1, 127, 128, 16_383, 16_384, 90][i * i % 7]);
            let (mut codes, mut want, mut next) = (Vec::new(), Vec::new(), 0);
            for mut gap in gaps {
                next += gap;
                want.push(next);
                next += 1;
                while gap >= 128 {
                    codes.push(gap as u8 | 128);
                    gap >>= 7;
                }
                codes.push(gap as u8);
            }
            let (mut a, mut b) = (Vec::new(), Vec::new());
            read_gaps(&codes, &mut a)?;
            // SAFETY: checked above.
            unsafe { wide::read_gaps(&codes, &mut b)? };
            assert_eq!(a, want);
            assert_eq!(b, want);
            *codes.last_mut().unwrap() |= 128;
            assert!(read_gaps(&codes, &mut a).is_err());
            // SAFETY: checked above.
            assert!(unsafe { wide::read_gaps(&codes, &mut b) }.is_err());
        }
        let groups = layer.group_view()?;
        for (i, ids) in group_ids.iter().enumerate() {
            assert_eq!(groups.read_block_chains(i), *ids);
        }
        drop(groups);
        let p = path.with_extension(EXT);
        let mut data = fs::read(&p)?;
        data[8] = 255;
        fs::write(&p, data)?;
        let bad = FieldChainLayer::open_index_only(&path)?;
        assert!(bad
            .packed
            .as_ref()
            .unwrap()
            .visit(0, &bad.metas[0], |_, _, _| {})
            .is_err());
        drop(bad);
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
