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
