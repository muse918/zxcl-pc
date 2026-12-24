//! Hash-consed antichains ("option structures") shared by all threads.
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

const MIX: u64 = 0x517c_c1b7_2722_0a95;
/// The keys are hashes already.
#[derive(Default)]
struct Keep(u64);
impl Hasher for Keep {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys");
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x.wrapping_mul(MIX);
    }
}
type Shard = HashMap<u64, u32, BuildHasherDefault<Keep>>;

const CHUNK: usize = 1 << 12;
type Chunk = Box<[OnceLock<Box<[u32]>>]>;

/// Structures with the same number of placements left. Each is a sorted set of
/// structures of the level below. Ids start at 1, id 0 is a dead end.
pub struct Level {
    shards: Vec<Mutex<Shard>>,
    next: AtomicU32,
    chunks: Vec<OnceLock<Chunk>>,
}
impl Level {
    pub fn new() -> Self {
        let level = Self {
            shards: (0..256).map(|_| Mutex::default()).collect(),
            next: AtomicU32::new(0),
            chunks: (0..1 << 16).map(|_| OnceLock::new()).collect(),
        };
        level.intern(&[]);
        level
    }
    /// Number of ids including 0.
    pub fn len(&self) -> usize {
        self.next.load(Relaxed) as usize
    }
    #[inline]
    pub fn get(&self, id: u32) -> &[u32] {
        self.chunks[id as usize / CHUNK]
            .get()
            .and_then(|c| c[id as usize % CHUNK].get())
            .expect("ids come from this level")
    }
    pub fn intern(&self, set: &[u32]) -> u32 {
        let mut h = set.iter().fold(0u64, |h, &x| {
            (h.rotate_left(5) ^ (u64::from(x) + 1)).wrapping_mul(MIX)
        });
        let mut shard = self.shards[(h >> 56) as usize].lock().unwrap();
        loop {
            match shard.get(&h) {
                Some(&id) if self.get(id) == set => return id,
                // Two sets with the same hash. Probe the next key of the shard.
                Some(_) => h = h & (0xFF << 56) | h.wrapping_add(1) & !(0xFF << 56),
                None => break,
            }
        }
        let id = self.next.fetch_add(1, Relaxed);
        let chunk = self.chunks[id as usize / CHUNK]
            .get_or_init(|| (0..CHUNK).map(|_| OnceLock::new()).collect());
        chunk[id as usize % CHUNK]
            .set(set.into())
            .expect("ids are used once");
        shard.insert(h, id);
        id
    }
}

/// Domination among the ids of a finished level as a bit matrix: a <= b if every
/// element of a is dominated by an element of b. Dead ends are never compared.
pub struct Order {
    words: usize,
    bits: Vec<u64>,
}
impl Order {
    fn new(n: usize, le: impl Fn(u32, u32) -> bool + Sync) -> Self {
        let words = n.div_ceil(64);
        let mut bits = vec![0u64; n * words];
        bits.par_chunks_mut(words).enumerate().for_each(|(a, row)| {
            for b in (0..n).filter(|&b| le(a as u32, b as u32)) {
                row[b / 64] |= 1 << (b % 64);
            }
        });
        Self { words, bits }
    }
    /// Sets of pieces as bit masks, ordered by inclusion.
    pub fn of_pieces() -> Self {
        Self::new(128, |a, b| a & !b == 0)
    }
    pub fn of_level(level: &Level, below: &Order) -> Self {
        Self::new(level.len(), |a, b| {
            a != 0
                && b != 0
                && level
                    .get(a)
                    .iter()
                    .all(|&x| level.get(b).iter().any(|&y| below.le(x, y)))
        })
    }
    #[inline(always)]
    pub fn le(&self, a: u32, b: u32) -> bool {
        self.bits[a as usize * self.words + b as usize / 64] >> (b % 64) & 1 != 0
    }
}

const MEMO_BITS: u32 = 16;
/// Direct-mapped memory of recent joins, one per thread and level.
pub struct Memo {
    keys: Vec<u64>,
    ids: Vec<u32>,
}
impl Memo {
    pub fn new() -> Self {
        Self {
            keys: vec![0; 1 << MEMO_BITS],
            ids: vec![0; 1 << MEMO_BITS],
        }
    }
    /// Add element `e` to structure `a` and drop dominated elements.
    #[inline(always)]
    pub fn join(&mut self, level: &Level, order: &Order, a: u32, e: u32) -> u32 {
        // Never 0, because no element is a dead end.
        let key = u64::from(a) << 32 | u64::from(e);
        let slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - MEMO_BITS)) as usize;
        if self.keys[slot] != key {
            self.ids[slot] = join(level, order, a, e);
            self.keys[slot] = key;
        }
        self.ids[slot]
    }
}
#[cold]
fn join(level: &Level, order: &Order, a: u32, e: u32) -> u32 {
    let old = level.get(a);
    if old.iter().any(|&x| order.le(e, x)) {
        return a;
    }
    let mut set: Vec<u32> = old.iter().copied().filter(|&x| !order.le(x, e)).collect();
    set.push(e);
    set.sort_unstable();
    level.intern(&set)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_do_not_depend_on_the_order() {
        let (level, order) = (Level::new(), Order::of_pieces());
        let mut memo = Memo::new();
        let mut build = |list: &[u32]| list.iter().fold(0, |a, &e| memo.join(&level, &order, a, e));
        let a = build(&[0b11, 0b100, 0b1]);
        assert_eq!(a, build(&[0b1, 0b100, 0b11, 0b100]));
        assert_eq!(level.get(a), [0b11, 0b100]);
        let b = build(&[0b111]);
        let up = Order::of_level(&level, &order);
        assert!(up.le(a, b) && !up.le(b, a) && !up.le(0, a));
    }
}
