//! Rows of eight values: arithmetic, and recycled storage for whole layers.
use crate::huge::{Huge, Plain};
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Div, Mul};
use std::sync::Mutex;

#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
pub struct Row<F>(pub [F; 8]);
impl<F: Plain> Plain for Row<F> {}
impl Plain for f64 {}

/// f32 or f64. The row operations have explicit AVX code for kernels that were
/// compiled for it (`FAST`) and give the same bits without.
pub trait Real:
    Plain
    + PartialOrd
    + Send
    + Sync
    + Default
    + Add<Output = Self>
    + AddAssign
    + Mul<Output = Self>
    + Div<Output = Self>
    + 'static
{
    fn of(n: usize) -> Self;
    fn from_f64(x: f64) -> Self;
    fn f64(self) -> f64;
    /// A number below 2^16 in the bits of a normal value.
    fn tag(n: usize) -> Self;
    fn untag(self) -> usize;
    /// All bits set or none, for `and8`.
    fn mask(keep: bool) -> Self;
    /// Per lane b if b > a, else a.
    fn max8<const FAST: bool>(a: Row<Self>, b: Row<Self>) -> Row<Self>;
    fn add8<const FAST: bool>(a: Row<Self>, b: Row<Self>) -> Row<Self>;
    fn and8<const FAST: bool>(a: Row<Self>, mask: Row<Self>) -> Row<Self>;
    /// gamma * a / n
    fn mean8<const FAST: bool>(a: Row<Self>, gamma: Self, n: usize) -> Row<Self>;
    /// Whether one of the first seven lanes is positive.
    fn live8<const FAST: bool>(a: Row<Self>) -> bool;
}
#[inline(always)]
pub fn max<F: Real>(a: F, b: F) -> F {
    if b > a {
        b
    } else {
        a
    }
}

macro_rules! real {
    ($t:ty, $bits:ty, $n:literal, $load:ident, $store:ident, $set:ident, $zero:ident, $max:ident, $add:ident, $and:ident, $mul:ident, $div:ident, $cmp:ident, $sign:ident) => {
        impl Real for $t {
            fn of(n: usize) -> $t {
                n as $t
            }
            fn from_f64(x: f64) -> $t {
                x as $t
            }
            fn f64(self) -> f64 {
                f64::from(self)
            }
            #[inline(always)]
            fn tag(n: usize) -> $t {
                <$t>::from_bits((1.0 as $t).to_bits() | n as $bits)
            }
            #[inline(always)]
            fn untag(self) -> usize {
                self.to_bits() as usize & 0xFFFF
            }
            fn mask(keep: bool) -> $t {
                <$t>::from_bits(if keep { <$bits>::MAX } else { 0 })
            }
            #[inline(always)]
            fn max8<const FAST: bool>(a: Row<$t>, b: Row<$t>) -> Row<$t> {
                real!(@pair FAST, $n, $load, $store, a, b, |a, b| $max(b, a));
                Row(std::array::from_fn(|i| max(a.0[i], b.0[i])))
            }
            #[inline(always)]
            fn add8<const FAST: bool>(a: Row<$t>, b: Row<$t>) -> Row<$t> {
                real!(@pair FAST, $n, $load, $store, a, b, |a, b| $add(a, b));
                Row(std::array::from_fn(|i| a.0[i] + b.0[i]))
            }
            #[inline(always)]
            fn and8<const FAST: bool>(a: Row<$t>, mask: Row<$t>) -> Row<$t> {
                real!(@pair FAST, $n, $load, $store, a, mask, |a, b| $and(a, b));
                Row(std::array::from_fn(|i| <$t>::from_bits(a.0[i].to_bits() & mask.0[i].to_bits())))
            }
            #[inline(always)]
            fn mean8<const FAST: bool>(a: Row<$t>, gamma: $t, n: usize) -> Row<$t> {
                let n = n as $t;
                real!(@pair FAST, $n, $load, $store, a, a, |a, _| $div($mul($set(gamma), a), $set(n)));
                Row(std::array::from_fn(|i| gamma * a.0[i] / n))
            }
            #[inline(always)]
            fn live8<const FAST: bool>(a: Row<$t>) -> bool {
                #[cfg(target_arch = "x86_64")]
                if FAST {
                    use std::arch::x86_64::*;
                    let mut signs = 0;
                    for i in (0..8).step_by($n) {
                        // SAFETY: as for the pairs. 30 is "greater than", false for NaN.
                        signs |= unsafe { $sign($cmp::<30>($load(a.0.as_ptr().add(i)), $zero())) } << i;
                    }
                    return signs & 127 != 0;
                }
                a.0[..7].iter().fold(false, |live, &v| live | (v > 0.0))
            }
        }
    };
    (@pair $fast:ident, $n:literal, $load:ident, $store:ident, $a:ident, $b:ident, |$x:ident, $y:pat_param| $op:expr) => {
        #[cfg(target_arch = "x86_64")]
        if $fast {
            use std::arch::x86_64::*;
            let mut out = $a;
            for i in (0..8).step_by($n) {
                // SAFETY: rows are aligned and have eight lanes. `FAST` code only
                // runs after a check for AVX2, see `dispatch` in `sweep`.
                unsafe {
                    let ($x, $y) = ($load($a.0.as_ptr().add(i)), $load($b.0.as_ptr().add(i)));
                    $store(out.0.as_mut_ptr().add(i), $op);
                }
            }
            return out;
        }
    };
}
real!(
    f32,
    u32,
    8,
    _mm256_load_ps,
    _mm256_store_ps,
    _mm256_set1_ps,
    _mm256_setzero_ps,
    _mm256_max_ps,
    _mm256_add_ps,
    _mm256_and_ps,
    _mm256_mul_ps,
    _mm256_div_ps,
    _mm256_cmp_ps,
    _mm256_movemask_ps
);
real!(
    f64,
    u64,
    4,
    _mm256_load_pd,
    _mm256_store_pd,
    _mm256_set1_pd,
    _mm256_setzero_pd,
    _mm256_max_pd,
    _mm256_add_pd,
    _mm256_and_pd,
    _mm256_mul_pd,
    _mm256_div_pd,
    _mm256_cmp_pd,
    _mm256_movemask_pd
);

/// First row of a field, and the pairs that have rows. The upper four bits of
/// `pairs` hold a quarter of the number of rows, at most 15. A field without
/// rows has no pairs, and then `at` means nothing.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Head {
    at: u32,
    pub pairs: u32,
}
impl Plain for Head {}
/// The last lane of a row holds a tag. The last row of a field has this bit in it.
pub const LAST: usize = 1 << 15;

/// Rows per chunk and slab. All rows of a field are in one chunk.
const CHUNK: usize = 1 << 16;
const SLAB: usize = 1 << 22;
/// Most rows of one field: two sets of seven for 28 pairs.
const ROOM: usize = 2 * 7 * 28;

/// Memory of a slab, only used through its first row while the pool lives.
struct Slab<F> {
    first: *mut Row<F>,
    _memory: Huge<Row<F>>,
}
// SAFETY: plain memory. Who may use which rows is up to `Pool`.
unsafe impl<F: Send> Send for Slab<F> {}

/// Every window writes and discards gigabytes of rows that are read in a
/// scattered order. They live in slabs of huge pages that are used again.
pub struct Pool<F> {
    slabs: Mutex<Vec<Slab<F>>>,
    free: Mutex<Vec<u32>>,
    heads: Mutex<Vec<Huge<Head>>>,
}
impl<F: Plain> Pool<F> {
    pub fn new() -> Self {
        Self {
            slabs: Mutex::default(),
            free: Mutex::default(),
            heads: Mutex::default(),
        }
    }
    /// Storage for the rows of `n` fields.
    pub fn layer(&self, n: usize) -> Layer<'_, F> {
        let mut heads = self.heads.lock().unwrap();
        let heads = match heads.iter().position(|h| h.len() >= n) {
            Some(i) => heads.swap_remove(i),
            None => Huge::zeroed(n).expect("out of memory"),
        };
        Layer {
            pool: self,
            heads,
            n,
            slabs: Vec::new(),
            used: Mutex::default(),
        }
    }
    fn chunk(&self) -> (u32, *mut Row<F>) {
        const PER: usize = SLAB / CHUNK;
        let mut free = self.free.lock().unwrap();
        let mut slabs = self.slabs.lock().unwrap();
        if free.is_empty() {
            let from = slabs.len() * PER;
            // Row numbers have 32 bits.
            assert!(from + PER <= 1 << 16, "too many rows");
            let mut memory = Huge::zeroed(SLAB).expect("out of memory");
            slabs.push(Slab {
                first: memory.as_mut_ptr(),
                _memory: memory,
            });
            free.extend((from as u32..(from + PER) as u32).rev());
        }
        let id = free.pop().expect("just filled");
        let slab = slabs[id as usize / PER].first;
        // SAFETY: the chunk lies inside its slab.
        (id, unsafe { slab.add(id as usize % PER * CHUNK) })
    }
}

/// Rows of all fields of a layer.
pub struct Layer<'a, F: Plain> {
    pool: &'a Pool<F>,
    heads: Huge<Head>,
    n: usize,
    slabs: Vec<*const Row<F>>,
    used: Mutex<Vec<u32>>,
}
// SAFETY: every chunk has one writer, and rows are only read after `finish`.
unsafe impl<F: Plain + Sync> Sync for Layer<'_, F> {}
unsafe impl<F: Plain + Send> Send for Layer<'_, F> {}
impl<'a, F: Plain> Layer<'a, F> {
    pub fn parts(&mut self) -> (&mut [Head], Source<'_, F>) {
        (
            &mut self.heads[..self.n],
            Source {
                pool: self.pool,
                used: &self.used,
            },
        )
    }
    /// Make the written rows readable. All heads have to be set.
    pub fn finish(mut self) -> Self {
        let slabs = self.pool.slabs.lock().unwrap();
        self.slabs = slabs.iter().map(|s| s.first.cast_const()).collect();
        drop(slabs);
        self
    }
    pub fn len(&self) -> usize {
        self.n
    }
    #[inline(always)]
    pub fn head(&self, field: usize) -> &Head {
        &self.heads[field]
    }
    /// First row of a field that has rows.
    #[inline(always)]
    pub fn first(&self, head: &Head) -> *const Row<F> {
        debug_assert!(head.pairs != 0);
        let at = head.at as usize;
        self.slabs[at / SLAB].wrapping_add(at % SLAB)
    }
}
impl<F: Plain> Drop for Layer<'_, F> {
    fn drop(&mut self) {
        // Poisoned only if another thread panicked. Then nothing is used again.
        if let (Ok(mut free), Ok(used)) = (self.pool.free.lock(), self.used.get_mut()) {
            free.append(used);
        }
        if let (Ok(mut heads), Ok(none)) = (self.pool.heads.lock(), Huge::zeroed(0)) {
            heads.push(std::mem::replace(&mut self.heads, none));
        }
    }
}

/// Gives chunks to the writers of a layer.
pub struct Source<'a, F> {
    pool: &'a Pool<F>,
    used: &'a Mutex<Vec<u32>>,
}
impl<F> Clone for Source<'_, F> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<F> Copy for Source<'_, F> {}

pub struct Writer<'a, F> {
    source: Source<'a, F>,
    chunk: *mut Row<F>,
    /// Number of the first row of the chunk.
    from: u32,
    /// First row of the field and next free row.
    start: usize,
    end: usize,
    kind: PhantomData<&'a mut Row<F>>,
}
// SAFETY: a writer is the only one that uses its chunk.
unsafe impl<F: Send> Send for Writer<'_, F> {}
impl<'a, F: Real> Writer<'a, F> {
    pub fn new(source: Source<'a, F>) -> Self {
        Self {
            source,
            chunk: std::ptr::null_mut(),
            from: 0,
            start: CHUNK,
            end: CHUNK,
            kind: PhantomData,
        }
    }
    /// Start a field.
    #[inline(always)]
    pub fn open(&mut self) {
        if self.end + ROOM > CHUNK {
            let (id, chunk) = self.source.pool.chunk();
            self.source.used.lock().unwrap().push(id);
            (self.chunk, self.from, self.end) = (chunk, id * CHUNK as u32, 0);
        }
        self.start = self.end;
    }
    /// Write a row and keep it if it is `live`.
    #[inline(always)]
    pub fn push(&mut self, row: &Row<F>, live: bool) {
        assert!(self.end < CHUNK);
        // SAFETY: inside the chunk, which `open` has set before.
        unsafe { self.chunk.add(self.end).write(*row) };
        self.end += usize::from(live);
    }
    /// Finish a field whose rows belong to `pairs`.
    #[inline(always)]
    pub fn close(&mut self, pairs: u32) -> Head {
        let n = self.end - self.start;
        if n == 0 {
            return Head::default();
        }
        // SAFETY: this row was written after `open`.
        let tag = unsafe { &mut (*self.chunk.add(self.end - 1)).0[7] };
        *tag = F::tag(tag.untag() | LAST);
        Head {
            at: self.from + self.start as u32,
            pairs: pairs | (n.div_ceil(4).min(15) as u32) << 28,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values with ties, zeros of both signs, infinities and NaN.
    fn samples<F: Real>() -> Vec<Row<F>> {
        let list = [
            0.0,
            -0.0,
            1.5,
            -2.0,
            4353.7,
            f64::INFINITY,
            f64::NAN,
            1e-40,
            3.0,
        ];
        let row = |i: usize| {
            Row(std::array::from_fn(|j| {
                F::from_f64(list[(i * 5 + j * i + j) % list.len()])
            }))
        };
        (0..60).map(row).collect()
    }
    fn same<F: Real>(a: Row<F>, b: Row<F>) -> bool {
        let bits = |r: Row<F>| r.0.map(|x| x.f64().to_bits());
        bits(a) == bits(b)
    }
    fn compare<F: Real>() {
        let mask = Row(std::array::from_fn(|i| F::mask(i % 3 != 0)));
        for a in samples::<F>() {
            for b in samples::<F>() {
                assert!(same(F::max8::<true>(a, b), F::max8::<false>(a, b)));
                assert!(same(F::add8::<true>(a, b), F::add8::<false>(a, b)));
            }
            assert!(same(F::and8::<true>(a, mask), F::and8::<false>(a, mask)));
            let gamma = F::from_f64(0.83);
            assert!(same(
                F::mean8::<true>(a, gamma, 7),
                F::mean8::<false>(a, gamma, 7)
            ));
            assert_eq!(F::live8::<true>(a), F::live8::<false>(a));
        }
    }
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vector_code_gives_the_same_bits() {
        if is_x86_feature_detected!("avx2") {
            compare::<f32>();
            compare::<f64>();
        }
    }

    #[test]
    fn layers_come_back_from_the_pool() {
        let pool = Pool::<f32>::new();
        for round in 0..3 {
            let mut layer = pool.layer(1000);
            let (heads, source) = layer.parts();
            let mut out = Writer::new(source);
            for (i, head) in heads.iter_mut().enumerate() {
                out.open();
                for j in 0..i % 300 {
                    let mut row = Row([(i + j + round) as f32; 8]);
                    row.0[7] = f32::tag(j);
                    out.push(&row, j % 2 == 0);
                }
                *head = out.close(1);
            }
            let layer = layer.finish();
            for i in 0..1000 {
                let head = layer.head(i);
                let n = (i % 300).div_ceil(2);
                assert_eq!(head.pairs == 0, n == 0);
                for k in 0..n {
                    // SAFETY: field i has n rows.
                    let row = unsafe { &*layer.first(head).add(k) };
                    let last = if k + 1 == n { LAST } else { 0 };
                    assert_eq!(
                        (row.0[0], row.0[7].untag()),
                        ((i + 2 * k + round) as f32, 2 * k | last)
                    );
                }
            }
        }
        assert_eq!(pool.slabs.lock().unwrap().len(), 1);
    }
}
