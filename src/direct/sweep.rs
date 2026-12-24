//! T(V0) for the boundary states with a given number of pieces in the bag,
//! without stored layers.
//!
//! A group of layer k with tail (s1, s2, s3, s4) only needs groups of layer k + 1
//! with tail (s2, s3, s4, r). For fixed (u3, u4) the sweep therefore runs from
//! layer 5 up to layer 3 on small windows and discards them. The free tail pieces
//! x and z of the windows are
//!   layer 5 (u3, u4, x, z), layer 4 (x, u3, u4, z), layer 3 (x, z, u3, u4).
//! The child of a group with (x, z) has x' = z, and z' is the reveal. Layer 2 sums
//! over u4 and layer 1 over u3.
//!
//! Every placement reveals one piece, so all groups of a layer have the same bag
//! size. With three or more pieces left the bag even follows from the visible
//! queue, and the values of a field that differ in one free piece only form one
//! vector of seven. A row holds the pair and one free piece fixed and has the
//! other one in its lanes. A parent collects the rows of its children by (pair, x).
//! Layer 5 has x in the lanes, so that the mean over the reveals at layer 4 is a
//! sum of rows. Layers 4 and 3 keep z in the lanes.
//!
//! With two pieces left the bag also depends on the piece m that entered the pair
//! last, and with one piece left on the one before it, y. Both cases use two sets
//! of rows, one for each piece of the pair as m. In the last case only three pieces
//! remain for (y, z), and their ordered pairs take the place of z.
//!
//! Reveals are added in ascending order and the discount applies to each placed
//! piece, like in the reference kernels, so that f32 results are bit-identical.
use super::antichain::Level;
use super::fields::Edges;
use super::plan::*;
use super::queue::*;
use super::rows::*;
use crate::huge::Huge;
use rayon::prelude::*;
use std::sync::OnceLock;
use std::time::Instant;

/// Bag size after a reveal.
const fn next(n: usize) -> usize {
    if n == 1 {
        7
    } else {
        n - 1
    }
}
/// Sets of rows for groups with n bag pieces.
const fn sides(n: usize) -> usize {
    if n <= 2 {
        2
    } else {
        1
    }
}
fn mask(pieces: &[usize]) -> u8 {
    pieces.iter().fold(0, |m, &p| m | 1 << p)
}
fn members(set: u8) -> impl Iterator<Item = usize> {
    (0..7).filter(move |p| set >> p & 1 != 0)
}
/// Tail of the groups with free pieces (x, z).
fn tail(layer: usize, window: usize, x: usize, z: usize) -> [usize; 4] {
    let (u3, u4) = (window / 7, window % 7);
    match layer {
        5 => [u3, u4, x, z],
        4 => [x, u3, u4, z],
        _ => [x, z, u3, u4],
    }
}
/// Number of z, or of (y, z) if the bag has one piece left. The group or state
/// follows the piece m and the pieces of the tail, of which z is one.
fn number(m: usize, tail: [usize; 4], z: usize, bag: u8) -> usize {
    if bag.count_ones() > 1 {
        return z;
    }
    let rest = 127 & !(mask(&tail) | 1 << m) | 1 << z;
    debug_assert_eq!(rest.count_ones(), 3);
    let y = rest & !bag & !(1 << z);
    let below = |bit: u8| (rest & (bit - 1)).count_ones() as usize;
    let (i, j) = (below(y), below(1 << z));
    2 * i + j - usize::from(j > i)
}

/// Values of terminals and of all structures at the groups that lead to them.
struct Late<F: Real> {
    /// [K5][bag]
    terminal: Vec<F>,
    /// [structure with four placements left][last tail piece of the state][bag]
    four: Vec<Vec<F>>,
    /// [structure with five placements left][number of the bag among those of its size]
    five: Huge<F>,
    done: usize,
    gamma: F,
    bags: Vec<u8>,
    number: [u8; 128],
}
/// Values of groups from the values of states. `v` and `out` are [queue][bag], the
/// last piece of the queue of `v` is the reveal.
fn expect<F: Real>(v: &[F], reward: F, gamma: F, out: &mut [F]) {
    for (v, out) in v.chunks_exact(7 * 128).zip(out.chunks_exact_mut(128)) {
        for bag in 1..128u8 {
            out[bag as usize] = mean(v, reward, gamma, bag);
        }
    }
}
#[inline(always)]
fn mean<F: Real>(v: &[F], reward: F, gamma: F, bag: u8) -> F {
    let mut sum = F::default();
    for r in members(bag) {
        sum += reward + v[r * 128 + after(bag, r as u8) as usize];
    }
    gamma * sum / F::of(bag.count_ones() as usize)
}
fn raise_all<F: Real>(to: &mut [F], from: &[F]) {
    for (t, &x) in to.iter_mut().zip(from) {
        *t = max(*t, x);
    }
}
impl<F: Real> Late<F> {
    /// `n` pieces are in the bag at layer 5.
    fn new(plan: &Plan, v0: &[F], gamma: F, n: usize) -> Self {
        let q = &plan.queue;
        let mut dense = vec![F::default(); PAIRS * 16807 * 128];
        for (&(k7, bag), &v) in q.states.iter().zip(v0) {
            dense[k7 as usize * 128 + bag as usize] = gamma * v;
        }
        let mut terminal = vec![F::default(); K5S * 128];
        let by_queue = dense.par_chunks(2401 * 128);
        let out = terminal.par_chunks_mut(343 * 128);
        out.zip(by_queue)
            .for_each(|(out, v)| expect(v, F::of(1), F::of(1), out));
        drop(dense);
        // One placement left: the best piece that can stay in hold.
        let mut used = [false; 128];
        for id in 1..plan.levels[0].len() {
            let sets = plan.levels[0].get(id as u32);
            sets.iter().for_each(|&m| used[m as usize] = true);
        }
        let mut below: Vec<Vec<F>> = (0..128u8)
            .into_par_iter()
            .map(|set| {
                if !used[set as usize] {
                    return Vec::new();
                }
                let mut v = vec![F::default(); 16807 * 128];
                for (t, v) in v.chunks_exact_mut(128).enumerate() {
                    for hold in members(set) {
                        let k5 = q.pair[hold][t / 2401] as usize * 2401 + t % 2401;
                        raise_all(v, &terminal[k5 * 128..][..128]);
                    }
                }
                let mut out = vec![F::default(); 2401 * 128];
                expect(&v, F::default(), gamma, &mut out);
                out
            })
            .collect();
        for (level, h) in plan.levels.iter().zip(2..=4) {
            let size = 7usize.pow(6 - h) * 128;
            below = (0..level.len() as u32)
                .into_par_iter()
                .map_init(
                    || vec![F::default(); size],
                    |v, id| {
                        v.fill(F::default());
                        level
                            .get(id)
                            .iter()
                            .for_each(|&e| raise_all(v, &below[e as usize]));
                        let mut out = vec![F::default(); size / 7];
                        expect(v, F::default(), gamma, &mut out);
                        out
                    },
                )
                .collect();
        }
        let bags: Vec<u8> = (1..128u8)
            .filter(|b| b.count_ones() as usize == n)
            .collect();
        let mut number = [0; 128];
        bags.iter()
            .zip(0..)
            .for_each(|(&b, i)| number[b as usize] = i);
        Self {
            terminal,
            four: below,
            five: Huge::zeroed(0).expect("empty"),
            done: 0,
            gamma,
            bags,
            number,
        }
    }

    /// Evaluate the structures that were found since the last call.
    fn grow(&mut self, level: &Level) {
        let (n, size, done) = (level.len(), self.bags.len(), self.done);
        if self.five.len() < n * size {
            let mut larger = Huge::zeroed(n.next_power_of_two() * size).expect("out of memory");
            larger[..done * size].copy_from_slice(&self.five[..done * size]);
            self.five = larger;
        }
        let (four, bags, gamma) = (&self.four, &self.bags, self.gamma);
        let new = self.five[done * size..n * size]
            .par_chunks_mut(size)
            .with_min_len(256);
        new.enumerate().for_each_init(
            || vec![F::default(); 7 * 128],
            |v, (i, out)| {
                v.fill(F::default());
                let set = level.get((done + i) as u32);
                set.iter().for_each(|&e| raise_all(v, &four[e as usize]));
                for (out, &bag) in out.iter_mut().zip(bags) {
                    *out = mean(v, F::default(), gamma, bag);
                }
            },
        );
        self.done = n;
    }
}

/// Queue rules of layer 4 or 3 in one window. The rows of layer 5 fix the reveal
/// and have z in the lanes, those of layer 4 the other way round.
struct Rules<F> {
    /// Layer 4 with three or more pieces: [x][reveal], lanes z whose bag has it.
    add: [[Row<F>; 7]; 7],
    /// Layer 4 with two pieces: [m][x][place of m among the rest], lanes z.
    pick: [[[Row<F>; 3]; 7]; 7],
    /// Otherwise: [m][x][number of z] -> what to add up from the maxima of
    /// (pair, x), as row * 8 + lane. `ZERO` is never raised.
    read: [[[[u8; 7]; 7]; 7]; 7],
    /// By entry of `Reach::sets`.
    want: Vec<Want>,
}
const ZERO: u8 = 63;
/// Wanted x by pair, and the pairs that a child must have by placed piece.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct Want {
    x: [u8; PAIRS],
    below: [u32; 7],
}

/// Where a child row goes: row of the maxima, pair, x as a bit.
type Target = (u16, u8, u8);
/// [placed piece][tag of the row][whether m is the second piece of the pair]
type Targets = [[[Target; 2]; 256]; 7];

/// Rows of maxima [pair * 7 + x][fixed piece of the child], rounded up.
const TABLE: usize = 2048;
struct Best<F> {
    rows: [Row<F>; TABLE],
    /// x in use by pair, and pairs in use.
    used: [u8; 32],
    pairs: u32,
}
impl<F: Real> Best<F> {
    fn new() -> Box<Self> {
        Box::new(Self {
            rows: [Row::default(); TABLE],
            used: [0; 32],
            pairs: 0,
        })
    }
}
/// Place of a layer-2 state (pair, t0..t4) among the maxima of its field.
fn place(pair: usize, t: [usize; 5], bag: u8) -> u16 {
    let tail = [t[1], t[2], t[3], t[4]];
    (((pair * 7 + t[0]) * 8 + t[1]) * 8 + number(t[0], tail, t[2], bag)) as u16
}

impl Plan {
    fn targets(&self) -> Box<Targets> {
        let q = &self.queue;
        let mut out = Box::new([[[(0, 0, 0); 2]; 256]; 7]);
        for (p, out) in out.iter_mut().enumerate() {
            for (tag, out) in out[..KEYS].iter_mut().enumerate() {
                let (a, b) = q.pieces[tag / 7];
                // The parent had m as t0 and kept the other piece in hold.
                *out = [(a, b), (b, a)].map(|(m, o)| {
                    let pair = q.pair[p][o as usize];
                    (
                        (u16::from(pair * 7 + m)) * 8 + (tag % 7) as u16,
                        pair,
                        1 << m,
                    )
                });
            }
        }
        out
    }

    fn rules<F: Real>(&self, layer: usize, window: usize, n: usize) -> Rules<F> {
        let mut rules = Rules {
            add: [[Row::default(); 7]; 7],
            pick: [[[Row::default(); 3]; 7]; 7],
            read: [[[[ZERO; 7]; 7]; 7]; 7],
            want: Vec::new(),
        };
        // Place of a value for reveal r, or for the number that takes its place.
        let at = |r: usize, z: usize| (if layer == 4 { r * 8 + z } else { z * 8 + r }) as u8;
        for (x, z) in (0..49).map(|i| (i / 7, i % 7)) {
            let tail = tail(layer, window, x, z);
            if n > 2 {
                let bag = 127 & !mask(&tail[n - 3..]);
                if bag.count_ones() as usize == n {
                    for (i, r) in members(bag).enumerate() {
                        rules.add[x][r].0[z] = F::mask(true);
                        rules
                            .read
                            .iter_mut()
                            .for_each(|read| read[x][z][i] = at(r, z));
                    }
                }
                continue;
            }
            // m, and with one piece left also y, are among the rest.
            let rest = 127 & !mask(&tail);
            if rest.count_ones() != 3 {
                continue;
            }
            for (place, m) in members(rest).enumerate() {
                if n == 2 {
                    // m is y for the child, and the bag has the other two pieces.
                    rules.pick[m][x][place].0[z] = F::mask(true);
                    rules.read[m][x][z][..2]
                        .copy_from_slice(&[at(2 * place, z), at(2 * place + 1, z)]);
                } else {
                    for r in members(rest & !(1 << m)) {
                        rules.read[m][x][number(m, tail, z, 1 << r)][0] = at(r, z);
                    }
                }
            }
        }
        let q = &self.queue;
        let sets = self.wanted(layer, window, n);
        sets.map(|set| {
            let mut want = Want::default();
            want.x.copy_from_slice(&set[..PAIRS]);
            for (pair, &x) in want.x.iter().enumerate() {
                for (p, o) in q.placements(pair) {
                    for m in members(x) {
                        want.below[p as usize] |= 1 << q.pair[o as usize][m];
                    }
                }
            }
            want
        })
        .collect_into_vec(&mut rules.want);
        rules
    }
}

#[inline(always)]
fn prefetch<T>(p: *const T) {
    // SAFETY: prefetching has no architectural effect for any address.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch(p.cast(), _MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}
/// Load the rows of a child early if it has a pair of `need`.
#[inline(always)]
fn fetch<F: Real>(child: &Layer<F>, t: usize, need: u32) {
    let head = child.head(t);
    if head.pairs & need != 0 {
        let first = child.first(head);
        let line = (64 / size_of::<Row<F>>()).max(1);
        for i in (0..(head.pairs >> 28) as usize * 4).step_by(line).take(12) {
            prefetch(first.wrapping_add(i));
        }
    }
}

/// Raise the maxima of a parent to the rows of a child that has a pair of `need`.
#[inline(always)]
fn raise<const FAST: bool, F: Real>(
    best: &mut Best<F>,
    targets: &[[Target; 2]; 256],
    need: u32,
    sides: usize,
    child: &Layer<F>,
    t: usize,
) {
    let head = child.head(t);
    if head.pairs & need == 0 {
        return;
    }
    let mut row = child.first(head);
    loop {
        // SAFETY: a field with pairs has rows from `first` up to one with `LAST`.
        let (from, tag) = unsafe { (&*row, (*row).0[7].untag()) };
        let both = &targets[tag & 255];
        let to = if sides == 2 {
            &both[tag >> 8 & 1..][..1]
        } else {
            &both[..]
        };
        for &(at, pair, x) in to {
            let max = &mut best.rows[at as usize % TABLE];
            *max = F::max8::<FAST>(*max, *from);
            best.used[pair as usize % 32] |= x;
            best.pairs |= 1 << (pair % 32);
        }
        if tag & LAST != 0 {
            return;
        }
        row = row.wrapping_add(1);
    }
}

/// Tag of a row: side, pair and fixed free piece.
#[inline(always)]
fn tag<F: Real>(side: usize, pair: usize, piece: usize) -> F {
    F::tag(side << 8 | (pair * 7 + piece))
}

struct Job<'a, F: Real> {
    down: &'a Edges,
    set: &'a [u32],
    /// Layer 4: two-line clears by field, and the child with their values.
    two: Option<(&'a [u8], usize)>,
    rules: &'a Rules<F>,
    targets: &'a Targets,
    pieces: &'a [(u8, u8); PAIRS],
    child: &'a Layer<'a, F>,
    gamma: F,
}

/// Rows of consecutive fields of layer 4 or 3 with N pieces in the bag.
#[inline(always)]
fn parents<const FAST: bool, F: Real, const N: usize>(
    job: &Job<F>,
    from: usize,
    heads: &mut [Head],
    out: &mut Writer<F>,
) {
    let Job {
        down,
        set,
        two,
        rules,
        targets,
        pieces,
        child,
        gamma,
    } = *job;
    let below = sides(next(N));
    let mut best = Best::new();
    for (field, head) in (from..).zip(heads) {
        if let Some(&s) = set.get(field + 4) {
            prefetch(&rules.want[s as usize]);
        }
        for &t in down.all(field + 4) {
            prefetch(child.head(t as usize));
        }
        if let Some(&s) = set.get(field + 2) {
            for (p, &need) in rules.want[s as usize].below.iter().enumerate() {
                for &t in down.of(field + 2, p) {
                    fetch(child, t as usize, need);
                }
            }
        }
        let want = &rules.want[set[field] as usize];
        for (p, (&need, targets)) in want.below.iter().zip(targets).enumerate() {
            for &t in down.of(field, p) {
                raise::<FAST, F>(&mut best, targets, need, below, child, t as usize);
            }
            if let Some((_, clear)) = two.filter(|(two, _)| two[field] >> p & 1 != 0) {
                raise::<FAST, F>(&mut best, targets, need, below, child, clear);
            }
        }
        out.open();
        let (mut pairs, mut found) = (std::mem::take(&mut best.pairs), 0);
        while pairs != 0 {
            let pair = pairs.trailing_zeros() as usize % PAIRS;
            pairs &= pairs - 1;
            let mut used = std::mem::take(&mut best.used[pair]);
            while used != 0 {
                let x = used.trailing_zeros() as usize % 7;
                used &= used - 1;
                let at = (pair * 7 + x) * 8 % TABLE;
                let v: &mut [Row<F>; 8] =
                    (&mut best.rows[at..at + 8]).try_into().expect("eight rows");
                if want.x[pair] >> x & 1 != 0 {
                    let (a, b) = pieces[pair];
                    // With three pieces or more m does not matter.
                    let sides = if N > 2 || a == b { 1 } else { 2 };
                    for (side, m) in [a, b].into_iter().enumerate().take(sides) {
                        let m = m as usize % 7;
                        let mut sum = Row::<F>::default();
                        if two.is_none() || N == 1 {
                            for (sum, read) in sum.0.iter_mut().zip(&rules.read[m][x]) {
                                for &at in &read[..N] {
                                    *sum += v[at as usize / 8 % 8].0[at as usize % 8];
                                }
                            }
                        } else if N == 2 {
                            for (v, mask) in v.chunks_exact(2).zip(&rules.pick[m][x]) {
                                let both = F::add8::<FAST>(v[0], v[1]);
                                sum = F::add8::<FAST>(sum, F::and8::<FAST>(both, *mask));
                            }
                        } else {
                            for (v, mask) in v.iter().zip(&rules.add[x]) {
                                sum = F::add8::<FAST>(sum, F::and8::<FAST>(*v, *mask));
                            }
                        }
                        let live = F::live8::<FAST>(sum);
                        let mut row = F::mean8::<FAST>(sum, gamma, N);
                        row.0[7] = tag(side, pair, x);
                        out.push(&row, live);
                        found |= u32::from(live) << pair;
                    }
                }
                v.fill(Row::default());
            }
        }
        *head = out.close(found);
    }
}

/// Where the values of a layer-5 key are: row of its pair, reveal, bag number.
type Reads = Vec<(u8, u8, u8)>;
/// Rows of a layer-5 pair, [side * 8 + number of z].
type Pair<F> = [Row<F>; 16];

/// Write the live rows of a pair.
#[inline(always)]
fn flush<const FAST: bool, F: Real>(
    rows: &Pair<F>,
    pair: usize,
    sides: usize,
    out: &mut Writer<F>,
) {
    for side in 0..sides {
        for i in 0..7 {
            let mut row = rows[side * 8 + i];
            let live = F::live8::<FAST>(row);
            row.0[7] = tag(side, pair, i);
            out.push(&row, live);
        }
    }
}

struct Values<'a, F: Real> {
    late: &'a Late<F>,
    reads: &'a [Reads],
    want: &'a [Set],
    sides: usize,
}

/// Rows of a block of layer-5 fields.
#[inline(always)]
fn values<const FAST: bool, F: Real>(
    job: &Values<F>,
    five: &Five,
    set: &[u32],
    heads: &mut [Head],
    out: &mut Writer<F>,
) {
    let Values {
        late,
        reads,
        want,
        sides,
    } = *job;
    let size = late.bags.len();
    let mut rows: Pair<F> = [Row::default(); 16];
    for ((&s, range), head) in set.iter().zip(five.start.windows(2)).zip(heads) {
        let want = &want[s as usize];
        out.open();
        let (mut now, mut pairs) = (0, 0u32);
        let mut data = five.data[range[0] as usize..range[1] as usize].iter();
        while let Some(&h) = data.next() {
            let (key, mut reveals) = ((h & 255) as usize, h >> 8);
            // Places without a structure stay at 0, the dead end.
            let mut ids = [0; 7];
            while reveals != 0 {
                ids[reveals.trailing_zeros() as usize % 7] = Five::id(&mut data) as usize * size;
                reveals &= reveals - 1;
            }
            let (pair, x) = (key / 7, key % 7);
            if want[pair] >> x & 1 == 0 || reads[key].is_empty() {
                continue;
            }
            if pair != now && pairs != 0 {
                flush::<FAST, F>(&rows, now, sides, out);
                rows = [Row::default(); 16];
            }
            now = pair;
            pairs |= 1 << pair;
            for &(row, r, bag) in &reads[key] {
                rows[row as usize % 16].0[x] = late.five[ids[r as usize % 7] + bag as usize];
            }
        }
        if pairs != 0 {
            flush::<FAST, F>(&rows, now, sides, out);
            rows = [Row::default(); 16];
        }
        *head = out.close(pairs);
    }
}

struct Upper<'a, F: Real> {
    down: &'a Edges,
    /// (group, place among the maxima)
    items: &'a [(u32, u16)],
    targets: &'a Targets,
    child: &'a Layer<'a, F>,
    sides: usize,
}

/// Add one reveal to the groups of a layer-2 field.
#[inline(always)]
fn upper<const FAST: bool, F: Real>(
    job: &Upper<F>,
    field: usize,
    best: &mut Best<F>,
    sums: &mut [F],
) {
    let Upper {
        down,
        items,
        targets,
        child,
        sides,
    } = *job;
    let all = down.all(field);
    let mut done = 0;
    for (p, targets) in targets.iter().enumerate() {
        for &t in down.of(field, p) {
            done += 1;
            if let Some(&t) = all.get(done + 2) {
                fetch(child, t as usize, u32::MAX);
            }
            raise::<FAST, F>(best, targets, u32::MAX, sides, child, t as usize);
        }
    }
    for &(group, at) in items {
        let at = at as usize % (8 * TABLE);
        sums[group as usize] += best.rows[at / 8].0[at % 8];
    }
    best.rows[..KEYS * 8].fill(Row::default());
    (best.used, best.pairs) = ([0; 32], 0);
}

/// Compile a kernel for newer processors as well and choose at run time.
macro_rules! dispatch {
    ($name:ident, $kernel:ident, [$($given:tt)*], [$($use:tt)*], ($($arg:ident: $t:ty),*)) => {
        fn $name<$($given)*>($($arg: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
                fn fast<$($given)*>($($arg: $t),*) {
                    $kernel::<true, $($use)*>($($arg),*)
                }
                if is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("bmi1")
                    && is_x86_feature_detected!("bmi2")
                    && is_x86_feature_detected!("lzcnt")
                    && is_x86_feature_detected!("popcnt")
                {
                    // SAFETY: all features were just checked.
                    return unsafe { fast::<$($use)*>($($arg),*) };
                }
            }
            $kernel::<false, $($use)*>($($arg),*)
        }
    };
}
dispatch!(run_parents, parents, [F: Real, const N: usize], [F, N], (job: &Job<F>, from: usize, heads: &mut [Head], out: &mut Writer<F>));
dispatch!(run_values, values, [F: Real], [F], (job: &Values<F>, five: &Five, set: &[u32], heads: &mut [Head], out: &mut Writer<F>));
dispatch!(run_upper, upper, [F: Real], [F], (job: &Upper<F>, field: usize, best: &mut Best<F>, sums: &mut [F]));

/// Layer-5 structures by window, kept between sweeps if there is room for them.
pub struct Cache {
    keep: bool,
    windows: Vec<OnceLock<Vec<Five>>>,
}
impl Cache {
    pub fn new(keep: bool) -> Self {
        Self {
            keep,
            windows: (0..49).map(|_| OnceLock::new()).collect(),
        }
    }
}

/// Seconds spent in each part of a sweep.
#[derive(Default, Debug, Clone)]
pub struct Timing {
    pub structures: f64,
    pub late: f64,
    pub layer5: f64,
    pub layer4: f64,
    pub layer3: f64,
    pub upper: f64,
}
struct Clock(Instant);
impl Clock {
    fn lap(&mut self, to: &mut f64) {
        let now = Instant::now();
        *to += (now - self.0).as_secs_f64();
        self.0 = now;
    }
}

/// Groups (K5, bag) of some windows with `n` pieces in the bag, and their numbers
/// by `Queue::line`.
fn groups(
    q: &Queue,
    windows: impl Iterator<Item = usize>,
    n: usize,
) -> (Vec<u32>, Vec<(usize, u8)>) {
    let (mut numbers, mut list) = (vec![u32::MAX; q.bags.len()], Vec::new());
    for w in windows {
        for g in q.groups[w].iter().filter(|g| g.width as usize == n) {
            let k5 = (g.pair as usize * 7 + g.s1 as usize) * 343 + w;
            numbers[q.line(k5, g.bag)] = list.len() as u32;
            list.push((k5, g.bag));
        }
    }
    (numbers, list)
}

impl Plan {
    /// T(V0) in qid order for the boundary states with `bag` pieces in the bag,
    /// zero elsewhere.
    pub fn sweep<F: Real>(
        &self,
        v0: &[F],
        gamma: F,
        bag: usize,
        cache: &Cache,
        time: &mut Timing,
    ) -> Vec<F> {
        let (q, f) = (&self.queue, &self.fields);
        assert_eq!(v0.len(), q.states.len());
        let n: [usize; 6] = std::array::from_fn(|k| bag_size(bag, k));
        let mut clock = Clock(Instant::now());
        let mut late = Late::new(self, v0, gamma, n[5]);
        clock.lap(&mut time.late);
        let (targets, pool) = (self.targets(), Pool::new());
        let (numbers1, list1) = groups(q, 0..343, n[1]);
        let mut ones = vec![F::default(); f.down[1].len() * list1.len()];
        for u3 in 0..7 {
            let (numbers2, list2) = groups(q, (0..49).map(|w| w * 7 + u3), n[2]);
            let mut twos = vec![F::default(); f.down[2].len() * list2.len()];
            for u4 in 0..7 {
                let window = u3 * 7 + u4;
                let new;
                let five = if cache.keep {
                    cache.windows[window].get_or_init(|| self.structures(window))
                } else {
                    new = self.structures(window);
                    &new
                };
                clock.lap(&mut time.structures);
                late.grow(&self.levels[3]);
                clock.lap(&mut time.late);
                let layer5 = self.layer5(window, n[5], five, &late, &pool);
                clock.lap(&mut time.layer5);
                let layer4 = self.layer(4, window, n[4], gamma, &targets, &layer5, &pool);
                drop(layer5);
                clock.lap(&mut time.layer4);
                let layer3 = self.layer(3, window, n[3], gamma, &targets, &layer4, &pool);
                drop(layer4);
                clock.lap(&mut time.layer3);
                self.layer2(u4, n[2], &targets, &layer3, &list2, &mut twos);
                clock.lap(&mut time.upper);
            }
            twos.par_iter_mut()
                .for_each(|v| *v = gamma * *v / F::of(n[2]));
            self.layer1(u3, &list1, &numbers2, list2.len(), &twos, &mut ones);
            clock.lap(&mut time.upper);
        }
        ones.par_iter_mut()
            .for_each(|v| *v = gamma * *v / F::of(n[1]));
        let mut best = vec![F::default(); 7 * list1.len()];
        for (p, best) in best.chunks_exact_mut(list1.len()).enumerate() {
            for &t in f.down[0].of(0, p) {
                raise_all(best, &ones[t as usize * list1.len()..][..list1.len()]);
            }
        }
        let value = |&(k7, now): &(u32, u8)| {
            if now.count_ones() as usize != bag {
                return F::default();
            }
            let (t0, rest) = (k7 as usize / 2401 % 7, k7 as usize % 2401);
            let choices = q.placements(k7 as usize / 16807).map(|(p, o)| {
                let k5 = q.pair[o as usize][t0] as usize * 2401 + rest;
                best[p as usize * list1.len() + numbers1[q.line(k5, now)] as usize]
            });
            choices.fold(F::default(), max)
        };
        let out = q.states.iter().map(value).collect();
        clock.lap(&mut time.upper);
        out
    }

    /// Layer-5 rows of a window, with one more field for two-line clears.
    fn layer5<'a, F: Real>(
        &self,
        window: usize,
        n: usize,
        five: &[Five],
        late: &Late<F>,
        pool: &'a Pool<F>,
    ) -> Layer<'a, F> {
        let q = &self.queue;
        let mut reads: Vec<Reads> = vec![Vec::new(); KEYS];
        let mut clear: Vec<Pair<F>> = vec![[Row::default(); 16]; PAIRS];
        for (key, reads) in reads.iter_mut().enumerate() {
            let (pair, x) = (key / 7, key % 7);
            let (a, b) = q.pieces[pair];
            for r in 0..7 {
                let tail = tail(5, window, x, r);
                let k5 = tail.iter().fold(pair, |k, p| k * 7 + p);
                for bag in q
                    .lines(k5)
                    .map(|i| q.bags[i])
                    .filter(|b| b.count_ones() as usize == n)
                {
                    let mut add = |row: usize| {
                        reads.push((row as u8, r as u8, late.number[bag as usize]));
                        clear[pair][row].0[x] = late.terminal[k5 * 128 + bag as usize];
                    };
                    if n > 2 {
                        add(r);
                        continue;
                    }
                    // m is one of the pieces that the bag has lost earlier.
                    let gone = 127 & !(mask(&tail) | bag);
                    for (side, m) in [a, b]
                        .into_iter()
                        .enumerate()
                        .take(if a == b { 1 } else { 2 })
                    {
                        if gone >> m & 1 != 0 {
                            add(side * 8 + number(m as usize, tail, r, bag));
                        }
                    }
                }
            }
        }
        let want: Vec<Set> = self.wanted(5, window, n).collect();
        let job = Values {
            late,
            reads: &reads,
            want: &want,
            sides: sides(n),
        };
        let set = &self.reach[5].of;
        let mut layer = pool.layer(set.len() + 1);
        let (heads, source) = layer.parts();
        let (last, heads) = heads.split_last_mut().expect("one more field");
        let blocks = five
            .par_iter()
            .zip(set.par_chunks(BLOCK))
            .zip(heads.par_chunks_mut(BLOCK));
        blocks.for_each_init(
            || Writer::new(source),
            |out, ((five, set), heads)| run_values(&job, five, set, heads, out),
        );
        let mut out = Writer::new(source);
        out.open();
        for (pair, rows) in clear.iter().enumerate() {
            flush::<false, F>(rows, pair, sides(n), &mut out);
        }
        *last = out.close((1 << PAIRS) - 1);
        layer.finish()
    }

    /// Layer 4 or 3 of a window.
    fn layer<'a, F: Real>(
        &self,
        layer: usize,
        window: usize,
        n: usize,
        gamma: F,
        targets: &Targets,
        child: &Layer<F>,
        pool: &'a Pool<F>,
    ) -> Layer<'a, F> {
        let f = &self.fields;
        let job = Job {
            down: &f.down[layer],
            set: &self.reach[layer].of,
            two: (layer == 4).then(|| (&f.two[..], child.len() - 1)),
            rules: &self.rules(layer, window, n),
            targets,
            pieces: &self.queue.pieces,
            child,
            gamma,
        };
        let run: fn(&Job<F>, usize, &mut [Head], &mut Writer<F>) = match n {
            1 => run_parents::<F, 1>,
            2 => run_parents::<F, 2>,
            3 => run_parents::<F, 3>,
            4 => run_parents::<F, 4>,
            5 => run_parents::<F, 5>,
            6 => run_parents::<F, 6>,
            _ => run_parents::<F, 7>,
        };
        // Layer 3 has fewer fields with more children.
        let size = if layer == 4 { BLOCK } else { BLOCK / 32 };
        let mut layer = pool.layer(job.down.len());
        let (heads, source) = layer.parts();
        heads.par_chunks_mut(size).enumerate().for_each_init(
            || Writer::new(source),
            |out, (b, heads)| run(&job, b * size, heads, out),
        );
        layer.finish()
    }

    /// Add reveal u4 to layer-2 groups. `list` has the groups of `sums` by field.
    fn layer2<F: Real>(
        &self,
        u4: usize,
        n: usize,
        targets: &Targets,
        child: &Layer<F>,
        list: &[(usize, u8)],
        sums: &mut [F],
    ) {
        let mut items = Vec::new();
        for (i, &(k5, bag)) in list.iter().enumerate().filter(|(_, g)| g.1 >> u4 & 1 != 0) {
            let t = [k5 / 343 % 7, k5 / 49 % 7, k5 / 7 % 7, k5 % 7, u4];
            items.push((i as u32, place(k5 / 2401, t, after(bag, u4 as u8))));
        }
        let job = Upper {
            down: &self.fields.down[2],
            items: &items,
            targets,
            child,
            sides: sides(next(n)),
        };
        let fields = sums.par_chunks_mut(list.len()).enumerate();
        fields.for_each_init(Best::new, |best, (field, sums)| {
            run_upper(&job, field, best, sums)
        });
    }

    /// Add reveal u3 to layer-1 groups. `below` has `size` groups by field.
    fn layer1<F: Real>(
        &self,
        u3: usize,
        list: &[(usize, u8)],
        numbers: &[u32],
        size: usize,
        below: &[F],
        sums: &mut [F],
    ) {
        let (q, down) = (&self.queue, &self.fields.down[1]);
        // Group and both options, for equal pieces twice the same.
        let mut items = Vec::new();
        for (i, &(k5, bag)) in list.iter().enumerate().filter(|(_, g)| g.1 >> u3 & 1 != 0) {
            let (s1, rest) = (k5 / 343 % 7, k5 % 343 * 7 + u3);
            let mut options = q.placements(k5 / 2401).map(|(p, o)| {
                let k5 = q.pair[o as usize][s1] as usize * 2401 + rest;
                p as usize * size + numbers[q.line(k5, after(bag, u3 as u8))] as usize
            });
            let first = options.next().expect("one placement");
            items.push((i, first, options.next().unwrap_or(first)));
        }
        sums.par_chunks_mut(list.len()).enumerate().for_each_init(
            || vec![F::default(); 7 * size],
            |best, (field, sums)| {
                best.fill(F::default());
                for (p, best) in best.chunks_exact_mut(size).enumerate() {
                    for &t in down.of(field, p) {
                        raise_all(best, &below[t as usize * size..][..size]);
                    }
                }
                for &(group, a, b) in &items {
                    sums[group] += max(best[a], best[b]);
                }
            },
        );
    }
}
