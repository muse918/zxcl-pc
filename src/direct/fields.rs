//! Exact quotient of the field graph. Two fields of a layer are merged when
//! every placed piece leads to the same set of merged target fields.
use crate::graph::{HASH_LENGTH, PIECE_COUNT, TWO_LINE_HASH};
use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

const NONE: u32 = u32::MAX;
/// In a key: a two-line clear.
const TWO: u32 = NONE - 1;

/// Targets by (field class, placed piece).
#[derive(Default)]
pub struct Edges {
    start: Vec<u32>,
    to: Vec<u32>,
}
impl Edges {
    /// Number of field classes.
    pub fn len(&self) -> usize {
        self.start.len() / 7
    }
    #[inline(always)]
    pub fn of(&self, field: usize, piece: usize) -> &[u32] {
        let i = 7 * field + piece;
        &self.to[self.start[i] as usize..self.start[i + 1] as usize]
    }
    /// All targets of a field, empty past the last field.
    #[inline(always)]
    pub fn all(&self, field: usize) -> &[u32] {
        match (self.start.get(7 * field), self.start.get(7 * field + 7)) {
            (Some(&a), Some(&b)) => &self.to[a as usize..b as usize],
            _ => &[],
        }
    }
}

pub struct Fields {
    /// Layers 0 to 8, with the targets in the next layer. Layer 0 is the empty field.
    pub down: Vec<Edges>,
    /// Layer 9: pieces that complete the four-line clear.
    pub four: Vec<u8>,
    /// Layer 4: pieces that complete a two-line clear.
    pub two: Vec<u8>,
    /// Fields of each layer from which a clear can be reached.
    pub physical: Vec<usize>,
}

/// graph.bin with the position of every record. The number of fields differs
/// between rule sets. A graph with more than 2^24 fields has targets of four
/// bytes instead of three. The last record is the four-line clear.
struct Raw {
    bytes: Vec<u8>,
    at: Vec<u32>,
    width: usize,
}
impl Raw {
    fn new(bytes: Vec<u8>) -> Result<Self> {
        ensure!(u32::try_from(bytes.len()).is_ok(), "graph too large");
        let mut raw = Self {
            bytes,
            at: Vec::new(),
            width: 0,
        };
        for width in [3, 4] {
            let Some(at) = Self::records(&raw.bytes, width) else {
                continue;
            };
            (raw.at, raw.width) = (at, width);
            let n = raw.len() as u32;
            let valid = |field| {
                let mut valid = true;
                raw.edges(field, |_, t| valid &= t < n);
                valid
            };
            if (0..n).into_par_iter().all(valid) {
                return Ok(raw);
            }
        }
        bail!("not a graph.bin file, or a truncated one")
    }
    /// Start of every record if the whole file consists of records.
    fn records(bytes: &[u8], width: usize) -> Option<Vec<u32>> {
        let mut at = Vec::with_capacity(bytes.len() / 24);
        let mut p = 0;
        while p < bytes.len() {
            at.push(p as u32);
            p += HASH_LENGTH;
            for _ in 0..PIECE_COUNT {
                p += 1 + width * *bytes.get(p)? as usize;
            }
        }
        (p == bytes.len() && p > 0).then_some(at)
    }
    fn len(&self) -> usize {
        self.at.len()
    }
    fn find(&self, hash: u64, accept: impl Fn(u32) -> bool + Sync) -> Option<u32> {
        let key = &hash.to_be_bytes()[8 - HASH_LENGTH..];
        let same = |f: &u32| &self.bytes[self.at[*f as usize] as usize..][..HASH_LENGTH] == key;
        (0..self.len() as u32)
            .into_par_iter()
            .find_first(|f| same(f) && accept(*f))
    }
    fn edges(&self, field: u32, mut f: impl FnMut(usize, u32)) {
        let mut p = self.at[field as usize] as usize + HASH_LENGTH;
        for piece in 0..PIECE_COUNT {
            let n = self.width * self.bytes[p] as usize;
            for b in self.bytes[p + 1..][..n].chunks_exact(self.width) {
                f(piece, b.iter().rev().fold(0, |t, &b| t << 8 | u32::from(b)));
            }
            p += 1 + n;
        }
    }
}

/// Classes of a block of fields and the keys of the classes that it found.
type Part = (Vec<u32>, Vec<Box<[u32]>>);

impl Fields {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        let raw = Raw::new(bytes)?;
        let two = raw.find(TWO_LINE_HASH, |_| true).unwrap_or(NONE);
        let moves = |field| {
            let mut any = false;
            raw.edges(field, |_, _| any = true);
            any
        };
        let root = raw
            .find(0, moves)
            .context("no moves from the empty field")?;
        let layers = Self::layers(&raw, root, two);
        let end = raw.len() as u32 - 1;
        let mut class = vec![NONE; raw.len()];
        let mut down: Vec<Edges> = (0..9).map(|_| Edges::default()).collect();
        let mut physical = vec![0; 10];
        let (mut fours, mut twos) = (Vec::new(), Vec::new());
        for k in (0..10).rev() {
            let parts: Vec<Part> = layers[k]
                .par_chunks(1 << 15)
                .map(|fields| {
                    merge(fields, |field, list| {
                        raw.edges(field, |p, t| match (k, t) {
                            (9, _) => list[p].extend((t == end).then_some(0)),
                            (4, _) if t == two => list[p].push(TWO),
                            _ => list[p].extend(Some(class[t as usize]).filter(|&c| c != NONE)),
                        });
                    })
                })
                .collect();
            // Only the classes of this layer are needed from here on.
            if k < 9 {
                layers[k + 1].iter().for_each(|&f| class[f as usize] = NONE);
            }
            let mut ids = HashMap::<Box<[u32]>, u32>::new();
            let mut edges = Edges {
                start: vec![0],
                to: Vec::new(),
            };
            let mut fields = layers[k].iter();
            for (of, keys) in parts {
                let map: Vec<u32> = keys
                    .into_iter()
                    .map(|key| {
                        let next = ids.len() as u32;
                        *ids.entry(key).or_insert_with_key(|key| {
                            let mut mask = 0;
                            for (p, list) in key.split(|&c| c == NONE).take(7).enumerate() {
                                for &c in list {
                                    if k == 9 || c == TWO {
                                        mask |= 1 << p;
                                    } else {
                                        edges.to.push(c);
                                    }
                                }
                                edges.start.push(edges.to.len() as u32);
                            }
                            match k {
                                9 => fours.push(mask),
                                4 => twos.push(mask),
                                _ => {}
                            }
                            next
                        })
                    })
                    .collect();
                for (c, &field) in of.into_iter().zip(&mut fields) {
                    if c != NONE {
                        class[field as usize] = map[c as usize];
                        physical[k] += 1;
                    }
                }
            }
            if k < 9 {
                down[k] = edges;
            }
        }
        ensure!(physical[0] == 1, "no perfect clear from the empty field");
        let mut fields = Self {
            down,
            four: fours,
            two: twos,
            physical,
        };
        fields.renumber();
        Ok(fields)
    }

    /// Fields by number of placed pieces. Clears end a path.
    fn layers(raw: &Raw, root: u32, two: u32) -> Vec<Vec<u32>> {
        let mut layers = vec![vec![root]];
        let mut seen = vec![0u16; raw.len()];
        for k in 0..9 {
            let mut next = Vec::new();
            for &field in &layers[k] {
                raw.edges(field, |_, t| {
                    let seen = &mut seen[t as usize];
                    if *seen >> k & 1 == 0 && !(k == 4 && t == two) {
                        *seen |= 1 << k;
                        next.push(t);
                    }
                });
            }
            layers.push(next);
        }
        layers
    }

    /// Drop the classes that the empty field cannot reach and number the others
    /// by first use, which keeps the children of neighbours close together.
    fn renumber(&mut self) {
        let mut keep = vec![0u32];
        for k in 0..10 {
            if k == 9 {
                self.four = keep.iter().map(|&c| self.four[c as usize]).collect();
                break;
            }
            if k == 4 {
                self.two = keep.iter().map(|&c| self.two[c as usize]).collect();
            }
            let below = if k == 8 {
                self.four.len()
            } else {
                self.down[k + 1].len()
            };
            let mut map = vec![NONE; below];
            let mut next = Vec::new();
            let old = std::mem::take(&mut self.down[k]);
            let mut edges = Edges {
                start: vec![0],
                to: Vec::new(),
            };
            for &c in &keep {
                for p in 0..7 {
                    for &t in old.of(c as usize, p) {
                        let to = &mut map[t as usize];
                        if *to == NONE {
                            *to = next.len() as u32;
                            next.push(t);
                        }
                        edges.to.push(*to);
                    }
                    edges.start.push(edges.to.len() as u32);
                }
            }
            self.down[k] = edges;
            keep = next;
        }
    }
}

/// Group fields by the sorted targets of each piece, closed by `NONE`.
fn merge(fields: &[u32], targets: impl Fn(u32, &mut [Vec<u32>; 7])) -> Part {
    let mut ids = HashMap::<Box<[u32]>, u32>::new();
    let (mut of, mut keys) = (Vec::with_capacity(fields.len()), Vec::new());
    let mut list: [Vec<u32>; 7] = Default::default();
    let mut key = Vec::new();
    for &field in fields {
        list.iter_mut().for_each(Vec::clear);
        targets(field, &mut list);
        if list.iter().all(Vec::is_empty) {
            of.push(NONE);
            continue;
        }
        key.clear();
        for l in &mut list {
            l.sort_unstable();
            l.dedup();
            key.extend_from_slice(l);
            key.push(NONE);
        }
        let id = ids.get(&key[..]).copied().unwrap_or_else(|| {
            let key: Box<[u32]> = key.as_slice().into();
            keys.push(key.clone());
            ids.insert(key, keys.len() as u32 - 1);
            keys.len() as u32 - 1
        });
        of.push(id);
    }
    (of, keys)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty field that needs one more piece, then the clear.
    fn graph(width: usize, target: u32) -> Vec<u8> {
        let mut bytes = vec![0; HASH_LENGTH];
        for p in 0..PIECE_COUNT {
            bytes.push(u8::from(p == 2));
            if p == 2 {
                bytes.extend(&target.to_le_bytes()[..width]);
            }
        }
        bytes.extend([0xFF; HASH_LENGTH]);
        bytes.extend([0; PIECE_COUNT]);
        bytes
    }

    #[test]
    fn finds_the_size_of_targets() {
        for width in [3, 4] {
            let raw = Raw::new(graph(width, 1)).unwrap();
            assert_eq!((raw.len(), raw.width), (2, width));
            raw.edges(0, |p, t| assert_eq!((p, t), (2, 1)));
            assert_eq!(raw.find(0, |_| true), Some(0));
        }
        let whole = graph(3, 1);
        assert!(Raw::new(whole[..whole.len() - 1].to_vec()).is_err());
        assert!(Raw::new(graph(3, 2)).is_err());
        assert!(Raw::new(Vec::new()).is_err());
    }
}
