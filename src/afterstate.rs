//! One value per field and pre-reveal chain. Policy offsets always use the original layer.
use crate::field_sweep::Actions;
use crate::layer_store::{read_u24_le_at, FieldChainBlockMeta, FieldChainLayer, FieldChainWriter};
use crate::packed::Mapping;
use crate::qstate::QStateIndex;
use crate::{enumerate_qstates, enumerate_states, q_pruned_prefix, QForwardGraph};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) use crate::groups::Groups;
impl Groups {
    // The reduced GMRES unknown is the terminal contribution U = E[1 + gamma*V].
    // Its linear part omits the constant, including for signed Krylov vectors.
    pub fn reset(&self, values: &[f32], gamma: f32, linear: bool) -> Result<Vec<f32>> {
        ensure!(
            values.len() == self.by_qid.len(),
            "expected a full layer-0 vector"
        );
        let mut out = vec![0.0; self.len()];
        let reward = if linear { 0.0 } else { 1.0 };
        for (&g, &v) in self.by_qid.iter().zip(values).rev() {
            out[g as usize] += reward + gamma * v;
        }
        for (v, &k) in out.iter_mut().zip(&self.widths) {
            *v /= k as f32;
        }
        Ok(out)
    }

    pub fn terminal_table(&self, qfwd: &QForwardGraph, u: &[f32]) -> Result<Vec<[f32; 7]>> {
        ensure!(u.len() == self.len(), "wrong reduced boundary size");
        let mut table = vec![[0.0; 7]; self.by_qid.len()];
        for (q, row) in table.iter_mut().enumerate() {
            for (p, v) in row.iter_mut().enumerate() {
                if let Some(first) = qfwd.records_for(q as u32, p as u8).first() {
                    *v = u[self.id(first.child_qid) as usize];
                }
            }
        }
        Ok(table)
    }
}

fn prefix(dir: &Path, k: usize) -> PathBuf {
    dir.join(format!("layer{k}_after_v1"))
}

pub(crate) struct Afterstate {
    pub groups: Groups,
    // Present unless ZXCL_FIELD_SWEEP=0 selects the per-state reference kernels.
    pub actions: Option<Actions>,
    layers: Vec<FieldChainLayer>,
}

impl Afterstate {
    pub fn from_env(
        index: &QStateIndex,
        qfwd: &QForwardGraph,
        full: &[FieldChainLayer],
    ) -> Result<Option<Self>> {
        let Some(dir) = env::var_os("ZXCL_AFTERSTATE_INDEX") else {
            return Ok(None);
        };
        let groups = Groups::new(index)?;
        let mut layers = Vec::new();
        for (k, original) in full.iter().enumerate().skip(1) {
            let layer = if original.packed.is_some() {
                let src = original.index_path.with_extension("").with_extension("");
                FieldChainLayer::open_index_only(src)?.group_view()?
            } else {
                FieldChainLayer::open_index_only(prefix(Path::new(&dir), k))
                    .context("run afterstate-index for these pruned layers first")?
            };
            let mut offset = 0;
            ensure!(
                layer.metas.len() == original.metas.len(),
                "field count mismatch in layer {k}"
            );
            for (a, b) in layer.metas.iter().zip(&original.metas) {
                ensure!(
                    a.field_id == b.field_id
                        && a.count > 0
                        && a.count <= b.count
                        && a.chain_offset == offset,
                    "incompatible afterstate index in layer {k}"
                );
                offset += u64::from(a.count);
            }
            layers.push(layer);
        }
        eprintln!(
            "afterstate enabled: {} quotient chains -> {} groups",
            index.states.len(),
            groups.len()
        );
        let field_sweep = match env::var("ZXCL_FIELD_SWEEP").as_deref() {
            Err(_) | Ok("1") => true,
            Ok("0") => false,
            _ => anyhow::bail!("ZXCL_FIELD_SWEEP must be 0 or 1"),
        };
        let actions = field_sweep
            .then(|| Actions::new(index, &groups, qfwd, Mapping::init(index)))
            .transpose()?;
        eprintln!(
            "afterstate kernel: {}",
            if field_sweep { "field" } else { "state" }
        );
        Ok(Some(Self {
            groups,
            actions,
            layers,
        }))
    }

    pub fn packed(&self) -> bool {
        self.layers.iter().all(|l| l.packed.is_some())
    }

    /// The compact index of layer k, for k >= 1.
    pub fn compact(&self, k: usize) -> &FieldChainLayer {
        &self.layers[k - 1]
    }

    /// Terminal contribution per group for the field kernels, empty otherwise.
    pub fn terminal(mode: Option<&Self>, table: &[[f32; 7]]) -> Vec<f32> {
        mode.and_then(|m| m.actions.as_ref())
            .map_or_else(Vec::new, |a| a.terminal(table))
    }

    pub fn layer<'a>(
        mode: Option<&'a Self>,
        full: &'a [FieldChainLayer],
        k: usize,
    ) -> &'a FieldChainLayer {
        match mode {
            Some(m) if k != 0 => &m.layers[k - 1],
            _ => &full[k],
        }
    }

    pub fn path(mode: Option<&Self>, dir: &Path, k: usize) -> PathBuf {
        if mode.is_some() && k != 0 {
            dir.join(format!("layer{k}.after.f32.bin"))
        } else {
            crate::mdp_f32_value_path(dir, k)
        }
    }
}

// One accumulator per worker chunk. NaN marks an untouched group. Never
// renormalize by surviving membership: each missing child contributes zero.
pub(crate) struct Fold<'a> {
    groups: &'a Groups,
    index: &'a FieldChainLayer,
    sums: Vec<f32>,
    base: u64,
    raw: Vec<u8>,
}

impl<'a> Fold<'a> {
    pub fn new(
        mode: Option<&'a Afterstate>,
        k: usize,
        range: std::ops::Range<usize>,
    ) -> Option<Self> {
        let mode = mode.filter(|_| k != 0)?;
        let index = &mode.layers[k - 1];
        let mut raw = Vec::new();
        let base =
            index.read_block_range_chains_bytes_into_with_buf(range.start, range.end, &mut raw);
        Some(Self {
            groups: &mode.groups,
            index,
            sums: vec![f32::NAN; mode.groups.len()],
            base,
            raw,
        })
    }

    pub fn finish_block(
        &mut self,
        bi: usize,
        qids: &[u32],
        bytes: &mut Vec<u8>,
        gamma: f32,
    ) -> Result<&'a FieldChainBlockMeta> {
        ensure!(bytes.len() == 4 * qids.len(), "incomplete field output");
        let meta = &self.index.metas[bi];
        let mut touched = 0;
        for (&q, raw) in qids.iter().zip(bytes.chunks_exact(4)).rev() {
            let g = self.groups.id(q) as usize;
            let sum = &mut self.sums[g];
            if sum.is_nan() {
                *sum = 0.0;
                touched += 1;
            }
            *sum += f32::from_le_bytes(raw.try_into().unwrap());
        }
        ensure!(
            touched == meta.count,
            "afterstate group count changed at field {}",
            meta.field_id
        );
        bytes.clear();
        let mut previous = None;
        for i in 0..u64::from(meta.count) {
            let g = read_u24_le_at(&self.raw, meta.chain_offset - self.base + i);
            ensure!(
                previous.is_none_or(|last| last < g),
                "unsorted afterstate index"
            );
            previous = Some(g);
            let slot = self
                .sums
                .get_mut(g as usize)
                .context("invalid afterstate id")?;
            let sum = std::mem::replace(slot, f32::NAN);
            ensure!(
                sum.is_finite(),
                "stale afterstate index or nonfinite sum at field {}",
                meta.field_id
            );
            // Same rounding as sum_dense_recs_scaled(...)/denom.
            let value = (gamma * sum) / self.groups.widths[g as usize] as f32;
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Ok(meta)
    }
}

// Deduplicate in a small bitmap per worker. Only nonempty 64-bit words
// are visited when clearing and emitting a sparse field.
struct Marks {
    words: Vec<u64>,
    occupied: Vec<u64>,
}

impl Marks {
    fn new(n: usize) -> Self {
        Self {
            words: vec![0; n.div_ceil(64)],
            occupied: vec![0; n.div_ceil(4096)],
        }
    }

    fn collect(
        &mut self,
        groups: &Groups,
        bytes: &[u8],
        mut ids: Option<&mut Vec<u32>>,
    ) -> Result<usize> {
        let mut last = None;
        let mut count = 0;
        for i in 0..bytes.len() / 3 {
            let q = read_u24_le_at(bytes, i as u64);
            ensure!(
                (q as usize) < groups.by_qid.len() && last.is_none_or(|p| p < q),
                "invalid or unsorted input qid {q}"
            );
            last = Some(q);
            let g = groups.id(q) as usize;
            self.words[g / 64] |= 1 << (g % 64);
            self.occupied[g / 4096] |= 1 << ((g / 64) % 64);
        }
        for (j, top) in self.occupied.iter_mut().enumerate() {
            while *top != 0 {
                let wi = 64 * j + top.trailing_zeros() as usize;
                *top &= *top - 1;
                let mut bits = std::mem::take(&mut self.words[wi]);
                count += bits.count_ones() as usize;
                if let Some(ids) = ids.as_mut() {
                    while bits != 0 {
                        ids.push((64 * wi + bits.trailing_zeros() as usize) as u32);
                        bits &= bits - 1;
                    }
                }
            }
        }
        Ok(count)
    }
}

fn scan(groups: &Groups, layer: &FieldChainLayer, output: Option<&Path>) -> Result<u64> {
    let mut writer = output.map(FieldChainWriter::create).transpose()?;
    let mut total = 0u64;
    // Cap a wave of parallel work by input states as well as field count.
    let mut start = 0;
    let mut offset = 0;
    while start < layer.metas.len() {
        let mut end = start;
        let mut size = 0;
        while end < layer.metas.len() && size < 16_000_000 && end - start < 32_768 {
            let m = &layer.metas[end];
            ensure!(
                m.count > 0 && m.field_id < crate::NUM_FIELDS as u32 && m.chain_offset == offset,
                "invalid field block"
            );
            offset += u64::from(m.count);
            size += m.count as usize;
            end += 1;
        }
        let mut raw = Vec::new();
        let base = layer.read_block_range_chains_bytes_into_with_buf(start, end, &mut raw);
        let blocks = layer.metas[start..end]
            .par_iter()
            .map_init(
                || Marks::new(groups.len()),
                |marks, meta| -> Result<_> {
                    let b = 3 * (meta.chain_offset - base) as usize;
                    let mut ids = Vec::new();
                    let n = marks.collect(
                        groups,
                        &raw[b..b + 3 * meta.count as usize],
                        output.is_some().then_some(&mut ids),
                    )?;
                    Ok((meta.field_id, ids, n))
                },
            )
            .collect::<Vec<_>>();
        for block in blocks {
            let (field, ids, n) = block?;
            total += n as u64;
            if let Some(w) = writer.as_mut() {
                for id in ids {
                    w.push_pair_key(((field as u64) << 32) | id as u64)?;
                }
            }
        }
        start = end;
    }
    if let Some(w) = writer {
        ensure!(w.finish()? == total, "afterstate index count mismatch");
    }
    Ok(total)
}

pub fn run(args: &[String]) -> Result<()> {
    let build = args[1] == "afterstate-index";
    ensure!(
        args.len() == if build { 4 } else { 3 },
        "usage: zxcl afterstate-stats PRUNED_DIR or zxcl afterstate-index PRUNED_DIR OUTPUT_DIR"
    );
    let dir = Path::new(&args[2]);
    let groups = Groups::new(&enumerate_qstates(&enumerate_states()))?;
    let mut total_v = 0;
    let mut total_w = 0;
    let mut index_bytes = 0;
    for k in 0..=9 {
        let original = FieldChainLayer::open_index_only(q_pruned_prefix(dir, k))?;
        let output = (build && k > 0).then(|| prefix(Path::new(&args[3]), k));
        let n = if let Some(packed) = &original.packed {
            (0..original.metas.len())
                .map(|i| u64::from(packed.count(i)))
                .sum()
        } else if let Some(path) = &output {
            fs::create_dir_all(path.parent().unwrap())?;
            ensure!(
                !path.with_extension("field_index.bin").exists()
                    && !path.with_extension("chains.u24.bin").exists(),
                "index already exists at {}. Use a fresh output directory",
                path.display()
            );
            scan(&groups, &original, Some(path))?
        } else {
            scan(&groups, &original, None)?
        };
        let v = original.total_states;
        let stored = if k == 0 { v } else { n };
        total_v += v;
        total_w += stored;
        if k > 0 && original.packed.is_none() {
            index_bytes += 24 + 16 * original.metas.len() as u64 + 3 * n;
        }
        println!(
            "layer={k} states={v} groups={n} stored={stored} saved_pct={:.2}",
            100.0 * (1.0 - stored as f64 / v.max(1) as f64)
        );
    }
    let saved = (total_v as i128 - total_w as i128) * 4 - index_bytes as i128;
    let gib = (1u64 << 30) as f64;
    println!("original_values_bytes={} afterstate_values_bytes={} added_index_bytes={} policy_bytes={} net_saved_bytes={}",
        total_v*4,total_w*4,index_bytes,total_v*2,saved);
    println!(
        "values_saved_pct={:.2} added_index_gib={:.3} net_saved_gib={:.3}",
        100.0 * (1.0 - total_w as f64 / total_v.max(1) as f64),
        index_bytes as f64 / gib,
        saved as f64 / gib
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qgraph::build_qforward_graph;
    use crate::{build_terminal_reset_avg_table_opt, load_f32_values_vec, CHECK_QSTATE_COUNT};
    use std::sync::OnceLock;

    fn fixture() -> &'static (Groups, QForwardGraph) {
        static DATA: OnceLock<(Groups, QForwardGraph)> = OnceLock::new();
        DATA.get_or_init(|| {
            let index = enumerate_qstates(&enumerate_states());
            (Groups::new(&index).unwrap(), build_qforward_graph(&index))
        })
    }

    #[test]
    fn all_transitions_and_bundled_boundary_match() -> Result<()> {
        let (groups, graph) = fixture();
        assert_eq!(groups.len(), 205_170);
        assert_eq!(groups.by_qid.len(), CHECK_QSTATE_COUNT);
        assert_eq!(graph.skipped_invalid_child, 0);
        let mut options = 0;
        let mut terms = 0;
        for q in 0..CHECK_QSTATE_COUNT as u32 {
            for p in 0..7 {
                let recs = graph.records_for(q, p);
                if let Some(first) = recs.first() {
                    let g = groups.id(first.child_qid);
                    assert_eq!(groups.widths[g as usize] as usize, recs.len());
                    assert!(recs.iter().all(|r| groups.id(r.child_qid) == g));
                    assert!(recs.windows(2).all(|w| w[0].child_qid > w[1].child_qid));
                    options += 1;
                    terms += recs.len();
                }
            }
        }
        assert_eq!((options, terms), (1_475_460, 6_098_400));
        let mut values = load_f32_values_vec(
            Path::new("precomputed/vstar_layer0.f32.bin"),
            CHECK_QSTATE_COUNT as u64,
        )?;
        for (gamma, linear) in [(1.0, false), (0.923, false), (0.7, true)] {
            if linear {
                for (i, x) in values.iter_mut().enumerate() {
                    if i % 2 == 0 {
                        *x = -*x;
                    }
                }
            }
            let reference = build_terminal_reset_avg_table_opt(
                graph,
                &values,
                gamma,
                CHECK_QSTATE_COUNT,
                !linear,
            );
            let u = groups.reset(&values, gamma, linear)?;
            let compressed = groups.terminal_table(graph, &u)?;
            for (left, right) in reference.iter().zip(compressed) {
                assert_eq!(left.map(f32::to_bits), right.map(f32::to_bits));
            }
        }
        Ok(())
    }

    #[test]
    fn sparse_groups_keep_full_denominator_and_reject_stale_index() -> Result<()> {
        let (groups, graph) = fixture();
        let recs = (0..CHECK_QSTATE_COUNT as u32)
            .flat_map(|q| (0..7).map(move |p| graph.records_for(q, p)))
            .find(|r| r.len() == 7)
            .unwrap();
        let g = groups.id(recs[0].child_qid);
        // Leave out some reveals, including the first one. Values deliberately cancel.
        let qids = [recs[6].child_qid, recs[3].child_qid, recs[2].child_qid];
        let tmp = env::temp_dir().join(format!("zxcl-fold-{}", std::process::id()));
        fs::create_dir(&tmp)?;
        let mut writer = FieldChainWriter::create(tmp.join("groups"))?;
        writer.push_pair_key(u64::from(g))?;
        writer.push_pair_key((1u64 << 32) | u64::from(g + 1))?;
        writer.finish()?;
        let index = FieldChainLayer::open(tmp.join("groups"))?;
        fs::remove_dir_all(tmp)?;
        let mut fold = Fold {
            groups,
            index: &index,
            sums: vec![f32::NAN; groups.len()],
            base: 0,
            raw: index.chains_bytes.clone(),
        };
        let gamma = 0.823f32;
        let input = || {
            [1f32, -1e10, 1e10]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        for _ in 0..2 {
            let mut bytes = input();
            fold.finish_block(0, &qids, &mut bytes, gamma)?;
            assert_eq!(bytes, (gamma / 7.0).to_le_bytes());
        }
        assert!(fold.finish_block(1, &qids, &mut input(), gamma).is_err());
        Ok(())
    }
}
