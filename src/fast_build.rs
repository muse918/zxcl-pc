//! Exact reachability. Share the Boolean continuation language across fields,
//! then reconstruct the original sorted (field, qid) index during forward prune.
use crate::afterstate::Groups;
use crate::packed::{self, Mapping, Row};

fn packed_mode() -> Result<bool> {
    match std::env::var("ZXCL_PACKED").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => anyhow::bail!("ZXCL_PACKED must be 0 or 1"),
    }
}
use crate::graph::{FieldGraph, EMPTY_FIELD_ID, NUM_FIELDS};
use crate::layer_store::{FieldChainLayer, FieldChainWriter};
use crate::qgraph::{build_qforward_graph, QForwardGraph};
use crate::qstate::{enumerate_qstates, QStateIndex};
use crate::{enumerate_states, q_layer_prefix, q_pruned_prefix};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const MISSING: u32 = u32::MAX;
// Signature of a field that wins with every queue. No edge encodes to it.
const WIN: u32 = u32::MAX;

#[inline]
fn mark(bits: &mut [u64], id: u32) {
    bits[id as usize >> 6] |= 1 << (id & 63);
}
#[inline]
fn has(bits: &[u64], id: u32) -> bool {
    bits[id as usize >> 6] & (1 << (id & 63)) != 0
}
#[inline]
fn visit(bits: &[u64], mut f: impl FnMut(u32)) {
    for (i, &word) in bits.iter().enumerate() {
        let mut x = word;
        while x != 0 {
            f((i as u32 * 64) + x.trailing_zeros());
            x &= x - 1;
        }
    }
}

// With h <= 6 moves to the terminal, only the available pair and the
// first h-1 tail pieces can enter any placement. New reveals arrive too
// late. Earlier layers retain every qid, including its bag.
struct Classes {
    of: Vec<u32>,
    reps: Vec<u32>,
    uniform_groups: bool,
}
impl Classes {
    fn new(index: &QStateIndex, k: usize) -> Self {
        if k < 4 {
            let of: Vec<_> = (0..index.states.len() as u32).collect();
            return Self {
                reps: of.clone(),
                uniform_groups: false,
                of,
            };
        }
        if k == 10 {
            return Self {
                of: vec![0; index.states.len()],
                reps: vec![0],
                uniform_groups: true,
            };
        }
        let modulus = 7u32.pow((9 - k) as u32);
        let mut seen = vec![MISSING; 28 * modulus as usize];
        let mut reps = Vec::new();
        let mut of = Vec::with_capacity(index.states.len());
        for (i, q) in index.states.iter().enumerate() {
            let slot = &mut seen[((q.tail5 % modulus) * 28 + q.avail as u32) as usize];
            if *slot == MISSING {
                *slot = reps.len() as u32;
                reps.push(i as u32);
            }
            of.push(*slot);
        }
        Self {
            of,
            reps,
            uniform_groups: k >= 5,
        }
    }
    fn words(&self) -> usize {
        self.reps.len().div_ceil(64)
    }
}

// Invert the transition once per layer, indexed by (placed, child class).
// Unioning all same-piece target sets before taking the preimage avoids
// doing the same work for every graph edge.
struct Reverse {
    stride: usize,
    offsets: Vec<u32>,
    parents: Vec<u32>,
}
impl Reverse {
    fn new(q: &QForwardGraph, current: &Classes, next: &Classes, k: usize) -> Self {
        let stride = next.reps.len();
        let mut offsets = vec![0u32; 7 * stride + 1];
        let walk = |push: &mut dyn FnMut(usize, u32)| {
            for (i, &rep) in current.reps.iter().enumerate() {
                for p in 0..7u8 {
                    let recs = q.records_for(rep, p);
                    let n = if k >= 4 {
                        recs.len().min(1)
                    } else {
                        recs.len()
                    };
                    for rec in &recs[..n] {
                        push(
                            p as usize * stride + next.of[rec.child_qid as usize] as usize,
                            i as u32,
                        );
                    }
                }
            }
        };
        walk(&mut |key, _| offsets[key + 1] += 1);
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut parents = vec![0; *offsets.last().unwrap() as usize];
        let mut cursor = offsets.clone();
        walk(&mut |key, id| {
            parents[cursor[key] as usize] = id;
            cursor[key] += 1;
        });
        Self {
            stride,
            offsets,
            parents,
        }
    }
    #[inline]
    fn apply(&self, p: usize, cls: u32, out: &mut [u64]) {
        let i = p * self.stride + cls as usize;
        for &id in &self.parents[self.offsets[i] as usize..self.offsets[i + 1] as usize] {
            mark(out, id);
        }
    }
}

// Dense rows occupy exactly words*8 bytes. Shorter rows contain sorted u32
// class IDs. Pattern numbers are local to this layer, never solver state IDs.
fn encode(bits: &[u64]) -> Vec<u8> {
    let n: usize = bits.iter().map(|w| w.count_ones() as usize).sum();
    let mut out = Vec::with_capacity((n * 4).min(bits.len() * 8));
    if n < 2 * bits.len() {
        visit(bits, |c| out.extend_from_slice(&c.to_le_bytes()));
    } else {
        for w in bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}
fn union_row(dst: &mut [u64], row: &[u8]) {
    if row.len() == dst.len() * 8 {
        for (w, b) in dst.iter_mut().zip(row.chunks_exact(8)) {
            *w |= u64::from_le_bytes(b.try_into().unwrap());
        }
    } else {
        for b in row.chunks_exact(4) {
            mark(dst, u32::from_le_bytes(b.try_into().unwrap()));
        }
    }
}

const MAGIC: &[u8; 8] = b"ZXCBACK1";
struct Table {
    by_field: Vec<u32>,
    active: Vec<u32>,
    offsets: Vec<u64>,
    data: Option<memmap2::Mmap>,
    words: usize,
}
fn path(dir: &Path, k: usize) -> PathBuf {
    dir.join(format!("back{k}"))
}

impl Table {
    fn terminal() -> Self {
        let mut by_field = vec![MISSING; NUM_FIELDS];
        by_field[EMPTY_FIELD_ID as usize] = 0;
        Self {
            by_field,
            active: vec![EMPTY_FIELD_ID],
            offsets: vec![0, 4],
            data: None,
            words: 1,
        }
    }

    fn open(dir: &Path, k: usize, classes: &Classes) -> Result<Self> {
        let path = path(dir, k);
        let bytes = fs::read(path.join("index.bin"))?;
        ensure!(
            bytes.len() >= 24 && &bytes[..8] == MAGIC,
            "invalid backward index"
        );
        let get = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        let fields = get(16);
        let rows = get(20);
        ensure!(
            get(8) == k
                && get(12) == classes.reps.len()
                && fields <= NUM_FIELDS
                && rows <= fields
                && bytes.len() == 24 + 8 * (fields + rows + 1),
            "wrong backward index dimensions for B{k}"
        );
        let mut active = Vec::with_capacity(fields);
        let mut by_field = vec![MISSING; NUM_FIELDS];
        for i in 0..fields {
            let f = get(24 + 8 * i);
            let id = get(28 + 8 * i);
            ensure!(
                f < NUM_FIELDS && id < rows && active.last().is_none_or(|&last| last < f as u32),
                "invalid B{k} field"
            );
            active.push(f as u32);
            by_field[f] = id as u32;
        }
        let offsets: Vec<u64> = bytes[24 + 8 * fields..]
            .chunks_exact(8)
            .map(|x| u64::from_le_bytes(x.try_into().unwrap()))
            .collect();
        let file = File::open(path.join("rows.bin"))?;
        let len = file.metadata()?.len();
        ensure!(
            offsets[0] == 0
                && offsets[rows] == len
                && offsets.windows(2).all(|w| w[1] >= w[0]
                    && w[1] - w[0] <= 8 * classes.words() as u64
                    && w[1] % 4 == 0),
            "invalid B{k} row offsets"
        );
        // SAFETY: completed layer directories are immutable. The builder only
        // writes into a fresh sibling directory and never truncates a mapped file.
        let data = if len == 0 {
            None
        } else {
            Some(unsafe { memmap2::Mmap::map(&file)? })
        };
        Ok(Self {
            by_field,
            active,
            offsets,
            data,
            words: classes.words(),
        })
    }

    fn row(&self, id: u32) -> &[u8] {
        let i = id as usize;
        let bytes = self.data.as_deref().unwrap_or(&[0; 4]);
        &bytes[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

fn preimage(
    signature: &[u32],
    child: &Table,
    reverse: &Reverse,
    union: &mut [u64],
    output: &mut [u64],
) {
    output.fill(0);
    let mut rest = signature;
    while let Some(first) = rest.first() {
        let piece = first & 7;
        let len = rest.iter().take_while(|v| **v & 7 == piece).count();
        let (edges, next) = rest.split_at(len);
        rest = next;
        let mut collect = |v| reverse.apply(piece as usize, v, output);
        let first_row = child.row(edges[0] >> 3);
        if len == 1 && first_row.len() < 8 * union.len() {
            for b in first_row.chunks_exact(4) {
                collect(u32::from_le_bytes(b.try_into().unwrap()));
            }
        } else {
            union.fill(0);
            for &edge in edges {
                union_row(union, child.row(edge >> 3));
            }
            visit(union, collect);
        }
    }
}

fn build_layer(
    graph: &FieldGraph,
    child: &Table,
    reverse: &Reverse,
    current: &Classes,
    k: usize,
    dir: &Path,
) -> Result<()> {
    let start = Instant::now();
    let mut keys: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut fields: Vec<(u32, u32)> = Vec::new();
    let mut sig = Vec::new();
    // The two-line clear ends the path. B5 holds its field with every queue,
    // like B10 holds the empty field. Its own edges are never played.
    let two = (k == 5).then(|| graph.two_line_field());
    for field in 0..graph.offsets.len() as u32 {
        sig.clear();
        for p in 0..7u8 {
            for &to in graph.edges(field, p) {
                let id = child.by_field[to as usize];
                if id != MISSING {
                    sig.push((id << 3) | p as u32);
                }
            }
        }
        if Some(field) == two {
            sig.clear();
            sig.push(WIN);
        }
        if sig.is_empty() {
            continue;
        }
        // Canonicalize by exact edge sets, including the placed piece. Hash
        // collisions are resolved by Vec equality. Board IDs remain distinct.
        sig.sort_unstable_by_key(|v| v.rotate_right(3));
        sig.dedup();
        let id = if let Some(&old) = keys.get(&sig) {
            old
        } else {
            let id = keys.len() as u32;
            keys.insert(sig.clone(), id);
            id
        };
        fields.push((field, id));
    }
    let mut tasks = vec![Vec::new(); keys.len()];
    for (key, id) in keys {
        tasks[id as usize] = key;
    }
    let tmp = dir.join(format!(".back{k}.building.{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let mut data = BufWriter::with_capacity(4 << 20, File::create(tmp.join("rows.bin"))?);
    let mut offsets = vec![0u64];
    let mut total = 0u64;
    eprintln!(
        "backward B{k} fields={} patterns={} classes={} planning_s={:.3}",
        fields.len(),
        tasks.len(),
        current.reps.len(),
        start.elapsed().as_secs_f64()
    );
    let batch = ((64 << 20) / (current.words() * 8)).clamp(32, 65536);
    for chunk in tasks.chunks(batch) {
        let rows: Vec<_> = chunk
            .par_iter()
            .map_init(
                || (vec![0u64; child.words], vec![0u64; current.words()]),
                |(union, out), signature| {
                    if signature[0] == WIN {
                        out.fill(0);
                        (0..current.reps.len() as u32).for_each(|c| mark(out, c));
                    } else {
                        preimage(signature, child, reverse, union, out);
                    }
                    encode(out)
                },
            )
            .collect();
        for row in rows {
            data.write_all(&row)?;
            total += row.len() as u64;
            offsets.push(total);
        }
    }
    data.flush()?;
    let mut index = BufWriter::with_capacity(1 << 20, File::create(tmp.join("index.bin"))?);
    index.write_all(MAGIC)?;
    for x in [k, current.reps.len(), fields.len(), tasks.len()] {
        index.write_all(&(x as u32).to_le_bytes())?;
    }
    for (f, id) in fields {
        index.write_all(&f.to_le_bytes())?;
        index.write_all(&id.to_le_bytes())?;
    }
    for x in offsets {
        index.write_all(&x.to_le_bytes())?;
    }
    index.flush()?;
    fs::rename(tmp, path(dir, k))?;
    eprintln!(
        "backward B{k} row_bytes={total} elapsed_s={:.3}",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn backward(
    graph: &FieldGraph,
    index: &QStateIndex,
    q: &QForwardGraph,
    dir: &Path,
    stop: usize,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut child_classes = Classes::new(index, 10);
    let mut child = Table::terminal();
    for k in (stop..10).rev() {
        let current = Classes::new(index, k);
        if !path(dir, k).exists() {
            let reverse = Reverse::new(q, &current, &child_classes, k);
            build_layer(graph, &child, &reverse, &current, k, dir)?;
        } else {
            eprintln!("reusing B{k}");
        }
        child = Table::open(dir, k, &current)?;
        child_classes = current;
    }
    Ok(())
}

const MARKER: &str = ".zxcl-build-v1";
// Ends every marker, also those of build_mdp.sh. A marker without it is from
// a version whose backward pass did not count the two-line clear as a win.
const RULES: &str = " two-line";

fn current_rules(dir: &Path, found: &str) -> Result<()> {
    ensure!(
        found.trim_end().ends_with(RULES),
        "{} was built without the two-line terminal and lacks states. Select a fresh directory",
        dir.display()
    );
    Ok(())
}

// Bind checkpoints to the source graph and the construction mode. Never adopt
// an existing directory of unverified layers as a partial build.
fn checkpoint(dir: &Path, identity: &str, create: bool) -> Result<()> {
    let identity = format!("{identity}{RULES}");
    let marker = dir.join(MARKER);
    if !marker.exists() && create {
        fs::create_dir_all(dir)?;
        ensure!(fs::read_dir(dir)?.next().is_none(),
            "unrecognized existing data in {}. Use a fresh directory or verify the published index with build_fast.sh verify", dir.display());
        File::create_new(&marker)?.write_all(identity.as_bytes())?;
    }
    let found =
        fs::read_to_string(&marker).with_context(|| format!("missing {}", marker.display()))?;
    current_rules(dir, &found)?;
    ensure!(
        found == identity,
        "graph or build mode changed for {}. Select a fresh directory",
        dir.display()
    );
    Ok(())
}

// Raw backward layers carry the rule in their data. Without the two-line
// terminal in layer 5, layers 4 to 0 lack every state that needs it.
pub(crate) fn require_two_line(graph: &FieldGraph, dir: &Path) -> Result<()> {
    let prefix = q_layer_prefix(dir, 5);
    let two = graph.two_line_field();
    ensure!(
        FieldChainLayer::open_index_only(&prefix)?
            .metas
            .iter()
            .any(|m| m.field_id == two && m.count as usize == crate::CHECK_QSTATE_COUNT),
        "{} was built without the two-line terminal. Rebuild backward layers 5 to 0",
        prefix.display()
    );
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 6,
        "usage: zxcl build-fast GRAPH BACKWARD PRUNED STAGE"
    );
    let start = Instant::now();
    let checksum = std::process::Command::new("sha256sum")
        .stdin(File::open(&args[2])?)
        .output()
        .context("need sha256sum")?;
    ensure!(checksum.status.success(), "failed to identify graph");
    let digest = std::str::from_utf8(&checksum.stdout)?
        .split_whitespace()
        .next()
        .context("graph checksum")?;
    ensure!(digest.len() == 64, "invalid graph checksum");
    let dir = Path::new(&args[3]);
    let output = Path::new(&args[4]);
    let stage = args[5].as_str();
    let stop = std::env::var("ZXCL_BACKWARD_STOP")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()?;
    ensure!(
        stop <= 9 && (stop == 0 || stage == "backward" || stage == "check"),
        "use ZXCL_BACKWARD_STOP=0..9 with backward or check"
    );
    let single = stage
        .strip_prefix("step-")
        .or_else(|| stage.strip_prefix("expand-"));
    if let Some(s) = single {
        ensure!(s.parse::<usize>()? < 10, "expected layer 0..9");
    } else {
        ensure!(
            matches!(
                stage,
                "all" | "lean" | "backward" | "check" | "prune" | "prune-original"
            ),
            "invalid build stage"
        );
    }
    let graph = FieldGraph::load_graph_bin(&args[2])?;
    if stage != "prune-original" && stage != "lean" {
        checkpoint(
            dir,
            &format!("backward {digest}"),
            matches!(stage, "all" | "backward"),
        )?;
    }
    if stage == "prune-original" {
        require_two_line(&graph, dir)?;
    }
    if !matches!(stage, "backward" | "check") {
        let mode = match stage {
            "all" | "prune" | "lean" => "forward".into(),
            "prune-original" => format!("legacy {}", dir.canonicalize()?.display()),
            s if s.starts_with("step-") => {
                let from = PathBuf::from(
                    std::env::var("ZXCL_STEP_FROM")
                        .context("set ZXCL_STEP_FROM to a trusted pruned directory")?,
                );
                // The published index has no marker, nor has one of an earlier
                // build_mdp.sh, whose layers 0 to 3 lack states.
                if from.join(MARKER).exists() {
                    current_rules(&from, &fs::read_to_string(from.join(MARKER))?)?;
                } else if matches!(single, Some("1" | "2" | "3" | "4")) {
                    eprintln!(
                        "note: {} has no marker. If an earlier build_mdp.sh made it, this layer will lack states",
                        from.display()
                    );
                }
                format!("step {}", from.canonicalize()?.display())
            }
            _ => "export".into(),
        };
        let tag = if packed_mode()? && !stage.starts_with("expand-") {
            "g1 "
        } else {
            ""
        };
        checkpoint(output, &format!("{tag}{mode} {digest}"), true)?;
    }
    let first = if stage == "lean" {
        ensure!(packed_mode()?, "lean needs ZXCL_PACKED=1");
        let mut k = 0;
        while k < 10
            && q_pruned_prefix(output, k)
                .with_extension("field_index.bin")
                .exists()
        {
            ensure!(
                FieldChainLayer::open_index_only(q_pruned_prefix(output, k))?
                    .packed
                    .is_some(),
                "unexpected existing output"
            );
            k += 1;
        }
        if k == 10 {
            eprintln!("All packed layers already present");
            return Ok(());
        }
        k
    } else {
        0
    };
    let index = enumerate_qstates(&enumerate_states());
    let q = build_qforward_graph(&index);
    ensure!(q.skipped_invalid_child == 0, "invalid qforward transition");
    match stage {
        "backward" => backward(&graph, &index, &q, dir, stop)?,
        "check" => audit(&graph, &index, &q, dir, stop)?,
        "lean" => {
            // Never adopt an existing backward directory in disposable mode.
            fs::create_dir_all(dir)?;
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos();
            let work = dir.join(format!("zxcl-run-{}-{stamp}", std::process::id()));
            fs::create_dir(&work)?;
            eprintln!("Temporary backward path {}", work.display());
            backward(&graph, &index, &q, &work, first)?;
            forward(&graph, &index, &q, &work, output, stage)?;
            fs::remove_dir(work)?;
        }
        "all" => {
            backward(&graph, &index, &q, dir, 0)?;
            forward(&graph, &index, &q, dir, output, stage)?;
        }
        "prune" | "prune-original" => forward(&graph, &index, &q, dir, output, stage)?,
        _ if single.is_some() => forward(&graph, &index, &q, dir, output, stage)?,
        _ => anyhow::bail!("invalid build stage"),
    }
    eprintln!(
        "build-fast {stage} done elapsed_s={:.3}",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

// A placement has at most two possible piece choices. Each of them
// reaches one complete group of reveal outcomes, even when a later
// backward intersection will remove some of those outcomes.
struct Moves {
    options: Vec<[u32; 2]>,
    members: Vec<[u32; 7]>,
    grouped: Vec<[[u32; 7]; 2]>,
    words: usize,
}
impl Moves {
    fn new(index: &QStateIndex, q: &QForwardGraph) -> Result<Self> {
        let groups = Groups::new(index)?;
        let mut options = vec![[MISSING; 2]; index.states.len()];
        let mut members = vec![[MISSING; 7]; groups.len()];
        for (i, row) in options.iter_mut().enumerate() {
            let mut pos = 0;
            for p in 0..7u8 {
                let recs = q.records_for(i as u32, p);
                if let Some(rec) = recs.first() {
                    let g = groups.id(rec.child_qid);
                    row[pos] = (g << 3) | p as u32;
                    pos += 1;
                    let slot = &mut members[g as usize];
                    if slot[0] == MISSING {
                        for (x, r) in slot.iter_mut().zip(recs) {
                            *x = r.child_qid;
                        }
                    }
                    ensure!(
                        recs.iter().all(|r| groups.id(r.child_qid) == g)
                            && slot
                                .iter()
                                .take_while(|&&v| v != MISSING)
                                .copied()
                                .eq(recs.iter().map(|r| r.child_qid)),
                        "inconsistent reveal group {g}"
                    );
                }
            }
        }
        let grouped = if packed_mode()? {
            let map = Mapping::init(index);
            let mut out = vec![[[MISSING; 7]; 2]; map.sets.len()];
            for (set, choices) in map.sets.iter().zip(&mut out) {
                for i in 0..set.full.count_ones() as usize {
                    let opts = options[set.ids[i] as usize];
                    for j in 0..2 {
                        ensure!(
                            (opts[j] & 7) == (options[set.ids[0] as usize][j] & 7),
                            "inconsistent available pair"
                        );
                        choices[j][i] = opts[j];
                    }
                }
            }
            out
        } else {
            Vec::new()
        };
        Ok(Self {
            grouped,
            options,
            members,
            words: groups.len().div_ceil(64),
        })
    }
}

enum Filter {
    Compact(Table, Classes),
    Original(FieldChainLayer, Vec<u32>),
}
impl Filter {
    fn open(dir: &Path, k: usize, index: &QStateIndex, original: bool) -> Result<Self> {
        if original {
            let layer = FieldChainLayer::open_index_only(q_layer_prefix(dir, k))?;
            let mut pos = vec![MISSING; NUM_FIELDS];
            for (i, m) in layer.metas.iter().enumerate() {
                ensure!((m.field_id as usize) < NUM_FIELDS, "invalid backward field");
                pos[m.field_id as usize] = i as u32;
            }
            Ok(Self::Original(layer, pos))
        } else {
            let classes = Classes::new(index, k);
            let table = Table::open(dir, k, &classes)?;
            Ok(Self::Compact(table, classes))
        }
    }
    fn fields(&self) -> Vec<u32> {
        match self {
            Self::Compact(t, _) => t.active.clone(),
            Self::Original(l, _) => l.metas.iter().map(|m| m.field_id).collect(),
        }
    }
    fn fill(
        &self,
        field: u32,
        bits: &mut [u64],
        scratch: &mut Vec<u32>,
        raw: &mut Vec<u8>,
    ) -> Result<()> {
        bits.fill(0);
        match self {
            Self::Compact(t, _) => union_row(bits, t.row(t.by_field[field as usize])),
            Self::Original(l, pos) => {
                l.read_block_chains_into_with_buf(pos[field as usize] as usize, scratch, raw);
                for &q in scratch.iter() {
                    ensure!(
                        (q as usize) < crate::CHECK_QSTATE_COUNT,
                        "invalid backward qid"
                    );
                    mark(bits, q);
                }
            }
        }
        Ok(())
    }
    fn words(&self) -> usize {
        match self {
            Self::Compact(t, _) => t.words,
            Self::Original(..) => crate::CHECK_QSTATE_COUNT.div_ceil(64),
        }
    }
    #[inline]
    fn class(&self, q: u32) -> u32 {
        match self {
            Self::Compact(_, c) => c.of[q as usize],
            Self::Original(..) => q,
        }
    }
}

// A block is referenced by at most one job per window. Store a compact
// (group, mask) word for hot blocks on first use. No materialized qid list,
// and no extra read or decode in later windows. Cold rows stay mmap-backed.
#[derive(Default)]
struct SourceCache {
    slots: Vec<u32>,
    entries: Vec<OnceLock<Vec<u32>>>,
    saved_bytes: u64,
    saved_reads: u64,
}
impl SourceCache {
    fn plan(cur: &FieldChainLayer, jobs: &[Vec<u32>], budget: usize) -> Self {
        let Some(layer) = cur.packed.as_ref() else {
            return Self::default();
        };
        let base = cur.metas.len() * 4;
        if jobs.len() < 2 || budget <= base {
            return Self::default();
        }
        let mut freq = vec![0u32; cur.metas.len()];
        for &i in jobs.iter().flatten() {
            freq[i as usize] += 1;
        }
        let mut buckets = vec![Vec::new(); freq.iter().copied().max().unwrap_or(0) as usize + 1];
        for (i, n) in freq.iter_mut().enumerate() {
            if *n > 1 {
                buckets[*n as usize].push(i as u32);
            }
            *n = MISSING;
        }
        let mut cache = Self {
            slots: freq,
            ..Self::default()
        };
        let mut left = budget - base;
        for (n, ids) in buckets.iter().enumerate().rev() {
            for &id in ids {
                let i = id as usize;
                let cost = 4 * layer.count(i) as usize + 80;
                if cost <= left {
                    left -= cost;
                    cache.saved_bytes += layer.size(i) as u64 * (n - 1) as u64;
                    cache.saved_reads += u64::from(cur.metas[i].count) * (n - 1) as u64;
                    cache.slots[i] = cache.entries.len() as u32;
                    cache.entries.push(OnceLock::new());
                }
            }
        }
        eprintln!(
            "source cache fields={} budgeted_bytes={} avoided_payload_bytes={}",
            cache.entries.len(),
            budget - left,
            cache.saved_bytes
        );
        cache
    }
    fn get(&self, i: usize) -> Option<&OnceLock<Vec<u32>>> {
        self.entries.get(*self.slots.get(i)? as usize)
    }
}

// Reuse the seven source bitmaps. Sparse sources only touch nonzero
// words, while dense sources use a contiguous OR under one lock per edge.
struct Source {
    qids: Vec<u32>,
    raw: Vec<u8>,
    masks: [Vec<u64>; 7],
    dirty: [Vec<usize>; 7],
    targets: [Vec<usize>; 7],
}
impl Source {
    fn new(words: usize) -> Self {
        Self {
            qids: Vec::new(),
            raw: Vec::new(),
            masks: std::array::from_fn(|_| vec![0; words]),
            dirty: Default::default(),
            targets: Default::default(),
        }
    }
    fn scatter(
        &mut self,
        bi: usize,
        cur: &FieldChainLayer,
        graph: &FieldGraph,
        moves: &Moves,
        rank: &[u32],
        start: usize,
        acc: &[Mutex<Vec<u64>>],
        cache: &SourceCache,
    ) -> Result<()> {
        let f = cur.metas[bi].field_id;
        let mut active = 0u8;
        for p in 0..7 {
            let targets = &mut self.targets[p];
            targets.clear();
            for &dst in graph.edges(f, p as u8) {
                let local = (rank[dst as usize] as usize).wrapping_sub(start);
                if local < acc.len() {
                    targets.push(local);
                }
            }
            if !targets.is_empty() {
                active |= 1 << p;
            }
        }
        if active == 0 {
            return Ok(());
        }
        let mut insert = |p: usize, g: u32| {
            let wi = (g >> 6) as usize;
            let slot = &mut self.masks[p][wi];
            if *slot == 0 {
                self.dirty[p].push(wi);
            }
            *slot |= 1 << (g & 63);
        };
        if let Some(layer) = cur.packed.as_ref().filter(|_| !moves.grouped.is_empty()) {
            // Every sibling has the same available pieces. Skip inactive
            // pieces once, then gather only the retained sibling moves.
            let mut scatter_group = |group: u32, mask: u8| {
                for choice in &moves.grouped[group as usize] {
                    let p = (choice[0] & 7) as usize;
                    if active & (1 << p) == 0 {
                        continue;
                    }
                    let mut m = mask;
                    while m != 0 {
                        insert(p, choice[m.trailing_zeros() as usize] >> 3);
                        m &= m - 1;
                    }
                }
            };
            if let Some(cell) = cache.get(bi) {
                if let Some(words) = cell.get() {
                    for &word in words {
                        scatter_group(word >> 7, (word & 127) as u8);
                    }
                } else {
                    let mut words = Vec::with_capacity(layer.count(bi) as usize);
                    layer.visit(bi, &cur.metas[bi], |g, mask, _| {
                        words.push((g << 7) | u32::from(mask));
                        scatter_group(g, mask);
                    })?;
                    ensure!(cell.set(words).is_ok(), "duplicate source job");
                }
            } else {
                layer.visit(bi, &cur.metas[bi], |g, mask, _| scatter_group(g, mask))?;
            }
        } else {
            cur.read_block_chains_into_with_buf(bi, &mut self.qids, &mut self.raw);
            for &q in &self.qids {
                for &code in moves
                    .options
                    .get(q as usize)
                    .context("invalid source qid")?
                {
                    let p = (code & 7) as usize;
                    if active & (1 << p) != 0 {
                        insert(p, code >> 3);
                    }
                }
            }
        }
        for p in 0..7 {
            let dirty = &mut self.dirty[p];
            if dirty.is_empty() {
                continue;
            }
            let bits = &mut self.masks[p];
            for &dst in &self.targets[p] {
                let mut out = acc[dst].lock().unwrap();
                if out.is_empty() {
                    out.resize(moves.words, 0);
                }
                if dirty.len() < moves.words / 4 {
                    for &i in dirty.iter() {
                        out[i] |= bits[i];
                    }
                } else {
                    for (v, &b) in out.iter_mut().zip(bits.iter()) {
                        *v |= b;
                    }
                }
            }
            for i in dirty.drain(..) {
                bits[i] = 0;
            }
        }
        Ok(())
    }
}

fn packed(bits: &[u64]) -> Vec<u8> {
    let count: usize = bits.iter().map(|v| v.count_ones() as usize).sum();
    let mut bytes = Vec::with_capacity(count * 3);
    visit(bits, |v| bytes.extend_from_slice(&v.to_le_bytes()[..3]));
    bytes
}

struct Output {
    allowed: Vec<u64>,
    qids: Vec<u64>,
    raw: Vec<u8>,
    tmp: Vec<u32>,
    encoder: packed::Encoder,
}
impl Output {
    fn new(filter: &Filter) -> Self {
        Self {
            allowed: vec![0; filter.words()],
            qids: vec![0; crate::CHECK_QSTATE_COUNT.div_ceil(64)],
            raw: Vec::new(),
            tmp: Vec::new(),
            encoder: packed::Encoder::default(),
        }
    }
    fn emit(
        &mut self,
        filter: &Filter,
        f: u32,
        incoming: Option<&[u64]>,
        moves: &Moves,
        map: Option<&Mapping>,
        class_by_group: &[u32],
    ) -> Result<Row> {
        let Some(map) = map else {
            return self.expand(filter, f, incoming, moves).map(Row::raw);
        };
        if incoming.is_some_and(|bits| bits.is_empty()) {
            return Ok(Row::default());
        }
        filter.fill(f, &mut self.allowed, &mut self.tmp, &mut self.raw)?;
        let mut add = |id: u32| {
            let set = &map.sets[id as usize];
            let mask = if !class_by_group.is_empty() {
                if !has(&self.allowed, class_by_group[id as usize]) {
                    return;
                }
                set.full
            } else {
                let mut mask = 0;
                for j in 0..set.full.count_ones() as usize {
                    if has(&self.allowed, filter.class(set.ids[j])) {
                        mask |= 1 << j;
                    }
                }
                if mask == 0 {
                    return;
                }
                mask
            };
            self.encoder.add(id, mask, set.full);
        };
        if let Some(bits) = incoming {
            visit(bits, add);
        } else {
            (0..map.sets.len() as u32).for_each(&mut add);
        }
        Ok(self.encoder.finish(map))
    }
    fn expand(
        &mut self,
        filter: &Filter,
        f: u32,
        incoming: Option<&[u64]>,
        moves: &Moves,
    ) -> Result<Vec<u8>> {
        if incoming.is_some_and(|v| v.is_empty()) {
            return Ok(Vec::new());
        }
        filter.fill(f, &mut self.allowed, &mut self.tmp, &mut self.raw)?;
        self.qids.fill(0);
        if let Some(reached) = incoming {
            // From B5 onward the fifth tail piece cannot be played. All
            // members of a reveal group therefore pass or fail together.
            let uniform = matches!(filter, Filter::Compact(_, c) if c.uniform_groups);
            visit(reached, |g| {
                let members = &moves.members[g as usize];
                if uniform && !has(&self.allowed, filter.class(members[0])) {
                    return;
                }
                for &q in members {
                    if q == MISSING {
                        break;
                    }
                    if uniform || has(&self.allowed, filter.class(q)) {
                        mark(&mut self.qids, q);
                    }
                }
            });
        } else {
            // F0 = B0, also used to export an individual unpruned layer.
            for q in 0..moves.options.len() as u32 {
                if has(&self.allowed, filter.class(q)) {
                    mark(&mut self.qids, q);
                }
            }
        }
        Ok(packed(&self.qids))
    }
}

pub(crate) fn publish(tmp: &Path, out: &Path, compressed: bool) -> Result<()> {
    // Publish the field index last. No checkpoint is complete without it.
    for ext in [
        if compressed {
            packed::EXT
        } else {
            "chains.u24.bin"
        },
        "field_index.bin",
    ] {
        fs::rename(tmp.with_extension(ext), out.with_extension(ext))?;
    }
    Ok(())
}

fn forward_layer(
    graph: &FieldGraph,
    cur: Option<&FieldChainLayer>,
    filter: &Filter,
    moves: &Moves,
    k: usize,
    output: &Path,
    window: usize,
    compressed: bool,
    source_budget: usize,
) -> Result<()> {
    let start_time = Instant::now();
    let two = graph.two_line_field();
    let mut fields = filter.fields();
    let mut rank = vec![MISSING; NUM_FIELDS];
    if let Some(cur) = cur {
        // Precompute the set of structurally touched fields. Terminal PC
        // edges are consumed by the solver and must not populate layer 5.
        for meta in &cur.metas {
            let f = meta.field_id;
            ensure!((f as usize) < graph.offsets.len(), "invalid source field");
            if k == 6 && f == two {
                continue;
            }
            for p in 0..7 {
                for &dst in graph.edges(f, p) {
                    if k != 5 || dst != two {
                        rank[dst as usize] = 0;
                    }
                }
            }
        }
        fields.retain(|&f| rank[f as usize] != MISSING);
        rank.fill(MISSING);
        for (i, &f) in fields.iter().enumerate() {
            rank[f as usize] = i as u32;
        }
    }
    let mut jobs = vec![Vec::<u32>::new(); fields.len().div_ceil(window)];
    if let Some(cur) = cur {
        let mut touched = Vec::new();
        for (bi, meta) in cur.metas.iter().enumerate() {
            if k == 6 && meta.field_id == two {
                continue;
            }
            touched.clear();
            for p in 0..7 {
                for &dst in graph.edges(meta.field_id, p) {
                    let n = rank[dst as usize];
                    if n != MISSING {
                        touched.push(n as usize / window);
                    }
                }
            }
            touched.sort_unstable();
            touched.dedup();
            for &w in &touched {
                jobs[w].push(bi as u32);
            }
        }
    }
    let cache = if compressed {
        cur.map(|layer| SourceCache::plan(layer, &jobs, source_budget))
            .unwrap_or_default()
    } else {
        SourceCache::default()
    };
    // with_extension() replaces the suffix, so keep the temporary basename dot-free.
    let tmp = output.with_file_name(format!("building_{}_{}", k, std::process::id()));
    let mut writer = (!compressed)
        .then(|| FieldChainWriter::create(&tmp))
        .transpose()?;
    let mut archive = compressed.then(|| packed::Writer::new(&tmp)).transpose()?;
    let map = compressed.then(Mapping::get);
    let class_by_group: Vec<u32> = match (filter, map) {
        (Filter::Compact(_, c), Some(m)) if c.uniform_groups => {
            m.sets.iter().map(|s| c.of[s.ids[0] as usize]).collect()
        }
        _ => Vec::new(),
    };
    let mut source_bytes = 0u64;
    let mut actual = 0usize;
    let mut reads = 0u64;
    // More fields per wave amortize allocation and parallel scheduling.
    let max_batch = if compressed {
        (rayon::current_num_threads() * 64).clamp(64, 1024)
    } else {
        (rayon::current_num_threads() * 4).clamp(8, 128)
    };
    for (wi, chunk) in fields.chunks(window).enumerate() {
        let acc: Vec<Mutex<Vec<u64>>> = (0..chunk.len()).map(|_| Mutex::new(Vec::new())).collect();
        if let Some(cur) = cur {
            reads += jobs[wi]
                .iter()
                .map(|&i| cur.metas[i as usize].count as u64)
                .sum::<u64>();
            if let Some(p) = &cur.packed {
                source_bytes += jobs[wi]
                    .iter()
                    .map(|&i| p.size(i as usize) as u64)
                    .sum::<u64>();
            }
            jobs[wi].par_iter().try_for_each_init(
                || Source::new(moves.words),
                |src, &bi| {
                    src.scatter(
                        bi as usize,
                        cur,
                        graph,
                        moves,
                        &rank,
                        wi * window,
                        &acc,
                        &cache,
                    )
                },
            )?;
        }
        for (b, fields) in chunk.chunks(max_batch).enumerate() {
            let rows: Vec<Result<Row>> = fields
                .par_iter()
                .enumerate()
                .map_init(
                    || Output::new(filter),
                    |out, (i, &f)| {
                        if cur.is_some() {
                            let reached = acc[b * max_batch + i].lock().unwrap();
                            out.emit(filter, f, Some(&reached), moves, map, &class_by_group)
                        } else {
                            out.emit(filter, f, None, moves, map, &class_by_group)
                        }
                    },
                )
                .collect();
            for (&f, row) in fields.iter().zip(rows) {
                let row = row?;
                if row.states > 0 {
                    if let Some(w) = &mut archive {
                        w.push(f, row)?;
                    } else {
                        writer
                            .as_mut()
                            .unwrap()
                            .push_sorted_u24_block(f, &row.bytes)?;
                    }
                    actual += 1;
                }
            }
        }
        eprintln!(
            "forward F{k} window={}/{} fields={} elapsed_s={:.3}",
            wi + 1,
            jobs.len(),
            actual,
            start_time.elapsed().as_secs_f64()
        );
    }
    let states = if let Some(w) = archive {
        w.finish()?
    } else {
        writer.unwrap().finish()?
    };
    publish(&tmp, output, compressed)?;
    if cur.is_some_and(|c| c.packed.is_none()) {
        source_bytes = reads * 3;
    }
    source_bytes -= cache.saved_bytes;
    let decoded = reads - cache.saved_reads;
    eprintln!(
        "forward F{k} fields={actual} states={states} source_qid_reads={reads} decoded_qids={decoded} source_payload_bytes={source_bytes} elapsed_s={:.3}",
        start_time.elapsed().as_secs_f64()
    );
    Ok(())
}

fn forward(
    graph: &FieldGraph,
    index: &QStateIndex,
    q: &QForwardGraph,
    dir: &Path,
    out: &Path,
    stage: &str,
) -> Result<()> {
    let moves = Moves::new(index, q)?;
    let mib = std::env::var("ZXCL_BUILD_MIB")
        .unwrap_or_else(|_| "8192".into())
        .parse::<usize>()?;
    ensure!(mib > 0, "ZXCL_BUILD_MIB must be positive");
    let source_budget = std::env::var("ZXCL_SOURCE_MIB")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or((mib / 2).min(16384))
        .saturating_mul(1 << 20);
    let window = (mib.saturating_mul(1 << 20) / (moves.words * 8 + 64)).max(1);
    fs::create_dir_all(out)?;
    let export = stage
        .strip_prefix("expand-")
        .map(str::parse::<usize>)
        .transpose()?;
    let step = stage
        .strip_prefix("step-")
        .map(str::parse::<usize>)
        .transpose()?;
    let source = if step.is_some() {
        PathBuf::from(std::env::var("ZXCL_STEP_FROM")?)
    } else {
        out.to_owned()
    };
    let range = if let Some(k) = export.or(step) {
        ensure!(k < 10, "expected layer 0..9");
        k..=k
    } else {
        0..=9
    };
    let compressed = packed_mode()? && export.is_none();
    for k in range {
        let prefix = if export.is_some() {
            q_layer_prefix(out, k)
        } else {
            q_pruned_prefix(out, k)
        };
        if prefix.with_extension("field_index.bin").exists() {
            ensure!(
                FieldChainLayer::open_index_only(&prefix)?.packed.is_some() == compressed,
                "mismatched output format"
            );
            eprintln!("reusing {}", prefix.display());
            if stage == "lean" && path(dir, k).exists() {
                release_temp(dir, k)?;
            }
            continue;
        }
        ensure!(
            !prefix.with_extension("chains.u24.bin").exists()
                && !prefix.with_extension(packed::EXT).exists(),
            "partial output at {}. Select a fresh output directory",
            prefix.display()
        );
        let filter = Filter::open(dir, k, index, stage == "prune-original")?;
        let cur = if k == 0 || export.is_some() {
            None
        } else {
            Some(FieldChainLayer::open_index_only(q_pruned_prefix(
                &source,
                k - 1,
            ))?)
        };
        forward_layer(
            graph,
            cur.as_ref(),
            &filter,
            &moves,
            k,
            &prefix,
            window,
            compressed,
            source_budget,
        )?;
        if stage == "lean" {
            drop(filter);
            release_temp(dir, k)?;
        }
    }
    Ok(())
}

fn release_temp(dir: &Path, k: usize) -> Result<()> {
    let temp = path(dir, k);
    fs::remove_file(temp.join("rows.bin"))?;
    fs::remove_file(temp.join("index.bin"))?;
    fs::remove_dir(temp)?;
    Ok(())
}

// Cross-check samples against the ordinary qid transition relation, including
// every reveal. This uses no representative selection or reverse projections.
fn audit(
    graph: &FieldGraph,
    index: &QStateIndex,
    q: &QForwardGraph,
    dir: &Path,
    stop: usize,
) -> Result<()> {
    let mut rng = crate::XorShift64::new(0xb0ad_1a9e);
    let mut child = Table::terminal();
    let mut next = Classes::new(index, 10);
    for k in (stop..10).rev() {
        let classes = Classes::new(index, k);
        let table = Table::open(dir, k, &classes)?;
        let mut counts = vec![0u64; classes.reps.len()];
        for &id in &classes.of {
            counts[id as usize] += 1;
        }
        let mut frequencies = vec![0u64; table.offsets.len() - 1];
        for &f in &table.active {
            frequencies[table.by_field[f as usize] as usize] += 1;
        }
        let states: u64 = frequencies
            .par_iter()
            .enumerate()
            .map_init(
                || vec![0u64; table.words],
                |bits, (id, &multiplicity)| {
                    bits.fill(0);
                    union_row(bits, table.row(id as u32));
                    let mut n = 0;
                    visit(bits, |i| n += counts[i as usize]);
                    n * multiplicity
                },
            )
            .sum();
        let mut positives = 0u64;
        let mut tested = 0u64;
        let mut allowed = vec![0; table.words];
        let mut possible = vec![0; child.words];
        let mut choices: Vec<_> = (0..7).map(|_| vec![0; child.words]).collect();
        let two = (k == 5).then(|| graph.two_line_field());
        if let Some(two) = two {
            let id = table.by_field[two as usize];
            if id != MISSING {
                union_row(&mut allowed, table.row(id));
            }
            ensure!(
                (0..classes.reps.len() as u32).all(|c| has(&allowed, c)),
                "B5 lacks the two-line terminal field={two}"
            );
        }
        for _ in 0..table.active.len().min(1024) {
            let f = table.active[rng.gen_range(table.active.len() as u64) as usize];
            allowed.fill(0);
            union_row(&mut allowed, table.row(table.by_field[f as usize]));
            for p in 0..7u8 {
                possible.fill(0);
                for &to in graph.edges(f, p) {
                    let id = child.by_field[to as usize];
                    if id != MISSING {
                        union_row(&mut possible, child.row(id));
                    }
                }
                choices[p as usize].copy_from_slice(&possible);
            }
            for _ in 0..256 {
                let qid = rng.gen_range(index.states.len() as u64) as u32;
                let full = Some(f) == two
                    || (0..7u8).any(|p| {
                        q.records_for(qid, p)
                            .iter()
                            .any(|rec| has(&choices[p as usize], next.of[rec.child_qid as usize]))
                    });
                let compact = has(&allowed, classes.of[qid as usize]);
                ensure!(compact == full, "mismatch at B{k} field={f} qid={qid}");
                tested += 1;
                positives += u64::from(full);
            }
        }
        let size = fs::metadata(path(dir, k).join("index.bin"))?.len()
            + table.offsets.last().copied().unwrap();
        println!("B{k} fields={} states={states} compact_bytes={size} checks={tested} positive={positives} mismatches=0",table.active.len());
        next = classes;
        child = table;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_and_dense_rows_preserve_union() {
        for mask in [[0, 0], [0, 1 << 63], [5, 3], [u64::MAX, u64::MAX]] {
            let mut dst = [1, 2];
            union_row(&mut dst, &encode(&mask));
            assert_eq!(dst, [mask[0] | 1, mask[1] | 2]);
        }
    }

    #[test]
    fn horizon_projection_preserves_all_moves_and_reveals() -> Result<()> {
        let index = enumerate_qstates(&enumerate_states());
        let q = build_qforward_graph(&index);
        let moves = Moves::new(&index, &q)?;
        let mut next = Classes::new(&index, 10);
        for k in (4..10).rev() {
            let current = Classes::new(&index, k);
            if current.uniform_groups {
                for group in &moves.members {
                    for &id in group.iter().take_while(|&&id| id != MISSING) {
                        assert_eq!(current.of[id as usize], current.of[group[0] as usize]);
                    }
                }
            }
            for (i, &class) in current.of.iter().enumerate() {
                let rep = current.reps[class as usize];
                for p in 0..7 {
                    let records = q.records_for(i as u32, p);
                    let sample = q.records_for(rep, p).first();
                    assert_eq!(records.is_empty(), sample.is_none());
                    for r in records {
                        assert_eq!(
                            next.of[r.child_qid as usize],
                            next.of[sample.unwrap().child_qid as usize]
                        );
                    }
                }
            }
            next = current;
        }
        Ok(())
    }
}
