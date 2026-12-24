# Packed state construction

Use this mode to build the same ordered state space with fewer temporary files
and a compressed on-disk index. It needs a compatible graph, Linux, a stable
Rust toolchain, and sha256sum. The scripts run from the project root.

## Build from the graph

```bash
export ZXCL_DATA_DIR=/mnt/ssd/zxcl
export ZXCL_SCRATCH_DIR=/mnt/ssd/zxcl-work
source config/low-memory-32gb.env   # or config/reference-128gb.env
./scripts/download_graph.sh
./scripts/build_fast.sh lean
./scripts/build_fast.sh check-packed
```

* `lean` uses a fresh temporary backward directory inside ZXCL_SCRATCH_DIR.
  Each backward layer is removed only after publishing its forward result.
  Existing backward directories are never reused or removed. A restart
  keeps completed packed layers and reconstructs backward data down to
  the first missing result. An interrupted run may leave the reported
  private scratch directory behind. Use one writer per directory.
* `packed` keeps and reuses FAST_BACKWARD_DIR. This is useful for repeated
  experiments. It is equivalent to `ZXCL_PACKED=1 ./scripts/build_fast.sh all`.
  Use `ZXCL_PACKED=1 ./scripts/build_fast.sh prune` with existing fast backward
  tables, or `prune-original` with the old backward tables.
* `all` without the flag keeps the earlier u24 format. Both formats
  use increasing field ID and qid order. The FCHNIDX1 field index and
  the offsets of every V and policy entry are preserved.
* `check-packed` scans all payloads and checks dimensions, group IDs,
  masks, state counts and per-record error checks. It does not prove the
  input graph is the published one. Compare a restored copy with the
  pinned SHA-256 manifest if you need that verification.

Packed layers live in PACKED_DIR, defaulting to
`$ZXCL_DATA_DIR/forward_packed_v1`. A new build needs an empty output
directory. Use fresh output, work and solver paths if the graph changes.
A completed field index is published last. Move any interrupted orphan
payload aside before retrying.

## Use the solver

```bash
ZXCL_PACKED=1 ./scripts/solve_mdp.sh afterstate-stats
ZXCL_PACKED=1 ZXCL_AFTERSTATE=1 ./scripts/solve_mdp.sh from-vstar
```

The second command expands the repository's bundled boundary, intended for
the reference graph. Use `all` for a new solve. Both the ordinary and the
afterstate solver read packed layers. The afterstate solver uses a second
logical view of the same group records. No stand-alone afterstate index or
extra full scan is needed. Afterstate policy entries remain indexed by qid.
The solve stage needs its own space for policy, values and scratch. Refer
to [AFTERSTATE.md](AFTERSTATE.md) for the numerical conventions.

## Convert a local index

```bash
export PRUNED_DIR=/mnt/ssd/hf-checkout
export PACKED_DIR=/mnt/ssd/zxcl/forward_packed_v1
./scripts/build_fast.sh pack
./scripts/build_fast.sh check-packed
UNPACKED_DIR=/mnt/ssd/roundtrip ./scripts/build_fast.sh unpack
PRUNED_DIR=/mnt/ssd/roundtrip ./scripts/build_fast.sh verify
```

Conversion alone requires no graph. For the last command set GRAPH_BIN to
the matching graph. Conversion preserves its input and refuses to overwrite
existing files. Each conversion or check can take a layer number, for example
`./scripts/build_fast.sh pack 5`. Use this form to finish specific missing
layers after an interruption. Unpack defaults to `$ZXCL_DATA_DIR/forward_export`.
The public HF index uses u24. A complete export costs about 259 GB.
For external tools that read raw u24 offsets, use the exported copy.

## Representation and memory

Each field has an ordered set of group IDs from the canonical qid enumeration.
Groups consist of the available pair, four tail pieces and the bag immediately
before reveal. For each group we retain the exact set of surviving qids.
In the fast builder the B5–B9 intersection accepts an entire group or rejects
it. Earlier layers can be partial. Solver reads always reconstruct increasing
qid order. The optimizer makes no policy decisions during construction.

The companion `chains.g1.bin` starts with ZXCGID01. The final 20 bytes per
field hold a little-endian u64 payload offset, u32 length, u32 group count
and u32 error check. A bounded dictionary shares identical records only
after comparing every byte. The unchanged field index supplies the original
qid counts and cumulative offsets. Keep the packed files immutable during
use. The reader maps them read-only. The record checks detect accidental
corruption and are not cryptographic authentication.

* The low flag bit chooses between base-128 gaps (starting at zero and
  skipping the previous ID) and a bit per possible group.
* The second bit indicates a partial field. For these fields, masks are
  bit-packed in increasing group order, with one bit per possible sibling
  in increasing qid order. Singletons are implicit. The last four bytes
  give the mask start relative to the record. Without this flag every
  member survives.
* The forward pass writes group records directly, bypassing expansion to
  u24. On a packed source it applies only active placed pieces and surviving
  sibling moves. It caches (group, mask) words for blocks used in the most
  destination windows first. The cache is rebuilt for each layer.
* ZXCL_BUILD_MIB still limits destination masks. ZXCL_SOURCE_MIB limits the
  additional source cache, defaulting to half the mask budget capped at
  16,384 MiB. Use 0 to disable it. Budget extra RAM for the graph, reverse
  tables, job lists, temporary planning, worker buffers and OS file cache.
  The source and mask budgets are separate. The default 32 GiB profile
  uses 8 GiB of destination masks and up to 4 GiB of source cache.
* The log reports logical source qids, corresponding qids decoded from
  the input and source payload bytes. The latter excludes directory
  entries and RAM cache hits. It is independent of OS page caching and
  disk read-ahead.

## Tests and measurements

```bash
cargo fmt --all -- --check
cargo test --locked
cargo build --release --locked --bin zxcl
python3 scripts/test_packed.py
```

The integration test compares a full synthetic ten-layer rebuild, a
partially pruned input, a raw and packed value sweep, afterstate policies,
resumption and private scratch cleanup. To benchmark a particular step,
prepare matching PRUNED_DIR and PACKED_DIR sources for the previous layer
and FAST_BACKWARD_DIR for the destination. The following example uses
ten windows on the measured F5 excerpt. Larger inputs may need more space.

```bash
ZXCL_BUILD_MIB=128 ZXCL_SOURCE_MIB=128 RAYON_NUM_THREADS=7 \
  python3 scripts/bench_packed.py 6 --runs 3
```

The benchmark alternates order, includes a cache-off case, reports both
layer and process times, and checks the last outputs byte for byte. It
stores all trial outputs and one restored layer in temporary scratch.
BASELINE_BIN optionally points to a previous release for the raw path. It
must accept the marker in FAST_BACKWARD_DIR, which releases without the
two-line terminal in B5 do not.

### Public data measurements and estimates

The sample uses the pinned revision in [forward_pruned.json](../config/forward_pruned.json).
It includes all of F0, F1 and F9. For F2–F8 it uses six contiguous ranges
per layer, starting at the midpoints of equal field-count intervals.
Each range contains whole field blocks up to and including the block that
brings it to 2.2 million qids. The sample field indexes have rebased offsets.
The combined sample contains 207,247,858 qids. Original and unpacked indexes
and chains matched byte for byte across all ten sample layers. The measured
sizes include field indexes.

| Data | u24 | g1 |
|---|---:|---:|
| Tested sample | 621,906,294 bytes | 52,128,887 bytes |
| Full state index | 259.16 GB published | about 38.45 GB estimated |

The sample overweights dense early layers. To estimate each full layer,
scale the sampled payload bytes per qid by the actual state count, then
add its field index, 20 bytes per field and the file header. Summing those
estimates gives an 85% reduction versus the published full raw index.
Approximate g1 sizes in decimal GB by layer follow.

| Layer | F0 | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GB | <0.001 | 0.014 | 0.583 | 7.01 | 15.65 | 7.08 | 5.64 | 2.23 | 0.24 | 0.003 |

With the standard graph, the output plus graph would occupy about 39 GB.
Retaining all fast backward layers would bring this to around 117 GB.
In lean mode the estimated high point is about 85 GB during F3. At that
point B3–B9 are still present, and F0–F3 have been written. The backward
estimate uses measured B5–B9, samples of 8,192 B4 and 1,024 B3 patterns,
and upper bounds for B0–B2. Use ample headroom. No full-size build was
performed on the 20 GB test disk. These estimates exclude solver outputs,
other existing files, previous runs, compilation and filesystem overhead.

### Isolated forward benchmark

The benchmark used the standard graph, B6, and 12,000 consecutive F5
fields starting at zero-based field block 2,231,368. The excerpt includes
70,019,526 source qids. Its output has 37,811 fields and 204,691,708
qids. Only the excerpt was propagated. The resulting F6 is a subset of
the published F6. The u24 output chains took 614,075,124 bytes. The g1
payload including its directory took 52,956,921 bytes. Both formats have
the same 605,000-byte field index.

With 128 MiB for destination masks, the step used ten windows. Counting
logical reads across all windows gives 427,558,057 qids, or 1,282,674,171
u24 bytes. The codec alone reduced requested payloads to 140,484,106 bytes.
With a 128 MiB source budget, 11,615 cached blocks reduced the decoded
source to 70,019,526 qids and requested payloads to 23,375,374 bytes.
These are application-level byte counts, not measured disk transfers.

Using rustc 1.85.1 release builds, seven Rayon workers and the budgets
above, the measured medians of three runs on one Linux host were

| Implementation | F5 to F6 step | Standalone process including setup |
|---|---:|---:|
| Previous fast builder with u24 | 7.097 s | 12.776 s |
| Packed without source cache | 3.068 s | 9.089 s |
| Packed with source cache | 2.040 s | 7.503 s |

The baseline was the preceding fast-build release. The final restored
output matched its field index and chains. The two packed modes also
produced identical files. The result is sensitive to the machine, page
cache and number of windows. It does not establish a speedup for all
ten layers.
