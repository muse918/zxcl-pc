# Reuse or rebuild the state index

See [Packed state construction](PACKED.md) for the optional g1 format.
It preserves qid order, embeds the afterstate index and supports conversion
to the original u24 files. The u24 workflow described below stays available.

The solver needs the original ordered pairs of field indexes and u24 chains.
It can use those files directly from a local dataset checkout, from a selective
download, or from a new build. Choose one path per output directory.

## Use the published graph and state index

The [public dataset](https://huggingface.co/datasets/muse918/tetris-4lpc-mdp-vstar-policy)
contains the ten pruned layers. The checksums in
[forward_pruned.json](../config/forward_pruned.json) pin revision
`ea61380b31fa3dc9ffb4c8505c9a09c1b421ef31`. The graph SHA-256 matches
the graph specified in [DATA.md](DATA.md). The 20 index files describe
86,329,867,487 states in 259,160,779,885 bytes (241.36 GiB). The graph adds
510,917,451 bytes. No backward tables or scratch are required.

For an existing flat checkout, point both paths at the downloaded files.
The verify command reads each file once for SHA-256. It does no network I/O,
compilation, copying, or solving. The exported paths also work for
`scripts/solve_mdp.sh` in the same shell.

```bash
export PRUNED_DIR=/mnt/ssd/tetris-4lpc-mdp-vstar-policy
export GRAPH_BIN="$PRUNED_DIR/graph.bin"
./scripts/build_fast.sh verify
```

For a selective download, start in a fresh shell or unset the two overrides.

```bash
export ZXCL_DATA_DIR=/mnt/ssd/zxcl
./scripts/build_fast.sh plan
./scripts/build_fast.sh reuse
```

This path needs Python 3 and curl. It fetches the standard graph if absent
and only the pruned state files. It verifies every existing file and refuses
mismatches. Interrupted transfers use `.hf-part` files. Rerun the command to
resume where the server supports ranges. A corrupt partial file should be
moved aside before retrying. Use a single downloader per directory. If the
full dataset already exists, use the checkout commands above to avoid a copy.

The dataset's layer-0 f32 vector differs from the one bundled with this
project. In the tested revision the maximum absolute elementwise difference
was 0.16015625 across the 817,740 positions. Reuse leaves all values and
policies untouched. To expand an existing HF checkout's own f32 boundary
explicitly, use `VSTAR_LAYER0="$PRUNED_DIR/layer0.values.f32.bin"` with
`scripts/solve_mdp.sh from-vstar`. A new greedy sweep need not reproduce
the published policy. The optional [afterstate solver](AFTERSTATE.md)
still creates a separate group index on first use.

## Compute the layers locally

For a compatible new graph or a build from scratch, choose fresh directories.
The original commands in [BUILD_MDP.md](BUILD_MDP.md) remain available.

```bash
source config/low-memory-32gb.env
export ZXCL_DATA_DIR=/mnt/ssd/new-run
./scripts/download_graph.sh   # omit if GRAPH_BIN already points to your input
./scripts/build_fast.sh all
```

Use Linux, a stable Rust toolchain and sha256sum. The script builds the
release binary unless SOLVER_BIN specifies one. `all` runs `backward` then
`prune` in the same process. The new builder reads graph.bin directly,
creates qforward once and does not need rgraph, on-disk qgraph, or candidate
spools. The graph format, field count, queue rules and PC terminals must still
match this project. A graph change invalidates the published index.

| Setting | Purpose |
|---|---|
| GRAPH_BIN | Defaults to $ZXCL_DATA_DIR/graph.bin |
| FAST_BACKWARD_DIR | Defaults to $ZXCL_DATA_DIR/backward_fast_v1 |
| PRUNED_DIR | Defaults to $ZXCL_DATA_DIR/forward_pruned |
| RAYON_NUM_THREADS | Worker count, default 6 |
| ZXCL_BUILD_MIB | Destination masks per window in MiB, default 8192 or PRUNE_HOT_CAP_GIB times 1024 |
| ZXCL_BACKWARD_STOP | Lowest layer to build or audit, default 0. Only used with backward or check |

The window budget covers **only** destination masks. Allow additional RAM for
the graph, worker buffers, source job lists, backward signatures, tables and
the OS file cache. Larger windows reduce repeated source reads. The final
uncompressed state index is still 241.36 GiB for the reference dataset.
Allow additional space for compact backward files. Full peak disk usage and
runtime for the new builder have not been measured.

If old-style `backward/layerKq.*` files already exist for the same graph,
skip the new backward pass. Set BACKWARD_DIR if necessary.

```bash
PRUNED_DIR="$ZXCL_DATA_DIR/new-pruned" ./scripts/build_fast.sh prune-original
```

These backward files must come from the current `build_mdp.sh`. The command
refuses a layer 5 without the two-line terminal.

Indexes and backward files built by earlier versions of either script lack
the states that win only by the two-line clear. That affects pruned layers 0
to 4 and backward layers 0 to 4. The published index has these states, so an
old build does not match its checksums. The build stages refuse directories
of earlier versions by their marker, except an unmarked `step-K` source (see
below). Use fresh directories, or `reuse` for the published index. Conversion
and the solver do not check this.

Each new output directory must initially be empty. Completed layers can be
reused when restarting with the same graph and mode. A marker records the
graph checksum, format and terminal rules. Legacy inputs and a supplied step
source must remain unchanged. Use one writer per directory. The builder
writes a temporary directory for each backward layer and publishes the
forward index last. Interrupted writes may leave temporary files, or a chains
file with no index. Move incomplete outputs aside before resuming. The marker
checks identity, not the integrity of every byte. Use `verify` for a full
comparison with the published reference. Use new solver output and cache
directories when switching graphs or indexes.

## Algorithm

- B10 contains the empty field and every possible queue. With h placements
  left and h at most six, the current pair and first h−1 queued pieces
  determine all possible placement sequences. The newer reveals cannot
  be played before the terminal. B4 through B9 project qids accordingly.
  B0 through B3 retain the full bag and queue. This is Boolean reachability.
  The solver still sees every available observation.
- B5 contains the two-line field with every possible queue, whether or not
  the graph gives that field edges of its own. A placement into it is a win,
  so B4 holds each queue that can make it. The forward pass ends the path
  there and never lists the field in F5.
- Each backward layer interns the exact sorted set of (placed piece, child
  pattern) edges for each field. For a given piece the builder unions the
  child masks, then takes the reverse transition once. A short row stores
  sorted u32 IDs and a dense row stores a bitmap. Physical fields remain
  distinct even when their rows are shared.
- For forward reachability, every placed piece leads to a full group of
  possible reveals. The builder checks that invariant for all transitions.
  A source block is read once per relevant destination window. Each source
  accumulates one group mask per piece. Each target receives their union.
  The backward intersection is done once per target. Starting at B5,
  a whole group passes or fails together. Earlier layers and the legacy
  input mode test the surviving qids individually.
- A set bit is emitted in the original increasing qid order. Two-line
  terminals end the path. F9 is the final output and needs no sweep to
  produce an unused F10. A destination mask takes 25,648 bytes for
  205,170 groups, compared with 102,224 bytes for 817,740 qids.
  This difference concerns dense masks, not total process memory.

## Reproducible checks

```bash
cargo test --locked
cargo build --release --locked --bin zxcl
python3 scripts/test_fast_build.py
```

The unit test exhausts the projected queue transitions. The integration
test uses a small synthetic edge set with the real field count. It computes
the index in Python from the queue rules, runs both construction pipelines
and compares all 20 files byte for byte. In layers 0 to 4 some states win
only by the two-line clear. It also checks legacy backward input, checkpoint
reuse, graph changes and the refusal of directories from earlier versions.

For a bounded experiment using the standard graph, select a separate data
root for backward and diagnostic output. The following fetches only F8,
F9 and the graph, then rebuilds F9 from F8 without using F9 as an input.

```bash
export ZXCL_DATA_DIR=/mnt/ssd/fast-check
./scripts/build_fast.sh reuse --layers 8 9
ZXCL_BACKWARD_STOP=9 ./scripts/build_fast.sh backward
./scripts/build_fast.sh step-9
PRUNED_DIR="$ZXCL_DATA_DIR/forward_step" ./scripts/build_fast.sh verify --layers 9
```

`step-K` reads the previous layer from ZXCL_STEP_FROM (default PRUNED_DIR)
and writes to FAST_STEP_DIR (default forward_step). A source without a
marker is accepted unchecked, because the published index has none. An index
from an earlier `build_mdp.sh` has none either, and `step-1` to `step-4`
from it write a layer that lacks states. These four print a note. Check such
a source with `verify` first.

`expand-K` materializes an entire unpruned B layer into FAST_EXPORT_DIR
(default backward_export). That can require hundreds of GB for a single
layer. `check` counts the represented states and checks a deterministic
sample against the complete one-step qforward relation using the next
backward table. In B5 it also requires the two-line field with every queue.

```bash
ZXCL_BACKWARD_STOP=5 ./scripts/build_fast.sh backward
ZXCL_BACKWARD_STOP=5 ./scripts/build_fast.sh check
```

## Measured scope

The production graph had 15,185,706 fields. The following measurements cover
only B9 down to B5. The compact column includes both row data and its index.
The raw comparison is calculated from the number of represented states
(three bytes each) and the field-index layout (24 bytes plus 16 per field).
Only the B9 raw files were physically generated for this comparison.
B5 was measured before it held the two-line field with every queue, which
adds at most one field, one pattern and 7,240 compact bytes.

| Layer | Fields | Shared patterns | Queue classes | Represented states | Compact bytes |
|---|---:|---:|---:|---:|---:|
| B9 | 100 | 7 | 28 | 21,078,000 | 944 |
| B8 | 19,405 | 200 | 196 | 1,254,659,814 | 163,272 |
| B7 | 752,753 | 9,889 | 1,365 | 20,057,322,768 | 7,800,048 |
| B6 | 4,769,952 | 277,986 | 9,198 | 87,516,984,851 | 287,102,784 |
| B5 | 6,805,146 | 1,684,163 | 57,750 | 150,897,508,272 | 7,632,822,824 |

A clean run of the final builder took 38.253 seconds for B9 through B5
with seven workers, including graph identification and queue setup.
These five layers took 7,927,889,872 bytes in total. The equivalent raw
layout would take 779,440,218,931 bytes, a 98.98% saving on this subset.
The expanded B9 index and chain files matched the original builder byte
for byte. The B9–B5 audit checked 1,074,176 sampled field/qid pairs without
a mismatch. This is a sample, and the comparison uses the next compact
table for each single-step test. Earlier layers have much wider rows.
No full-graph time or storage ratio follows from these five layers.

The independent F8 to F9 test used the published 1,047,622,806 F8 states,
the graph and a freshly computed B9. F9 had 100 fields and 20,959,824
states. Both output files matched the published SHA-256 and contents.
With ZXCL_BUILD_MIB=1 the same result was produced in three windows.
The full ten-layer output comparison was run on the synthetic test graph.
The complete public index exceeds the test machine's 20 GB disk.

### F8 to F9 timing

| Implementation | Time inside the forward layer | Time including graph and queue setup |
|---|---:|---:|
| Original direct bitset loop | 206.853 s | Unmeasured |
| Grouped, 1 Rayon thread | 12.541 s | 20.216 s |
| Grouped, 7 Rayon threads | 2.308 s | 8.739 s |

These are individual release-mode observations on the same Linux host
with rustc 1.85.1. The layer times are the program's own elapsed timers.
The legacy step includes loading its per-field bitsets (0.172 s). The
compact step opens its B9 mapping before starting its layer timer.
Both timers include output generation. The standalone grouped command
also checks the graph hash and builds the queue and move tables, work
shared across layers in an all-stage run. The OS page cache was not
flushed. No timing here estimates the end-to-end speedup.

The baseline was a temporary copy of commit
`1f9dffa691b7a519f46028f5d56728873f406ecf`. For the isolated comparison,
the driver in `run_forward_prune_q` skipped F0 initialization and ran
only iteration 8 with the published F8 in the output directory. The
original `process_forward_direct_full_bitset_layer` was unchanged.
This loop is sequential even when RAYON_NUM_THREADS is 7. Its B9 input
was the original raw table, independently matched by `expand-9`.
The new step reads the compressed B9 table. The isolated baseline, both
grouped runs and the three-window run all produced the two published
F9 files exactly.

The synthetic end-to-end check on 229 edges took 33.589 seconds with
the original shell pipeline and 4.905 seconds with the grouped builder.
Both used the same precompiled release binary. Much of this small-fixture
difference is repeated startup and graph scanning. Use the script to
measure your machine, and benchmark your own graph before budgeting time.
