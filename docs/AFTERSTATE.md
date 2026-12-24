# Compact afterstate solver

See [Packed state construction](PACKED.md) for the optional g1 format.
It preserves qid order, embeds the afterstate index and supports conversion
to the original u24 files. The u24 workflow described below stays available.

The sweeps use the kernels described in [FIELD_SWEEP.md](FIELD_SWEEP.md).

This option shares the expectation of a placement across all parents that
produce the same field, available pair, four known tail pieces and pre-reveal
bag. The player still sees the full queue before choosing a placement. No
action is shared across distinct observations.

## Run

Use the paths and hardware profile from [BUILD_MDP.md](BUILD_MDP.md). The
existing graph and forward-pruned layers can be reused without a new MDP
build. These commands work from the root of the project.

```bash
# Optional read-only scan of all ten pruned layers. No graph required.
./scripts/solve_mdp.sh afterstate-stats

# Expand the supplied layer-0 V* and calculate the greedy policy.
ZXCL_AFTERSTATE=1 ./scripts/solve_mdp.sh from-vstar
```

For a new solve, run the following instead of `from-vstar`.

```bash
ZXCL_AFTERSTATE=1 ./scripts/solve_mdp.sh all
```

The script uses the existing seed when present. The u16 initialization is
unchanged. The f32 seed sweep, greedy improvement, fixed-policy evaluation,
and final materialization use compact layers. With the flag unset, the script
uses the original value format. The compact script appends `/afterstate` to
the result and scratch roots, including a custom `RESULTS_DIR`. It reuses
the PI emit scratch directory and the PI evaluation scratch directory across
rounds. Policies and accepted boundary vectors remain per-round files.

A separate command can prepare the index in advance.

```bash
./scripts/solve_mdp.sh afterstate-index
```

The default is `$ZXCL_DATA_DIR/afterstate_index_v1`. Set
`AFTERSTATE_INDEX_DIR` to choose a different location. Building the index
also computes the same statistics as the scan, saved in `sizes.txt` when
built through the script. It uses a temporary sibling directory and renames
it on success. A failed build can leave a `.building.*` directory. The
script reuses completed indexes. Use a fresh index, results and scratch
location for a different pruned build. Keep solver options consistent when
resuming. The Rust commands accept `ZXCL_AFTERSTATE_INDEX` as the path to
a prepared index, set automatically by the wrapper in compact mode.

## What the sizes mean

Write N for the number of original states in layers 1–9, G for the number
of nonempty field/group pairs in those layers, and B for their field count.
A field that occurs on multiple layers counts once on each layer.

| Data | Original bytes | Compact bytes |
|---|---:|---:|
| Layer 0 boundary | 3,270,960 | 3,270,960 |
| Layers 1–9, values | 4N | 4G |
| Extra index | 0 | 3G + 16B + 216 |
| All policy entries | 2(N + 817740) | 2(N + 817740) |

The original forward-pruned index is still required. The reported
`net_saved_bytes` is the saving for **one** full value snapshot including
the new index. It excludes unchanged data, scratch files, filesystem
allocation overhead, and prior PI rounds. The extra index is shared across
snapshots. A sparse field with only one surviving reveal per group does
not benefit from compression. The net saving can be negative on a very
sparse index. Use the scan to measure the actual distribution before
allocating space. The scan reads roughly three bytes per original state.

## Layout and exact arithmetic

- `vstar_full/layer0.values.f32.bin` is the full post-reveal V vector.
  For `from-vstar` it is the canonical input vector.
- `vstar_full/layerK.after.f32.bin` for K from 1 through 9 contains one
  little-endian f32 per entry of the matching `layerK_after_v1` index.
  The index uses the existing FCHNIDX1 and sorted u24 chain formats.
- `policy_final/layerK.policy.u16.bin` uses the original post-reveal
  `forward_pruned` offsets in every layer. Keep using the original index
  for policy lookups.

Given a quotient chain q, let r be the final base-7 digit of its tail5.
Recover the previous bag with `reverse_bag(q.bag_mask, r)`. The group key
is `(q.avail, q.tail5 % 2401, previous_bag)`. Group IDs start at zero and
are assigned at first occurrence while walking all 817,740 original qids
in ascending order. This yields 205,170 group IDs. Within a field only
groups with at least one surviving child have an entry.

For each group, the stored value is

```text
W(field, group) = (gamma * sum_r V(field, child_r)) / popcount(previous_bag)
```

All eligible reveals remain in the denominator. Pruned children and
absent groups contribute zero. Within a group, decreasing qid corresponds
to increasing revealed piece ID, preserving the original f32 addition
order. A bag refill has only one reveal. The solver checks coverage,
ordering, group membership and finite sums during compaction.

At a nonterminal placement, read W using the target field and the group
of the first child in `records_for(qid, placed)`. All other reveal children
have that same group ID. The stored W already includes the discount. A
completed PC at layer 4 or 9 still uses the terminal contribution
`mean_r(1 + gamma * V0(child_r))`. The ordering of legal actions and the
strict comparison for breaking ties are unchanged.

W alone cannot reconstruct the individual V values in the group. To
obtain the original per-state files, run the original `from-vstar` path
with the same boundary and the compact flag unset. For an externally
solved boundary use `VSTAR_LAYER0` as described in the build guide.

## Optional reduced GMRES

The default compact mode still solves for all 817,740 layer-0 entries.
To reduce the Krylov dimension as well, use a fresh result directory
and enable the second option.

```bash
ZXCL_AFTERSTATE=1 ZXCL_REDUCED_GMRES=1 ./scripts/solve_mdp.sh all
```

For fixed policy pi, let F map the terminal contribution vector U to the
full layer-0 V using a backward sweep. Let R map V back to U by computing
the terminal mean including the PC reward. The full system is V = F(R(V)).
The reduced system is U = R(F(U)). The latter has 205,170 unknowns.
The linear GMRES operator drops the reward. The affine operator includes it.
The reduced solve uses an additional sweep to recover the full V via F.
The acceptance check always uses a full-size Bellman residual. The ordinary
boundary file is only written after this check passes. Intermediate reduced
snapshots carry `.reset.iter` in their names and hold U.

Rounding and stopping criteria can change the recovered V, tie decisions
and iteration count. The reduced mode is optional. Policy stability and
final verification are still required by the solve script.

## Check on a small fixture

```bash
cargo test --locked
cargo build --release --locked --bin zxcl
python3 scripts/test_afterstate.py
```

Rust tests use the supplied V* and every legal quotient transition,
including linear evaluation of signed vectors. The CLI test generates
a temporary sparse graph with synthetic edges and pruned memberships,
exercises both PC paths, compares layer 0 and all policy bytes, checks
the rolling seed and disk, RAM and mmap paths, and verifies both GMRES
systems. Its timings include process startup. They do not predict
performance on the full graph. The script needs a Unix filesystem and
a few GiB of free memory.

### Local performance check

Run `python3 scripts/bench_afterstate.py` after the release build to repeat
the synthetic comparison. It alternates which solver runs first over four
pairs, using three Rayon threads, RAM next-layer values, gamma 1 and a
warm reusable index. Each pair must produce identical layer-0 and policy
bytes. The wall time includes process and graph loading. The layer time
sums the ten reported per-layer durations. Index build time is separate.

One local run on the 5,110,875-state fixture produced these numbers.

| Measurement | Reference | Compact |
|---|---:|---:|
| Value files | 20,443,500 bytes | 7,834,680 bytes |
| Additional index | 0 | 3,423,294 bytes |
| Policy files | 10,221,750 bytes | 10,221,750 bytes |
| Median layer time | 0.934 s | 0.666 s |
| Median command wall time | 3.495 s | 2.966 s |

The one-time compact index build took 1.12 s. The net storage saving was
9,185,526 bytes per first snapshot. The fixture has just two active
fields per intermediate layer. Large sparse layers, cache misses,
disk-backed values and the extra index I/O can change the tradeoff.
