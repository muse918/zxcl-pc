# Build and solve the MDP

MDP construction and MDP solving are independent, restartable pipelines:

- `scripts/build_mdp.sh`: `graph.bin` to `forward_pruned/`
- `scripts/solve_mdp.sh`: `forward_pruned/` to the stable policy and full `V*`

Read the entire guide before starting. The outputs are very large and some stages take
hours or days.

For a prebuilt copy of the exact published state index or the optional
compressed builder, see [FAST_BUILD.md](FAST_BUILD.md). Either path replaces
the construction stages in sections 3 and 4 below.

## 1. Hardware and storage

My run used 24 physical CPU cores, 128 GiB of usable RAM and separate NVMe scratch.
Construction and solving put different kinds of load on storage:

| Phase | Minimum | Recommended |
|---|---|---|
| MDP build | 32 GiB RAM, 8 cores, 500 GiB NVMe scratch, 1.5 TiB persistent storage | 128 GiB RAM, 20+ cores, 2 TiB+ NVMe |
| MDP solve | 32 GiB RAM, 8 cores, 1 TiB NVMe active space plus archive storage | 128 GiB RAM, 20+ cores, 2 TiB+ NVMe plus result storage |

The 32 GiB profile trades memory for substantially more spill I/O and runtime. Load a
provided profile before starting either pipeline:

```bash
source config/low-memory-32gb.env
# or
source config/reference-128gb.env
```

The maximum forward-pruned value layer is about 81 GiB. The full pruned state set is
about 86.3 billion states, and one complete f32 value snapshot is about 321 GiB.

## 2. Configure paths

Keep persistent and disposable I/O on different devices when possible:

```bash
export ZXCL_DATA_DIR=/mnt/large/zxcl-pc
export ZXCL_SCRATCH_DIR=/mnt/nvme/zxcl-pc
export RAYON_NUM_THREADS=20
```

Optional tuning variables and their defaults are shown by:

```bash
./scripts/build_mdp.sh env
./scripts/solve_mdp.sh env
```

Path variables are independently overridable, so active indexes, spill and archival
results can live on different devices without symlinks:

| Variable | Purpose |
|---|---|
| `ZXCL_DATA_DIR` | Default persistent root |
| `ZXCL_SCRATCH_DIR` | Spill and temporary full-layer root |
| `GRAPH_BIN`, `RGRAPH_BIN`, `QGRAPH_PREFIX` | Graph input/output locations |
| `BACKWARD_DIR`, `PRUNED_DIR` | Constructed MDP locations |
| `ONE_LOOP_DIR`, `SEED_DIR`, `RESULTS_DIR` | Solver output locations |
| `SOLVER_BIN` | Prebuilt solver executable |

The remaining variables printed by `env` control thread counts, memory caps, shard
sizes, caches, GMRES limits and numerical tolerances. The checked-in profiles are
starting points for different machines; every value can be overridden.

The scripts never delete previous results automatically. A stage refuses to overwrite
an incompatible completed output; move or remove stale output deliberately before
rerunning it.

## 3. Obtain and verify the field graph

```bash
./scripts/download_graph.sh
./scripts/build_mdp.sh prepare
```

`prepare` builds the release solver, validates `graph.bin`, constructs `rgraph.bin`,
and writes the quotient-chain forward/reverse graphs.

## 4. Construct the state space

```bash
./scripts/build_mdp.sh backward
./scripts/build_mdp.sh prune
```

`backward` starts at the terminal perfect-clear field, constructs layers 9 and 8 in
memory, then expands layers 7 through 0 with the external-memory frontier-spill path.
Layer 5 also gets the two-line perfect-clear field with every queue, since reaching it
after five pieces is a win.
The resulting `backward/layerKq.*` files are a terminal-reachable superset.

`prune` intersects that superset with forward reachability from the empty boundary and
the forced-continuation condition. The resulting
`forward_pruned/layerKq_pruned.*` files define the final MDP index.

Earlier versions of this script left out the two-line field, so their layers 0 to 4
lack states that the published index has. `backward` and `prune` stop if they find
backward layers 0 to 5 without the marker of the current version. Move these six
layers aside and rerun. Layers 6 to 9 are reused. `prune` also stops if
`forward_pruned/` has any layer file but not that marker. It neither replaces such
layers nor reports them as done. Set a fresh PRUNED_DIR.

Validate the expected layer count before solving:

```bash
for k in $(seq 0 9); do
  test -s "$ZXCL_DATA_DIR/forward_pruned/layer${k}q_pruned.field_index.bin"
  test -s "$ZXCL_DATA_DIR/forward_pruned/layer${k}q_pruned.chains.u24.bin"
done
```

At this point MDP construction is complete. `forward_pruned/` is the only build output
required by the solver; retain or archive `backward/` if reproducibility is required.

## 5. Produce the u16 initialization seed

```bash
./scripts/solve_mdp.sh one-loop
```

This initialization does not evaluate all ten layers. It treats every surviving
layer-4 state as a full-valued boundary (`5040/5040`) and evaluates layers 3, 2, 1
and 0 backward in exact u16 units of `1/5040`. One f32 Bellman sweep then produces
`seed_l0/layer0.values.f32.bin`, which is used only to bootstrap policy iteration.

The normal defaults are therefore `ONE_LOOP_START_LAYER=3` and
`ONE_LOOP_BASE_FULL_NEXT_LAYER=4`. Both remain environment variables for experiments;
using `9` and `none` requests the substantially more expensive full ten-layer u16
calculation and is not required by the public solve pipeline.

## 6. Solve the infinite-horizon MDP

```bash
./scripts/solve_mdp.sh solve
```

For each round, the script:

1. performs one greedy argmax sweep and records a u16 action per state;
2. evaluates that fixed policy with matrix-free GMRES;
3. performs the next greedy improvement;
4. stops only when all ten policy files are byte-identical across consecutive rounds.

The safety limit is eight PI rounds (`MAX_PI_ROUNDS=8`). The solver stops earlier when
two consecutive policies are identical. Increase the limit only if your run reaches
it. The script reuses the initialization seed when GMRES needs a cold start.

The accepted f32 Bellman infinity-norm floor defaults to `3e-3`. Lower values may be
unreachable at V around 4,000 because a few f32 ULPs already exceed `1e-3`.

## 7. Materialize the final result

```bash
./scripts/solve_mdp.sh finalize
```

This writes:

- `results/vstar_boundary.f32.bin`: 817,740 quotient-boundary values
- `results/vstar_full/layerK.values.f32.bin`: all ten materialized value layers
- `results/policy_final/layerK.policy.u16.bin`: final greedy policy

`finalize` recomputes the greedy policy while materializing the layers and requires it
to be byte-identical to the stable policy recorded by `solve`.

## 8. Run both pipelines

After configuration and graph download, all stages can be run in order:

```bash
./scripts/build_mdp.sh all 2>&1 | tee build-mdp.log
./scripts/solve_mdp.sh all 2>&1 | tee solve-mdp.log
```

## 9. Materialize from the bundled layer-0 V*

The repository includes `precomputed/vstar_layer0.f32.bin`. Once `forward_pruned/`
has been built, PI and GMRES can be skipped:

```bash
./scripts/solve_mdp.sh from-vstar 2>&1 | tee materialize-vstar.log
```

This verifies the bundled file's size and SHA-256, writes it as
`results/vstar_boundary.f32.bin`, performs one backward argmax sweep to generate
layers 1–9 and the greedy policy, and preserves the supplied vector as layer 0.

An alternate boundary vector can be selected with `VSTAR_LAYER0`. Alternate files
must contain exactly 817,740 little-endian f32 values; only the bundled file has a
fixed checksum enforced by the script.

For long unattended runs, use your system's service manager and set an explicit memory
limit. On a NUMA machine, binding to the large-memory node can materially reduce
cross-node traffic.

## 10. Expected scale

My completed run had:

- 817,740 quotient boundary states
- approximately 86.3 billion total pruned states
- approximately 4,338.53 mean optimal boundary value

The solver decides when to stop by comparing consecutive policies. The mean value is
only a quick sanity check.
