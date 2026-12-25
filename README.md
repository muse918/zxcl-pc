# zxcl

`zxcl` is a Rust project I made to build and solve a Tetris Perfect Clear MDP.
It starts from `graph.bin`, builds the reachable state layers, finds a policy with
Policy Iteration + GMRES, and can write the value table for every layer.

This repository only contains that pipeline. It does not include a bot, game client,
viewer, or gameplay frontend.

## What's here

| Path | Contents |
|---|---|
| `src/` | MDP builder and solver |
| `scripts/` | Restartable build and solve commands |
| `config/` | Example settings for 32 GiB and 128 GiB machines |
| `precomputed/` | The layer-0 `V*` file from the direct solver |
| `docs/` | Build notes and file formats |

## Just V*

The layer-0 `V*` can be computed from `graph.bin` alone, without building the MDP:

```bash
./scripts/download_graph.sh
./scripts/solve_mdp.sh direct
```

This needs about 11 GB of RAM and no scratch space. It took 65 minutes on a busy cloud
VM with 4 virtual CPUs. Graphs for other kick tables work too. See
[Direct solver](docs/DIRECT.md). The rest of this page
is about the full index, and about values and policies for all layers.

## Before running it

The full job is large. My run used 128 GiB RAM, fast NVMe scratch space, several
hundred GiB of persistent storage, and took several days. A 32 GiB profile is included,
but it relies much more heavily on disk spill and will be slower.

See [docs/BUILD_MDP.md](docs/BUILD_MDP.md) for storage estimates and the available
environment variables.

## Build with a compressed index

To start with only graph.bin, run the following after choosing your data
and scratch paths and loading a hardware profile.

```bash
./scripts/download_graph.sh
./scripts/build_fast.sh lean
./scripts/build_fast.sh check-packed
```

The lean builder writes directly to `forward_packed_v1/` and discards its
own temporary backward files layer by layer. Use `packed` instead of
`lean` to retain reusable backward tables. Set `ZXCL_PACKED=1` when running
`scripts/solve_mdp.sh`. The afterstate solver can reuse the embedded group
index. Existing u24 layers can be converted with `./scripts/build_fast.sh pack`.
See [Packed state construction](docs/PACKED.md) for commands, memory
budgets and verified scope.

## Faster ways to get the MDP

For the published graph, `./scripts/build_fast.sh reuse` retrieves and verifies
the 20 state-index files (259.16 GB) and the graph (0.51 GB if missing).
This skips both construction passes. It downloads no V or policy tables.
Run `./scripts/build_fast.sh plan` to preview paths and sizes.

For a fresh computation from graph.bin, `./scripts/build_fast.sh all` uses
compressed backward reachability and a grouped forward pass. The solver reads
the usual field indexes and sorted u24 files. See [Fast construction and
reuse](docs/FAST_BUILD.md) for an existing dataset checkout, benchmarks,
memory controls, validation and the limits of testing.

Indexes built by earlier versions of the scripts lack states in layers 0 to 4
that win only by a two-line clear. The published index has them. Rebuild old
ones in fresh directories.

## Quick start

From this component directory:

```bash
cargo test --locked
./scripts/download_graph.sh
```

`graph.bin` is downloaded separately. The script gets the file published with
[randomidiot13/hydra](https://github.com/randomidiot13/hydra) and checks its size and
hashes. You can also download it from the original
[Google Drive link](https://drive.google.com/file/d/1XEYrDFhatN-McOcpTpWuAYq8ubyanJtq/view?usp=sharing)
and put it at `data/graph.bin`.

Choose storage paths and load a hardware profile:

```bash
export ZXCL_DATA_DIR=/mnt/large/zxcl-pc
export ZXCL_SCRATCH_DIR=/mnt/nvme/zxcl-pc
source config/reference-128gb.env
```

Build the MDP:

```bash
./scripts/build_mdp.sh prepare
./scripts/build_mdp.sh backward
./scripts/build_mdp.sh prune
```

Then solve it:

```bash
./scripts/solve_mdp.sh one-loop
./scripts/solve_mdp.sh solve
./scripts/solve_mdp.sh finalize
```

Both scripts also accept `all`. Completed stages are kept so a long run can be
restarted. Use `./scripts/build_mdp.sh env` and `./scripts/solve_mdp.sh env` to see the
current paths and tuning values.

## Compact afterstate solver

After building `forward_pruned/`, you can store one discounted expectation per
pre-reveal group in layers 1–9. The full layer-0 boundary and the u16 policies
keep their original layout. To measure the exact size on your index and then
materialize the bundled solution, run

```bash
./scripts/solve_mdp.sh afterstate-stats
ZXCL_AFTERSTATE=1 ./scripts/solve_mdp.sh from-vstar
```

The first command is optional and reads every pruned chain. The second creates a
separate index and writes under `results/afterstate/` by default. See
[Afterstate solver](docs/AFTERSTATE.md) for storage accounting, the optional
reduced GMRES system, data formats and validation. Its sweeps work on whole
fields and replay policies from packed bits, see [Field kernels](docs/FIELD_SWEEP.md).

## Using the included layer-0 V*

If you only want to rebuild the full value layers and policy, first build the MDP and
then use the included layer-0 file:

```bash
./scripts/build_mdp.sh all
./scripts/solve_mdp.sh from-vstar
```

This creates the files under `data/results/` by default:

- `vstar_boundary.f32.bin`: the included layer-0 `V*`
- `vstar_full/layerK.values.f32.bin`: values for layers 0-9
- `policy_final/layerK.policy.u16.bin`: the best placement recorded for each state

The files are raw arrays aligned with the matching `forward_pruned/` index; they are
not a standalone bot or lookup API. See [docs/DATA.md](docs/DATA.md) before reading
them from another program. Set `RESULTS_DIR` to write them somewhere else.

The pipeline is roughly:

```text
graph.bin
  -> rgraph / qgraph
  -> backward layers
  -> forward prune
  -> layer 0-3 u16 starting value
  -> Policy Iteration + GMRES
  -> stop when the policy no longer changes
  -> V* for layers 0-9
```

Some useful numbers from my run:

- 15,185,706 fields in `graph.bin`
- 817,740 layer-0 states
- about 86.3 billion states across layers 0-9
- mean layer-0 `V*` of about 4,338.53 PCs

These are useful for spotting a broken or incomplete run, but they are not hard-coded
into the solver.

## License

GPL-3.0-only. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
