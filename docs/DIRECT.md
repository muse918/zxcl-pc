# Direct solver

`solve-direct` computes the layer-0 V* from graph.bin alone. It builds no state
index, stores no layers and no policies, and needs no scratch space.

```bash
./scripts/solve_mdp.sh direct
```

The script writes `layer0.values.f64.bin` and `layer0.values.f32.bin` to
`DIRECT_DIR` (default `data/direct`). Every sweep is saved, and an interrupted run
continues from the last one. `input.txt` records the discount and the graph, and
another input is refused in the same directory. To write the values and policies of all
layers, build or download the state index and pass the f32 file on:

```bash
VSTAR_LAYER0=data/direct/layer0.values.f32.bin ./scripts/solve_mdp.sh from-vstar
```

| Variable | Default | Effect |
|---|---:|---|
| MDP_GAMMA | 1.0 | discount per placed piece, as in the other stages |
| DIRECT_START | 1000 | start value, or a file with layer-0 values as f32 or f64 |
| ZXCL_DIRECT_CACHE | auto | 1 keeps about 4 GB of tables between sweeps, 0 builds them again. auto keeps them if 14 GB are available |
| RAYON_NUM_THREADS | 20 | threads |

A solution of a similar graph is a good start and saves some sweeps. The command
`zxcl sweep-direct GRAPH LAYER0_VALUES OUT_FILE [GAMMA]` applies one Bellman
sweep to an f32 vector. For the same input it returns the same bits as the
indexed kernels.

`from-vstar` prints max |T(V)-V| on layer 0 and warns if it is more than rounding.
The index has to list every start state in layer 0, which the public graph
satisfies.

## Survival

```bash
zxcl survival-direct GRAPH LAYER0_VALUES OUT_DIR LOOPS
```

writes `survive1.f64.bin`, `survive2.f64.bin` and so on: for every start state the
probability to complete the next 1, 2, ... perfect clears with the best play. The values
have to be a solution without discount. One loop takes one f64 sweep.

If S(n) is the survival of n loops, S(n + 1) is its mean at the end of the first loop, which
is (T(V + e S(n)) - T(V)) / e for a small e. The expected number of clears is the sum of
all S(n), so they add up to V. On a closed part of the public graph the sum differs from V by
at most 8e-7.

## Other rule sets

The solver takes the number of fields from the file, so it also reads the graphs
for other kick tables. Their layout is the same as that of graph.bin. The SRS-X
graph has more than 2^24 fields and therefore stores targets in four bytes instead
of three, which is detected.

```bash
GRAPH_BIN=graph_nokick.bin DIRECT_DIR=data/direct_nokick ./scripts/solve_mdp.sh direct
```

Tested on the 4-CPU VM described below:

| Graph | Fields | Sweeps | Time | RAM | Mean V | Bound on the distance to V* |
|---|---:|---:|---:|---:|---:|---:|
| graph_nokick.bin | 8,407,415 | 11 | 33 min | 5.5 GB | 72.397995 | 6.2e-8 |
| graph_no180.bin | 14,213,016 | 8 | 41 min | 9.3 GB | 3978.848785 | 1.5e-5 |
| graph_srsplus.bin | 15,243,001 | 8 | 49 min | 11.4 GB | 4302.805058 | 2.0e-6 |
| graph_srsx.bin | 20,114,545 | 11 | about 2.5 h | 10.5 GB | 13612.091570 | 8.9e-7 |

The last three started from the solution of the public graph. SRS-X ran with
ZXCL_DIRECT_CACHE=0 and next to other jobs. Every state is worth at least as much without
180-degree turns as without kicks, and at least as much in the public graph as without
180-degree turns.

Only `solve-direct`, `sweep-direct` and `survival-direct` support these graphs. The index builders and
the export of all layers are compiled for the 15,185,706 fields of graph.bin and
for targets of three bytes.

## Why no layers are needed

**Merged fields.** Two fields of a layer have the same values in every queue
state if each piece leads to the same set of values. `src/direct/fields.rs`
merges them from layer 9 upwards. The public graph keeps 1.57 million of 2.55
million fields in layer 4, 1.68 of 6.81 million in layer 5 and 7 of 100 in
layer 9.

**Option structures.** With at most five placements left, all pieces that will
still be placed are visible before the next reveal. The value of a field then only
depends on which pieces can be left in hold, and on the order in which this has
to be decided between the reveals. One placement before the end this is a set of
pieces. One step up it is a set of such sets, and so on. Members that are dominated
by another one never change a maximum and are dropped. This is exact in floating
point too, because every operation is monotone. The public graph has 7, 31, 254,
4451 and about 225,000 different structures in layers 9 to 5. The log counts a few
more, because it includes sets that only occur while children are joined. The
values of all structures for all queues follow from the layer-0 vector in less than
a second.

**Windows.** A group of layer k with the tail pieces s1 to s4 needs groups of
layer k+1 with the tail s2, s3, s4 and a reveal. Layers 5, 4 and 3 are therefore
computed for two fixed tail pieces at a time, added to layer 2 and discarded.
There are 49 such windows.

**One bag size at a time.** Every placement reveals one piece. If the bag has b
pieces at the start of a section, its size is known at each layer. With three or
more pieces left, the bag even follows from the visible queue. The values that
differ in one queue piece form a vector, and all layers use the same vector
operations (`src/direct/sweep.rs`). AVX2 code is chosen at run time and gives
the same bits as the portable code.

**Wanted groups.** Which queues are possible at a field depends on the multiset
of pieces that were placed. This is tracked for layers 0 to 5, and other groups
are skipped.

## Iteration

A four-line clear takes ten pieces and a two-line clear five, so a section maps
bag size b to (b + 4) mod 7 or (b + 2) mod 7. Value iteration on all states has
seven eigenvalues close to modulus one and is very slow. The solver goes through
the bag sizes in the order 1 4 7 3 6 2 5 and uses new values at once. One slow
mode remains, the common scale of 1 + V. It is removed by a least squares fit to
the last sweeps (`src/direct/solve.rs`). Sweeps use f32 until the change is below 1
and f64 afterwards, because f32 rounding is about 0.001 for values of 4,000.

The run stops when no value that was read has changed by more than 1e-8. This
bounds |T(V) - V|. Because a sweep is monotone and scales with 1 + V, the distance to V*
is at most this bound times 1 + max V, about 4e-5 for the public graph. The last
line of the output reports both numbers.

## Measurements

The public graph was solved from the constant 1000 on a cloud VM with 4 virtual
CPUs (2.1 GHz Xeon) and 16 GB of RAM:

| Quantity | Value |
|---|---:|
| Sweeps | 9 |
| Wall time, with other jobs on the same machine | 65 min |
| CPU time | 11,740 s |
| Bound on \|T(V) - V\| | 8.2e-9 |
| Bound on the distance to V* | 3.6e-5 |
| Mean of V | 4338.678011 |
| Largest difference to the published f64 values | 7.5e-4 |

The published f64 values are 5e-4 to 7.5e-4 lower in every state. This solution, rounded
to f32, is the bundled `precomputed/vstar_layer0.f32.bin`. The file that was there before
was 0.10 to 0.16 lower. That fits f32 rounding in the older sweeps, where a bias of r per
section shifts V by about 4,300 r. It was not traced further.

A second run from the f64 solution on the idle machine ended after one f64 sweep of
400 s. Its result differs by at most 1.8e-9. The peak was 11.0 GB of RAM with the
tables kept.

One f32 sweep is bit-identical to the per-state kernels and to independent brute
force programs on five closed parts of the public graph with up to 102,444 fields and on
28 random graphs. On the smallest part the solution and all policies equal those of
policy iteration with GMRES. `scripts/test_direct.py` repeats the comparison on a
synthetic graph.
