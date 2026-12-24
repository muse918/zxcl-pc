# Field kernels and winner bits

The compact [afterstate solver](AFTERSTATE.md) uses these kernels by default.
Values and u16 policies are byte-identical to the per-state kernels.

```bash
ZXCL_PACKED=1 ZXCL_AFTERSTATE=1 ./scripts/solve_mdp.sh all
```

| Variable | Default | Effect |
|---|---:|---|
| ZXCL_FIELD_SWEEP | 1 | 0 selects the per-state reference kernels |
| ZXCL_POLICY_BITS | 1 | 0 keeps GMRES on the u16 policy files. Bits need ZXCL_PACKED=1 |

## Field kernels

The value of placing piece p depends only on (field, p, group of the first
reveal child), not on the parent chain. For every field the kernel builds

```text
best[p][group] = max over edges e of W(target(e), group)
```

by streaming each target block once. A state is then two table reads. The
per-state kernels look up a cached block and search its group list for every
(state, edge) pair. Edges are visited in graph order with a strict comparison,
the lower piece wins ties, and reveals are summed in the original order.

Group IDs of the next layer are decoded once per sweep into two bytes per value.
This is skipped when the next layer is not pinned in RAM, when mmap spill is on,
or when values plus IDs exceed the existing RAM limits. Blocks are then decoded
at each use, with the same result.

## Winner bits

GMRES applies one fixed policy many times. The u16 files cost two bytes per
state on each application. With packed layers, `solve` also writes
`layerK.policy.bits.bin` into each `policy_N` directory. Per field it holds

1. one bit per state, 0 for the lower placed piece, and
2. for each placed piece with several surviving targets, one bit per target
   entry telling whether that edge won its group.

Every list starts on a byte boundary. Members of a group are in descending qid
order, layer 0 is in qid order. The header stores the layer, field count, state
count and file size. Record sizes follow from the graph and the index, so the
bits are only usable with the exact build that produced them. The file is an
internal cache for the greedy policy. The u16 files remain the published format
and the stability certificate. If any layer has no bits, the u16 files are used.

## Measurements

Real blocks of the public dataset, 4 threads of a 2.1 GHz Xeon VM, values in
RAM and files in the page cache. Each sample holds contiguous runs of layer K
and every block of layer K+1 that they reach. Layer 7 uses the complete layer 8.
All outputs of a sample were compared byte for byte.

| Layer | Sample states | Greedy sweep, ns/state | Fixed policy, ns/state | Bits/state |
|---|---:|---:|---:|---:|
| 2 | 1,518,465 | 1650 → 104 | 264 → 36 | 8.51 |
| 3 | 1,045,314 | 735 → 81 | 295 → 29 | 3.94 |
| 4 | 1,361,193 | 674 → 119 | 392 → 36 | 4.08 |
| 5 | 8,619,822 | 648 → 68 | 320 → 20 | 3.95 |
| 6 | 10,794,504 | 431 → 54 | 338 → 17 | 2.28 |
| 7 | 86,867,918 | 288 → 41 | 293 → 15 | 1.52 |

Times are wall time multiplied by threads. Weighted by the full layer sizes this
is about 8x less compute for a greedy sweep and 14x for a GMRES application, and
about 37 GB instead of 173 GB of policy input per application. These totals are
extrapolated from the samples. No complete ten-layer solve was run, and disk
speed is not included.

To repeat the comparison on your own layers, including complete ones:

```bash
export ZXCL_AFTERSTATE_INDEX=$PACKED_DIR
target/release/zxcl bench-field-sweep $GRAPH_BIN $PACKED_DIR 7 \
  layer8.values.f32.bin layer0.values.f32.bin /mnt/nvme/bench
```

It takes the original per-state values of the next layer and fails on the first
difference. `python3 scripts/test_field_sweep.py` covers RAM, disk and mmap
paths, policies that are not greedy, signed vectors and the whole PI script on a
synthetic graph.
