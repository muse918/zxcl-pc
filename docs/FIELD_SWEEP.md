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
| ZXCL_LATE | 1 | 0 keeps the row kernel for layers 5 to 8. See below |
| ZXCL_AVX512 | auto | 0 selects the scalar loops of the row and late kernels |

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

## Row kernel

Greedy sweeps of packed layers that do not write winner bits use
`src/field_sweep/rows.rs`. This covers the final export (`from-vstar` and
`finalize`) and the value-only seed sweep. Values and policies stay
byte-identical.

Group IDs are sorted by the bag B before the reveal and then by the queue, chains
by the bag after the reveal and then by the queue. All groups of a field with the
same B form a row. For a reveal r in B the states of a row are consecutive chains,
and they read the next layer only at bag B - r, at offsets that do not depend on r.
The kernel therefore visits a field one next-layer bag at a time.

1. All target entries of this bag are offered to a table with one slot per placed
   piece, tail and pair. A slot holds a stamp, the value and the inverted policy
   code in one u64. The maximum of two entries is the better value or, on a tie,
   the earlier edge. Old entries lose by their stamp, so nothing is cleared.
2. Every row that leads to this bag reads two slots per state. The codes are
   already in file order, and visiting the bags from high to low adds the reveals
   in the reference order.

The table has 1.3 MiB of slots and is reused for every bag and field. The entries
of the next bag are prefetched. With AVX-512 (F, BW, DQ, VL, VBMI2) and BMI2 the
loops are vectorized. Other machines use scalar code with the same result. The
intrinsics need Rust 1.89 or newer.

## Layers 5 to 8 without next-layer values

With h = 10 - k <= 5 placements left, all pieces that will still be placed are visible
before the reveal. `src/field_sweep/structures.rs` reduces a field and these pieces
to a structure. At level 1 it is the set of pieces that can be left over, at level h
the set of level h - 1 structures that one placement can lead to, without dominated
members. The public graph has only 7, 31, 254 and 4451 different structures in layers
9 to 6. Their values follow from the layer-0 vector alone.

All float operations of a backup are monotone. An option that is dominated by an
earlier edge can never win the strict comparison. In the samples below one option is
left for 88% of the states in layer 5 and for 98% to 99.8% in layers 6 to 8. The edge
is then the same for every reveal, and the group value is one table read. The few
other groups compare their options per reveal (`src/field_sweep/late.rs`).

The export builds these tables at the start, which took 8.5 s with one thread and
about 1.1 GB of RAM, and reports `layers from structures=[5, 6, 7, 8]`. Layers 6 to 9
are then written but never read back or pinned. The kernel relies on layers that hold
exactly the reachable states that can complete a section. It compares 64 fields of
every layer with the index of the next one. If they differ, this layer and all before
it use the row kernel, and so do all layers if a terminal value or gamma is not
positive. This is a sample and no proof. Use `ZXCL_LATE=0` for an index that does not
come from the builders here or from the published files.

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

The export without winner bits was measured on the same samples with one thread and
AVX-512, as CPU time per state including the writes to the page cache. Each number is
the median of 15 alternating runs on a machine with other load. Layers 7 and 8 use
subsets of the fields above.

| Layer | Sample states | Field kernel | Row kernel | Late kernel | Speedup |
|---|---:|---:|---:|---:|---:|
| 2 | 1,518,465 | 46.4 | 12.2 |  | 3.8x |
| 3 | 1,045,314 | 55.1 | 10.1 |  | 5.4x |
| 4 | 1,361,193 | 74.0 | 12.8 |  | 5.8x |
| 5 | 8,619,822 | 46.3 | 8.7 | 6.1 | 7.6x |
| 6 | 10,794,504 | 43.0 | 7.7 | 3.1 | 14.0x |
| 7 | 9,120,210 | 32.8 | 5.7 | 2.4 | 13.8x |
| 8 | 63,057,804 | 21.0 | 4.0 | 2.0 | 10.4x |

Weighted by the full layer sizes these numbers add up to about 4395 s of CPU time for
the field kernel, 801 s for the row kernel alone and 622 s with the late kernel, that is
7.1x less. This is extrapolated from the samples. No complete export was run. At this
rate every thread writes about 0.5 GB/s, so the disk may become the limit. The scalar
loops were slower than the vector loops in every layer, but faster than the field
kernel.

To repeat the comparison on your own layers, including complete ones:

```bash
export ZXCL_AFTERSTATE_INDEX=$PACKED_DIR
target/release/zxcl bench-field-sweep $GRAPH_BIN $PACKED_DIR 7 \
  layer8.values.f32.bin layer0.values.f32.bin /mnt/nvme/bench
```

It takes the original per-state values of the next layer and fails on the first
difference. For layers 5 to 8 all kernels get the values that follow from the
boundary, because published files can differ from them in the last bits.
`python3 scripts/test_field_sweep.py` covers RAM, disk and mmap paths, policies that
are not greedy, signed vectors and the whole PI script on a synthetic graph.
`python3 scripts/test_late_layers.py` builds complete layers for random graphs and
compares the row and late kernels with the reference.
