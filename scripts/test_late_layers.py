#!/usr/bin/env python3
"""Compare the greedy kernels on a small random graph with complete layers.

Run after cargo build --release --bin zxcl. The graph has the real field count but only
a few fields with edges. Its layers come from the packed builder, so that the kernel for
layers 5 to 8 applies. Values and policies must match the per-state reference byte for
byte, with and without AVX-512, with next-layer values in RAM and on disk.
"""
from itertools import product
import os
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

from test_afterstate import BIN, EMPTY, ROOT, V

FIELDS = 4  # per layer


def graph_with_layers(path, seed):
    """Fields of layer k have 4k cells and random edges to layer k + 1."""
    rng = random.Random(seed)

    def cells(k):
        return sum(1 << bit for bit in rng.sample(range(40), 4 * k))

    ids = {k: [1 + FIELDS * (k - 1) + i for i in range(FIELDS)] for k in range(1, 10)}

    def edges(k, p):
        if k == 9:
            return [EMPTY] * rng.choice((0, 1, 1, 2))
        targets = [t for t in ids[k + 1] if rng.random() < 0.45]
        if k == 4 and rng.random() < 0.3:
            targets.append(0)
        rng.shuffle(targets)
        # The same target can be reached in several ways.
        return targets + targets[:1] * (rng.random() < 0.2)

    with path.open("wb") as out:

        def field(key, targets):
            out.write(key.to_bytes(5, "big"))
            for t in targets:
                out.write(bytes([len(t)]) + b"".join(x.to_bytes(3, "little") for x in t))

        field(0xFFFFF, [[]] * 7)  # two-line terminal
        for k in range(1, 10):
            for _ in range(FIELDS):
                field(cells(k), [edges(k, p) for p in range(7)])
        out.seek(12 * (EMPTY - 1 - 9 * FIELDS), 1)
        field(0, [rng.sample(ids[1], 2) for _ in range(7)])


def main(root):
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ZXCL_", "FULL_MDP_", "PI_", "FAST_", "PACKED_", "PRUNED_"))
    }
    clean.setdefault("RAYON_NUM_THREADS", "3")

    def run(*args, **settings):
        env = dict(clean, FULL_MDP_BLOCK_CHUNK="2", **settings)
        r = subprocess.run(list(map(str, args)), env=env, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{args}\n{r.stdout}{r.stderr}")
        return r.stderr

    for seed in (1, 2):
        data = root / str(seed)
        data.mkdir()
        graph, layers = data / "graph.bin", data / "packed"
        graph_with_layers(graph, seed)
        run(
            *(ROOT / "scripts/build_fast.sh", "lean"),
            SOLVER_BIN=str(BIN),
            GRAPH_BIN=str(graph),
            PACKED_DIR=str(layers),
            ZXCL_DATA_DIR=str(data),
            ZXCL_SCRATCH_DIR=str(data / "scratch"),
            ZXCL_BUILD_MIB="64",
        )

        def emit(gamma, **settings):
            tag = "-".join([gamma, *settings.values()])
            out, policy = data / f"{tag}-v", data / f"{tag}-p"
            log = run(
                *(BIN, "emit-full-mdp-layers-from-l0", graph, layers, V, out),
                *(gamma, 1, policy),
                ZXCL_AFTERSTATE_INDEX=str(layers),
                **settings,
            )
            files = {f.name: f.read_bytes() for d in (out, policy) for f in d.iterdir()}
            assert len(files) == 20
            return log, files

        for gamma in ("1", "0.83"):
            _, want = emit(gamma, ZXCL_FIELD_SWEEP="0")
            for late, ram, wide in product("10", repeat=3):
                log, got = emit(
                    gamma,
                    ZXCL_LATE=late,
                    FULL_MDP_RAM_NEXT_LAYER=ram,
                    ZXCL_AVX512=wide,
                )
                used = "layers from structures=[5, 6, 7, 8]" in log
                assert used == (late == "1"), log
                for name, data_ in want.items():
                    assert got[name] == data_, (seed, gamma, late, ram, wide, name)
            states = sum(len(v) // 2 for k, v in want.items() if "policy" in k)
            print(f"graph {seed} gamma {gamma}: {states} states match", flush=True)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="zxcl-late-") as tmp:
        main(Path(tmp))
