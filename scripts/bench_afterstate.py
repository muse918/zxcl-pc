#!/usr/bin/env python3
"""Compare compact and reference f32 sweeps on the synthetic test fixture."""
import os
from pathlib import Path
import re
import statistics
import subprocess
from tempfile import TemporaryDirectory
import time

from test_afterstate import BIN, V, fixture


def main(root):
    graph, pruned = fixture(root)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ZXCL_", "FULL_MDP_", "PI_"))
    }
    env.update(
        RAYON_NUM_THREADS="3",
        FULL_MDP_BLOCK_CHUNK="1",
        FULL_MDP_RAM_DENSE_HEAT_MIN="4",
        FULL_MDP_RAM_NEXT_LAYER="1",
    )

    def run(*args, compact=False):
        cfg = env.copy()
        if compact:
            cfg["ZXCL_AFTERSTATE_INDEX"] = str(root / "index")
        start = time.monotonic()
        result = subprocess.run([BIN, *args], env=cfg, capture_output=True, text=True)
        wall = time.monotonic() - start
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        layers = re.findall(r"layer=\d+ done .*?elapsed=([\d.]+)s", result.stderr)
        return wall, [float(x) for x in layers]

    print(
        "Index build seconds",
        run("afterstate-index", pruned, root / "index")[0],
        flush=True,
    )
    samples = [[], []]
    for i in range(4):
        for j in (i % 2, 1 - i % 2):
            wall, layers = run(
                "emit-full-mdp-layers-from-l0",
                graph,
                pruned,
                V,
                root / str(j),
                "1",
                "1",
                root / f"pol{j}",
                compact=bool(j),
            )
            assert len(layers) == 10
            samples[j].append((wall, sum(layers)))
            print(
                f"round={i} compact={j} wall={wall:.4f}s layers={sum(layers):.4f}s",
                flush=True,
            )
        assert (root / "0/layer0.values.f32.bin").read_bytes() == (
            root / "1/layer0.values.f32.bin"
        ).read_bytes()
        for k in range(10):
            name = f"layer{k}.policy.u16.bin"
            assert (root / "pol0" / name).read_bytes() == (
                root / "pol1" / name
            ).read_bytes()
    for index, name in enumerate(("wall", "layers")):
        a, b = [statistics.median(x[index] for x in seq) for seq in samples]
        print(f"{name} median reference={a:.4f}s compact={b:.4f}s saved={1-b/a:.2%}")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="zxcl-bench-") as d:
        main(Path(d))
