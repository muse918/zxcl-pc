#!/usr/bin/env python3
"""Compare the production fast and legacy builders on the same ten-layer fixture."""
from pathlib import Path
import filecmp
import os
import subprocess
import tempfile
import time

from test_afterstate import ROOT, BIN, fixture


def compare(ref, result, pattern):
    expected = sorted(p.name for p in ref.glob(pattern))
    assert expected and expected == sorted(p.name for p in result.glob(pattern))
    for name in expected:
        if not filecmp.cmp(ref / name, result / name, shallow=False):
            raise AssertionError(name)


def test(data):
    graph, _ = fixture(data)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FWD_", "ZXCL_"))}
    env.update(
        SOLVER_BIN=str(BIN), ZXCL_DATA_DIR=str(data), ZXCL_SCRATCH_DIR=str(data / "work"),
        BACKWARD_DIR=str(data / "backward"), FAST_BACKWARD_DIR=str(data / "compact"),
        QGRAPH_PREFIX=str(data / "qgraph/qchain"), RGRAPH_BIN=str(data / "rgraph.bin"),
        GRAPH_BIN=str(graph), FAST_EXPORT_DIR=str(data / "expanded"),
        RAYON_NUM_THREADS="5", PRUNE_SHARDS="16", ZXCL_BUILD_MIB="1",
    )

    def run(script, stage, destination="fast", fail=False):
        start = time.monotonic()
        p = subprocess.run(
            [ROOT / "scripts" / script, stage],
            env=dict(env, PRUNED_DIR=str(data / destination)),
            capture_output=True, text=True,
        )
        if fail:
            assert p.returncode and "graph or build mode changed" in p.stderr, p.stderr
        elif p.returncode:
            raise RuntimeError(p.stdout + p.stderr)
        print(f"{script} {stage} {time.monotonic() - start:.3f}s", flush=True)
        return p.stderr

    run("build_mdp.sh", "all", "reference")
    run("build_fast.sh", "all")
    run("build_fast.sh", "check")
    run("build_fast.sh", "prune-original", "from-original")
    for mode in ("fast", "from-original"):
        compare(data / "reference", data / mode, "layer*q_pruned.*.bin")
    assert run("build_fast.sh", "all").count("reusing ") == 20
    run("build_fast.sh", "expand-9")
    compare(data / "backward", data / "expanded", "layer9q.*.bin")
    # Change a hash byte while retaining a parseable graph.
    with graph.open("r+b") as src:
        src.seek(12)
        src.write(b"\x01")
    run("build_fast.sh", "all", fail=True)
    print("All 20 pruned files matched for each builder. Restart checks passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="zxcl-fast-") as tmp:
        test(Path(tmp))
