#!/usr/bin/env python3
"""Verify solver offsets, packed construction and cleanup on a known graph."""
import os
from pathlib import Path
import subprocess
import tempfile
from test_afterstate import ROOT, BIN, V, fixture
from test_fast_build import compare


def test(root):
    graph, raw = fixture(root)
    packed = root / "forward_packed_v1"
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("ZXCL_", "FULL_MDP_", "PI_", "PRUNED_", "PACKED_", "FAST_", "AFTERSTATE_")
    )}
    env.update(
        SOLVER_BIN=str(BIN), RAYON_NUM_THREADS="4", ZXCL_DATA_DIR=str(root),
        ZXCL_SCRATCH_DIR=str(root / "temp"), GRAPH_BIN=str(graph), ZXCL_BUILD_MIB="1",
        FULL_MDP_BLOCK_CHUNK="1", FULL_MDP_RAM_DENSE_HEAT_MIN="4",
        UNPACKED_DIR=str(root / "export"),
    )

    def run(*args, **extra):
        r = subprocess.run(args, capture_output=True, text=True, env=dict(env, **extra))
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        return r.stdout + r.stderr

    script = ROOT / "scripts/build_fast.sh"
    run(script, "pack")
    run(script, "check-packed")
    run(script, "unpack")
    compare(raw, root / "export", "layer*q_pruned.*.bin")
    print("Partial and complete groups restored exactly", flush=True)
    settings = dict(ZXCL_PACKED="1", ZXCL_AFTERSTATE="1")
    log = run(ROOT / "scripts/solve_mdp.sh", "afterstate-index", **settings)
    assert "embedded" in log and not (root / "afterstate_index_v1").exists()
    for label, source, compact in (("ref", raw, False), ("ordinary", packed, False),
                                   ("compact", packed, True)):
        opt = {"ZXCL_AFTERSTATE_INDEX": str(packed)} if compact else {}
        run(BIN, "emit-full-mdp-layers-from-l0", graph, source, V, root / label, "0.83",
            "1", root / (label + "-p"), **opt)
        if label != "ref":
            compare(root / "ref-p", root / (label + "-p"), "layer*.policy.u16.bin")
            compare(root / "ref", root / label,
                    "layer0.values.f32.bin" if compact else "layer*.values.f32.bin")
        print(label, "solver verified", flush=True)

    built = root / "built"
    run(script, "all", PRUNED_DIR=str(root / "unpacked-build"))
    back = root / "backward_fast_v1"
    existing = [(p, p.stat().st_mtime_ns) for p in back.rglob("*.bin")]
    run(script, "packed", PACKED_DIR=str(built))
    run(script, "lean", PACKED_DIR=str(root / "lean"))
    assert not list((root / "temp").glob("zxcl-run-*"))
    assert existing and all(p.stat().st_mtime_ns == t for p, t in existing)
    compare(built, root / "lean", "layer*q_pruned.*.bin")
    run(script, "unpack", PACKED_DIR=str(built), UNPACKED_DIR=str(root / "built-raw"))
    compare(root / "unpacked-build", root / "built-raw", "layer*q_pruned.*.bin")
    assert "already present" in run(script, "lean", PACKED_DIR=str(root / "lean"))
    print("All layers, restart and private scratch cleanup verified", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="zxcl-pack-") as d:
        test(Path(d))
