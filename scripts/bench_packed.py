#!/usr/bin/env python3
"""Benchmark one forward step on matching raw and packed input. Needs a prebuilt Bk."""
import argparse
import filecmp
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ZXCL_DATA_DIR", ROOT / "data"))
BIN = os.environ.get("SOLVER_BIN", ROOT / "target/release/zxcl")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("layer", type=int, choices=range(1, 10))
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    if args.runs < 1:
        ap.error("choose at least one run")
    k = args.layer
    graph = os.environ.get("GRAPH_BIN", DATA / "graph.bin")
    back = os.environ.get("FAST_BACKWARD_DIR", DATA / "backward_fast_v1")
    raw = os.environ.get("PRUNED_DIR", DATA / "forward_pruned")
    packed = os.environ.get("PACKED_DIR", DATA / "forward_packed_v1")
    scratch = Path(os.environ.get("ZXCL_SCRATCH_DIR", ROOT / "work"))
    scratch.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ)
    env.setdefault("RAYON_NUM_THREADS", "7")
    env.setdefault("ZXCL_BUILD_MIB", "128")
    env.pop("ZXCL_BACKWARD_STOP", None)
    formats = ("raw", "packed", "cache")
    times = {fmt: [] for fmt in formats}
    walls = {fmt: [] for fmt in formats}
    paths = {}
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        for r in range(args.runs):
            for i in range(3):
                fmt = formats[(i + r) % 3]
                trial = Path(tmp) / f"{fmt}-{r}"
                plain = fmt == "raw"
                cfg = dict(env, ZXCL_PACKED=str(int(not plain)),
                           ZXCL_STEP_FROM=str(raw if plain else packed),
                           ZXCL_SOURCE_MIB=env.get("ZXCL_SOURCE_MIB", "128") if fmt == "cache" else "0")
                start = time.monotonic()
                result = subprocess.run(
                    [os.environ.get("BASELINE_BIN", BIN) if plain else BIN,
                     "build-fast", graph, back, trial, f"step-{k}"],
                    env=cfg, capture_output=True, text=True)
                wall = time.monotonic() - start
                if result.returncode:
                    raise RuntimeError(result.stderr)
                line = next(s for s in result.stderr.splitlines()
                            if s.startswith(f"forward F{k} fields="))
                times[fmt].append(float(re.search(r"elapsed_s=([0-9.]+)", line)[1]))
                walls[fmt].append(wall)
                print(fmt, f"wall={wall:.3f}", line, flush=True)
                paths[fmt] = trial
        restored = Path(tmp) / "restored"
        subprocess.run([BIN, "unpack-pruned", paths["cache"], restored, str(k)],
                       env=env, check=True)
        for src, dst, suffix in ((restored, paths["raw"], "chains.u24"),
                                 (restored, paths["raw"], "field_index"),
                                 (paths["cache"], paths["packed"], "chains.g1"),
                                 (paths["cache"], paths["packed"], "field_index")):
            name = f"layer{k}q_pruned.{suffix}.bin"
            if not filecmp.cmp(src / name, dst / name, shallow=False):
                raise RuntimeError(f"Output mismatch for {name}")
        for fmt in formats:
            print(fmt, "median_step_s", statistics.median(times[fmt]),
                  "median_wall_s", round(statistics.median(walls[fmt]), 3))


if __name__ == "__main__":
    main()
