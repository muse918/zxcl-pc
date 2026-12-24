#!/usr/bin/env python3
"""Compare the direct solver with the indexed per-state kernels on a synthetic graph.

Run after cargo build --release --bin zxcl. One sweep has to give the same bytes
for several inputs and discounts, and the solution has to be a fixed point of the
indexed sweep.
"""
from array import array
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

from test_afterstate import BIN, EMPTY, Q, V, fixture, write_layer

GAMMAS = ("1", "0.83")


def floats(path, kind="f"):
    return array(kind, path.read_bytes())


def main(root):
    graph, _ = fixture(root)
    clean = ("ZXCL_", "FULL_MDP_", "PI_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(clean)}
    env.update(RAYON_NUM_THREADS="2", ZXCL_BUILD_MIB="1024", FULL_MDP_RAM_NEXT_LAYER="1")

    def run(*args, **settings):
        cfg = dict(env, **settings)
        result = subprocess.run([BIN, *args], env=cfg, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        return result.stdout

    pruned = root / "built"
    run("build-fast", graph, root / "backward", pruned, "all")
    # The indexed solver wants every start state. Those that cannot win get 0.
    every = b"".join(q.to_bytes(3, "little") for q in range(Q))
    write_layer(pruned / "layer0q_pruned", [(EMPTY, every)])

    def indexed(tag, values, gamma):
        out = root / f"indexed-{tag}-{gamma}"
        run("emit-full-mdp-layers-from-l0", graph, pruned, values, out, gamma, "1", out / "policy")
        return out / "layer0.values.f32.bin"

    rng = random.Random(5)
    mixed = root / "mixed.bin"
    mixed.write_bytes(array("f", (rng.choice((0, 1e-3, 1, 5000)) * rng.random() for _ in range(Q))))
    inputs = {"vstar": V, "mixed": mixed}

    def sweep(tag, gamma):
        want = indexed(tag, inputs[tag], gamma).read_bytes()
        assert any(want)
        for keep, threads in (("0", "1"), ("1", "3")):
            out = root / f"direct-{tag}-{gamma}-{keep}.bin"
            run("sweep-direct", graph, inputs[tag], out, gamma, ZXCL_DIRECT_CACHE=keep, RAYON_NUM_THREADS=threads)
            assert out.read_bytes() == want, (tag, gamma, keep)

    # Without a discount the values of this graph are infinite.
    def solve(gamma):
        out = root / f"solution-{gamma}"
        print(run("solve-direct", graph, out, gamma, "7").strip(), flush=True)
        exact, single = floats(out / "layer0.values.f64.bin", "d"), out / "layer0.values.f32.bin"
        assert floats(single) == array("f", exact) and not (out / "last_sweep.f64.bin").exists()
        image = floats(indexed("solution", single, gamma))
        worst = max(abs(a - b) for a, b in zip(image, exact))
        assert worst <= 1e-6 * max(1, max(exact)), (gamma, worst)
        # A restart from the solution has nothing left to do.
        again = root / f"again-{gamma}"
        run("solve-direct", graph, again, gamma, out / "layer0.values.f64.bin")
        other = floats(again / "layer0.values.f64.bin", "d")
        assert max(abs(a - b) for a, b in zip(other, exact)) <= 1e-6 * max(1, max(exact))

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(sweep, tag, gamma) for tag in inputs for gamma in GAMMAS]
        jobs.append(pool.submit(solve, "0.83"))
        for job in jobs:
            job.result()
    print("direct and indexed solver agree")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="zxcl-direct-") as tmp:
        main(Path(tmp))
