#!/usr/bin/env python3
"""Exercise the production CLI on a synthetic, partially pruned 10-layer graph.

Run after cargo build --release --bin zxcl. This creates an ephemeral sparse
graph with the real field count and a small number of nonempty fields.
"""
import os
from pathlib import Path
import struct
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("SOLVER_BIN", ROOT / "target/release/zxcl")).resolve()
Q = 817740
EMPTY = 15185705
V = ROOT / "precomputed/vstar_layer0.f32.bin"


def write_layer(prefix, blocks):
    """Write sorted (field, u24 qids) blocks as a field index and its chains."""
    offset = 0
    with prefix.with_suffix(".field_index.bin").open("wb") as index, prefix.with_suffix(
        ".chains.u24.bin"
    ).open("wb") as ids:
        states = sum(len(b) // 3 for _, b in blocks)
        index.write(struct.pack("<8sIIQ", b"FCHNIDX1", 1, len(blocks), states))
        for fid, block in blocks:
            n = len(block) // 3
            index.write(struct.pack("<IIQ", fid, n, offset))
            ids.write(block)
            offset += n


def fixture(root):
    graph = root / "graph.bin"
    with graph.open("wb") as out:

        def field(key, targets):
            out.write(key.to_bytes(5, "big"))
            for p in range(7):
                edges = targets(p)
                out.write(bytes([len(edges)]))
                for edge in edges:
                    out.write(edge.to_bytes(3, "little"))

        # Two-line terminal. Its own edge does not make it an ordinary field.
        field(0xFFFFF, lambda p: [12] if p == 0 else [])
        for k in range(1, 10):
            for i in range(2):

                def edges(p):
                    if k == 9:
                        return [EMPTY] if p % 3 != i else []
                    # With pieces 0 to 2 only the two-line clear can win.
                    if k == 4 and p < 3:
                        return [0] if p < 2 else []
                    if k == 4 and p % 3 == i:
                        return [0, 2 * k + 1, 2 * k + 2]
                    return [2 * k + 1, 2 * k + 2] if (p + i) % 4 else [2 * k + 2]

                field(100 * k + i, edges)
        out.seek(12 * (EMPTY - 19), 1)
        field(0, lambda p: [1, 2])

    pruned = root / "forward_pruned"
    pruned.mkdir()
    qids = b"".join(q.to_bytes(3, "little") for q in range(Q))
    partial = [
        b"".join(q.to_bytes(3, "little") for q in range(i, Q, 3 + i)) for i in (0, 1)
    ]
    for k in range(10):
        blocks = (
            [(EMPTY, qids)]
            if k == 0
            else [(2 * k - 1, partial[0]), (2 * k, partial[1])]
        )
        write_layer(pruned / f"layer{k}q_pruned", blocks)
    return graph, pruned


def main(root):
    graph, pruned = fixture(root)
    compact = root / "idx"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ZXCL_", "FULL_MDP_", "PI_"))
    }
    env.update(
        RAYON_NUM_THREADS="3", FULL_MDP_BLOCK_CHUNK="1", FULL_MDP_RAM_DENSE_HEAT_MIN="4"
    )

    def run(*args, mode=False, **settings):
        cfg = dict(env, **settings)
        if mode:
            cfg["ZXCL_AFTERSTATE_INDEX"] = str(compact)
        start = time.monotonic()
        result = subprocess.run([BIN, *args], env=cfg, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        print(f"{args[0]} compact={mode} {time.monotonic()-start:.2f}s", flush=True)
        return result.stdout, result.stderr

    stats = run("afterstate-stats", pruned)[0]
    assert stats == run("afterstate-index", pruned, compact)[0]
    print(stats, flush=True)

    def emit(tag, gamma, mode, ram):
        out, policy = root / tag, root / (tag + "-policy")
        run(
            "emit-full-mdp-layers-from-l0",
            graph,
            pruned,
            V,
            out,
            gamma,
            "1",
            policy,
            mode=mode,
            FULL_MDP_RAM_NEXT_LAYER=ram,
        )
        return (out / "layer0.values.f32.bin").read_bytes(), policy

    for gamma, ram in [("1", "1"), ("0.83", "0")]:
        base, policy = emit("base", gamma, False, ram)
        trial, policy2 = emit("trial", gamma, True, ram)
        assert base == trial and any(base)
        for k in range(10):
            path = f"layer{k}.policy.u16.bin"
            assert (policy / path).read_bytes() == (policy2 / path).read_bytes(), k
        for spill in ["0", "1"] if ram == "1" else ["0"]:
            target = root / "fixed.bin"
            run(
                "apply-fixed-policy-boundary",
                graph,
                pruned,
                policy2,
                V,
                target,
                root / "temp",
                gamma,
                "1",
                mode=True,
                FULL_MDP_RAM_NEXT_LAYER=ram,
                FULL_MDP_MMAP_SPILL=spill,
            )
            assert target.read_bytes() == base, (gamma, ram, spill)
        seed = root / ("seed-" + gamma)
        run(
            "solve-full-mdp-l0-f32",
            graph,
            pruned,
            seed,
            gamma,
            "1",
            "1",
            f"l0:{V}",
            "-1",
            "-1",
            mode=True,
            FULL_MDP_RAM_NEXT_LAYER=ram,
            FULL_MDP_WORK_DIR=str(root / "rolling"),
        )
        assert (seed / "layer0.values.f32.bin").read_bytes() == base
        print(
            f"gamma={gamma} layer 0, rolling seed and all policies match byte-for-byte",
            flush=True,
        )
        if gamma == "1":
            # Use a custom boundary path as required for a synthetic graph.
            custom = root / "test-boundary.bin"
            shutil.copyfile(V, custom)
            cfg = dict(
                env,
                SOLVER_BIN=str(BIN),
                ZXCL_DATA_DIR=str(root),
                ZXCL_SCRATCH_DIR=str(root / "work"),
                VSTAR_LAYER0=str(custom),
                ZXCL_AFTERSTATE="1",
                GRAPH_BIN=str(graph),
                PRUNED_DIR=str(pruned),
                RESULTS_DIR=str(root / "results"),
                AFTERSTATE_INDEX_DIR=str(root / "afterstate_index_v1"),
                MDP_GAMMA="1",
                CACHE_GIB="1",
            )
            result = subprocess.run(
                ["bash", ROOT / "scripts/solve_mdp.sh", "from-vstar"],
                env=cfg,
                capture_output=True,
                text=True,
            )
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            dest = root / "results/afterstate"
            assert (
                dest / "vstar_full/layer0.values.f32.bin"
            ).read_bytes() == V.read_bytes()
            for k in range(10):
                path = f"layer{k}.policy.u16.bin"
                assert (dest / "policy_final" / path).read_bytes() == (
                    policy / path
                ).read_bytes()
            sizes = (root / "afterstate_index_v1/sizes.txt").read_text()
            assert sizes == stats
            size = sum(x.stat().st_size for x in (dest / "vstar_full").glob("*.bin"))
            assert f"afterstate_values_bytes={size} " in sizes
            print(
                "from-vstar, measured value sizes and preserved boundary match",
                flush=True,
            )

    for reduced in ("0", "1"):
        output = root / ("pi" + reduced + ".bin")
        _, log = run(
            "pi-policy-eval-gmres",
            graph,
            pruned,
            policy2,
            "zero",
            output,
            root / "gmres",
            "0.83",
            "12",
            "1e-6",
            "1",
            mode=True,
            ZXCL_REDUCED_GMRES=reduced,
        )
        assert output.stat().st_size == 4 * Q
        assert ("n=205170 " if reduced == "1" else "n=817740 ") in log
        print(log.splitlines()[-1], flush=True)

    def values(path):
        return (x[0] for x in struct.iter_unpack("<f", path.read_bytes()))

    error = max(
        abs(a - b) for a, b in zip(values(root / "pi0.bin"), values(root / "pi1.bin"))
    )
    assert error < 1e-4, error
    print("full vs reduced GMRES max difference", error, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="zxcl-afterstate-") as tmp:
        main(Path(tmp))
