#!/usr/bin/env python3
"""Compare the field kernels with the per-state reference on a synthetic graph.

Run after cargo build --release --bin zxcl. Everything must match byte for byte:
values, policies, stored-policy sweeps (including policies that are not greedy
and signed vectors), winner-bit replays, GMRES and the complete PI script.
"""
from array import array
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from test_afterstate import BIN, EMPTY, Q, ROOT, V, fixture

LAYERS = range(10)
GAMMAS = ("1", "0.83")
MODES = (
    {},
    {"FULL_MDP_RAM_NEXT_LAYER": "0"},
    {"FULL_MDP_MMAP_SPILL": "1"},
)


def edge_counts(graph):
    """Edges per (field, piece) for the nonempty fields of the fixture."""
    data = graph.read_bytes()[: 1 << 16]
    counts, pos = {}, 0
    for field in range(19):
        pos += 5
        for p in range(7):
            counts[field, p] = data[pos]
            pos += 1 + 3 * data[pos]
    for p in range(7):
        counts[EMPTY, p] = 2
    return counts


def scramble(graph, pruned, source, target):
    """A valid policy that uses different edges for states sharing a slot."""
    rng = random.Random(7)
    counts = edge_counts(graph)
    target.mkdir()
    for k in LAYERS:
        codes = array("H", (source / f"layer{k}.policy.u16.bin").read_bytes())
        index = (pruned / f"layer{k}q_pruned.field_index.bin").read_bytes()[24:]
        changed = 0
        for at in range(0, len(index), 16):
            field, n = array("I", index[at : at + 8])
            start = int.from_bytes(index[at + 8 : at + 16], "little")
            for i in range(start, start + n):
                if codes[i] == 0xFFFF:
                    continue
                if rng.random() < 0.02:
                    codes[i] = 0xFFFF
                    continue
                piece = codes[i] >> 8
                code = piece << 8 | rng.randrange(counts[field, piece])
                changed += code != codes[i]
                codes[i] = code
        assert changed or k == 9
        (target / f"layer{k}.policy.u16.bin").write_bytes(codes.tobytes())


class Case:
    """One temporary graph. Methods write to directories named after their case."""

    def __init__(self, root):
        self.root = root
        self.graph, self.pruned = fixture(root)
        packed, index = root / "packed", root / "index"
        self.run(BIN, "pack-pruned", self.pruned, packed)
        self.run(BIN, "afterstate-index", self.pruned, index)
        self.formats = {"u24": (self.pruned, index), "g1": (packed, packed)}
        self.signed = root / "signed.bin"
        rng = random.Random(1)
        self.signed.write_bytes(
            array("f", (rng.uniform(-9, 9) for _ in range(Q))).tobytes()
        )

    def run(self, *args, **settings):
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("ZXCL_", "FULL_MDP_", "PI_"))
        }
        env.update(RAYON_NUM_THREADS="2", FULL_MDP_BLOCK_CHUNK="1", **settings)
        result = subprocess.run(
            list(map(str, args)), env=env, capture_output=True, text=True
        )
        if result.returncode:
            raise RuntimeError(f"{args}\n{result.stdout}{result.stderr}")
        return result.stderr

    def emit(self, gamma, fmt, kernel, ram, bits="1"):
        layers, ids = self.formats[fmt]
        tag = f"emit-{gamma}-{fmt}-{kernel}-{ram}-{bits}"
        out, policy = self.root / f"{tag}-v", self.root / f"{tag}-p"
        log = self.run(
            *(BIN, "emit-full-mdp-layers-from-l0", self.graph, layers, V, out),
            *(gamma, 1, policy),
            ZXCL_AFTERSTATE_INDEX=str(ids),
            ZXCL_FIELD_SWEEP=kernel,
            FULL_MDP_RAM_NEXT_LAYER=ram,
            ZXCL_POLICY_BITS=bits,
        )
        assert ("kernel: field" in log) == (kernel == "1")
        # Keep the bits apart, so the remaining files compare one to one.
        kept = self.root / f"{tag}-bits"
        kept.mkdir()
        for f in policy.glob("*.bits.bin"):
            f.rename(kept / f.name)
        expected = 10 if (fmt, kernel, bits) == ("g1", "1", "1") else 0
        assert len(list(kept.iterdir())) == expected
        return out, policy, kept

    def seed(self, gamma, kernel, ram):
        # A used output directory would continue from its last vector.
        out = self.root / f"seed-{gamma}-{kernel}-{ram}"
        layers, ids = self.formats["g1"]
        self.run(
            *(BIN, "solve-full-mdp-l0-f32", self.graph, layers, out, gamma, 1, 1),
            *(f"l0:{V}", -1, -1),
            ZXCL_AFTERSTATE_INDEX=str(ids),
            ZXCL_FIELD_SWEEP=kernel,
            FULL_MDP_RAM_NEXT_LAYER=ram,
            FULL_MDP_WORK_DIR=f"{out}-rolling",
        )
        return (out / "layer0.values.f32.bin").read_bytes()

    def fixed(self, gamma, actions, fmt, kernel, **settings):
        layers, ids = self.formats[fmt]
        with TemporaryDirectory(dir=self.root, prefix="fixed-") as tmp:
            out = Path(tmp) / "out.bin"
            log = self.run(
                *(BIN, "apply-fixed-policy-boundary", self.graph, layers, actions),
                *(self.signed, out, Path(tmp) / "scratch", gamma, 1),
                ZXCL_AFTERSTATE_INDEX=str(ids),
                ZXCL_FIELD_SWEEP=kernel,
                **settings,
            )
            return out.read_bytes(), "policy=bits" in log

    def script(self, bits):
        """The whole PI script, evaluating u16 policies or winner bits."""
        work = self.root / f"pi{bits}"
        log = self.run(
            *("bash", ROOT / "scripts/solve_mdp.sh", "all"),
            SOLVER_BIN=str(BIN),
            GRAPH_BIN=str(self.graph),
            PACKED_DIR=str(self.formats["g1"][0]),
            ZXCL_DATA_DIR=str(work),
            ZXCL_SCRATCH_DIR=str(work / "scratch"),
            ZXCL_PACKED="1",
            ZXCL_AFTERSTATE="1",
            ZXCL_POLICY_BITS=bits,
            MDP_GAMMA="0.83",
            CACHE_GIB="1",
            SEED_CACHE_GIB="1",
            ONE_LOOP_CACHE_GIB="1",
            GMRES_MAX_ITERS="30",
        )
        assert ("policy=bits" in log) == (bits == "1")
        return work / "results/afterstate"


def compare(name, reference, trial):
    files = sorted(p.name for p in reference.iterdir() if p.is_file())
    assert files and files == sorted(p.name for p in trial.iterdir() if p.is_file())
    for f in files:
        assert (reference / f).read_bytes() == (trial / f).read_bytes(), (name, f)


def main(root):
    case = Case(root)
    with ThreadPoolExecutor(max(2, min(6, (os.cpu_count() or 2)))) as pool:
        scripts = [pool.submit(case.script, bits) for bits in "01"]
        references = {
            gamma: pool.submit(case.emit, gamma, "u24", "0", "1") for gamma in GAMMAS
        }
        emits = {
            key: pool.submit(case.emit, key[0], key[1], "1", key[2])
            for key in product(GAMMAS, case.formats, "10")
        }
        # Without winner bits packed layers use the row kernel.
        rows = {
            key: pool.submit(case.emit, key[0], "g1", "1", key[1], "0")
            for key in product(GAMMAS, "10")
        }
        seeds = {
            gamma: [
                pool.submit(case.seed, gamma, *key) for key in ("01", "11", "10")
            ]
            for gamma in GAMMAS
        }
        for (gamma, *key), trial in emits.items():
            for want, got in zip(references[gamma].result()[:2], trial.result()):
                compare((gamma, key), want, got)
            if key[0] == "g1":
                compare((gamma, key), emits[gamma, "g1", "1"].result()[2], trial.result()[2])
        for (gamma, ram), trial in rows.items():
            for want, got in zip(references[gamma].result()[:2], trial.result()):
                compare((gamma, "rows", ram), want, got)
        for gamma, runs in seeds.items():
            assert len({r.result() for r in runs}) == 1, gamma
        print("greedy sweeps match", flush=True)

        checks = []
        for gamma in GAMMAS:
            greedy = references[gamma].result()[1]
            odd = root / f"odd{gamma}"
            scramble(case.graph, case.pruned, greedy, odd)
            for actions in (greedy, odd):
                want = pool.submit(case.fixed, gamma, actions, "u24", "0")
                for fmt, mode in product(case.formats, MODES):
                    got = pool.submit(case.fixed, gamma, actions, fmt, "1", **mode)
                    checks.append(((gamma, actions.name, fmt, mode), want, got, False))
            # Bits alone are enough. An unfinished or foreign file is an error.
            bits = emits[gamma, "g1", "1"].result()[2]
            want = pool.submit(case.fixed, gamma, greedy, "u24", "0")
            for mode in MODES:
                got = pool.submit(case.fixed, gamma, bits, "g1", "1", **mode)
                checks.append(((gamma, "bits", mode), want, got, True))
        for name, want, got, bits in checks:
            want, got = want.result()[0], got.result()
            assert any(want) and got == (want, bits), name
        broken = root / "broken"
        shutil.copytree(bits_dir := emits["1", "g1", "1"].result()[2], broken)
        shutil.copyfile(bits_dir / "layer6.policy.bits.bin", broken / "layer7.policy.bits.bin")
        try:
            case.fixed("1", broken, "g1", "1")
        except RuntimeError as e:
            assert "incomplete or belongs to another index" in str(e)
        else:
            raise AssertionError("accepted bits of another layer")
        print("stored policies and winner bits match", flush=True)

        reference, trial = (s.result() for s in scripts)
        for sub in ("vstar_full", "policy_final"):
            compare(sub, reference / sub, trial / sub)
        print("policy iteration matches with u16 policies and winner bits", flush=True)


if __name__ == "__main__":
    if sys.byteorder != "little":
        sys.exit("needs a little-endian host")
    with TemporaryDirectory(prefix="zxcl-field-") as tmp:
        main(Path(tmp))
