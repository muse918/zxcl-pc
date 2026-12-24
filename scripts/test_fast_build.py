#!/usr/bin/env python3
"""Compare the fast and legacy builders with an index computed here from the rules."""
from array import array
import filecmp
from itertools import combinations_with_replacement, compress, permutations
from operator import or_
import os
from pathlib import Path
import subprocess
import tempfile
import time

from test_afterstate import BIN, EMPTY, Q, ROOT, fixture, write_layer

TWO = 0  # the two-line terminal of the fixture
MARKER = ".zxcl-build-v1"


def compare(ref, result, pattern):
    expected = sorted(p.name for p in ref.glob(pattern))
    assert expected and expected == sorted(p.name for p in result.glob(pattern))
    for name in expected:
        if not filecmp.cmp(ref / name, result / name, shallow=False):
            raise AssertionError(name)


def edges(graph):
    """Targets per field and piece. Only the first 19 fields and the last have any."""
    with graph.open("rb") as src:
        head = src.read(4096)
        src.seek(-54, 2)
        last = src.read()
    result = {}
    for data, fields in ((head, range(19)), (last, [EMPTY])):
        pos = 0
        for field in fields:
            pos += 5
            result[field] = []
            for _ in range(7):
                n = data[pos]
                at = range(pos + 1, pos + 1 + 3 * n, 3)
                result[field].append([int.from_bytes(data[i : i + 3], "little") for i in at])
                pos += 1 + 3 * n
    return result


class Queues:
    """Queue states in qid order. A group is a placement result before its reveal."""

    def __init__(self):
        every = range(7)
        pairs = {}
        for i, (a, b) in enumerate(combinations_with_replacement(every, 2)):
            pairs[a, b] = pairs[b, a] = i
        states = set()
        for seen in range(7):  # pieces of the current bag among the six queued ones
            for old in permutations(every, 6 - seen):
                for new in permutations(every, seen):
                    first, *tail = old + new
                    bag = sum(1 << p for p in every if p not in new)
                    key = sum(p * 7**i for i, p in enumerate(tail))
                    states.update((bag, key, pairs[h, first]) for h in every)
        assert len(states) == Q
        order = {pair: ab for ab, pair in pairs.items()}
        groups = {}
        # A state has one move per distinct piece. Piece 7 never moves.
        self.moves = array("I"), array("I")
        self.group = array("I")
        self.size = 1 << 18
        for bag, tail, pair in sorted(states):
            a, b = order[pair]
            for moves, piece, held in zip(self.moves, (a, b), (b, a)):
                to = pairs[held, tail % 7], tail // 7, bag
                g = groups.setdefault(to, len(groups))
                moves.append((7 if moves is self.moves[1] and a == b else piece) * self.size + g)
            shown = 1 << tail // 7**4
            before = pair, tail % 7**4, shown if bag == 127 else bag | shown
            self.group.append(groups.setdefault(before, len(groups)))
        assert len(groups) <= self.size


def union(rows):
    total = 0
    for row in rows:
        total |= int.from_bytes(row, "little")
    return total


def backward(graph, queues, two_line=True):
    """Winning states per layer and field, one byte per queue state."""
    full = b"\1" * Q
    size = queues.size
    child = {EMPTY: full}
    layers = {}
    for k in reversed(range(10)):
        layer = {}
        for field, targets in graph.items():
            wins = bytearray(8 * size)
            for p in range(7):
                rows = [child[to] for to in targets[p] if to in child]
                if rows:
                    reveals = union(rows).to_bytes(Q, "little")
                    for g in set(compress(queues.group, reveals)):
                        wins[p * size + g] = 1
            if any(wins):
                first, second = (map(wins.__getitem__, m) for m in queues.moves)
                layer[field] = bytes(map(or_, first, second))
        if k == 5 and two_line:
            layer[TWO] = full
        layers[k] = child = {f: row for f, row in sorted(layer.items()) if any(row)}
    return layers


def forward(graph, queues, wins):
    """Winning states per layer that a play from the empty field can reach."""
    layers = {0: {EMPTY: wins[0][EMPTY]}}
    size = queues.size
    for k in range(9):
        reached = {}
        for field, row in layers[k].items():
            played = bytearray(8 * size)
            for moves in queues.moves:
                for move in set(compress(moves, row)):
                    played[move] = 1
            for p in range(7):
                for to in graph[field][p]:
                    if to in wins[k + 1] and (k, to) != (4, TWO):
                        reached.setdefault(to, []).append(played[p * size : (p + 1) * size])
        layers[k + 1] = {}
        for to, rows in sorted(reached.items()):
            groups = union(rows).to_bytes(size, "little")
            row = bytes(map(int.__and__, map(groups.__getitem__, queues.group), wins[k + 1][to]))
            if any(row):
                layers[k + 1][to] = row
    return layers


def write(out, name, layers):
    ids = [q.to_bytes(3, "little") for q in range(Q)]
    out.mkdir(exist_ok=True)
    for k, layer in layers.items():
        blocks = [(f, b"".join(compress(ids, row))) for f, row in layer.items()]
        write_layer(out / name.format(k), blocks)


def test(data):
    graph, _ = fixture(data)
    start = time.monotonic()
    expected = data / "expected"
    targets, queues = edges(graph), Queues()
    wins = backward(targets, queues)
    ordinary = backward(targets, queues, two_line=False)
    pruned = forward(targets, queues, wins)
    for k in range(5):
        assert any(row != ordinary[k].get(f) for f, row in pruned[k].items()), k
    write(expected, "layer{}q", wins)
    write(expected, "layer{}q_pruned", pruned)
    print(f"expected index {time.monotonic() - start:.3f}s", flush=True)

    env = {k: v for k, v in os.environ.items() if not k.startswith(("FWD_", "ZXCL_"))}
    env.update(
        SOLVER_BIN=str(BIN), ZXCL_DATA_DIR=str(data), ZXCL_SCRATCH_DIR=str(data / "work"),
        BACKWARD_DIR=str(data / "backward"), FAST_BACKWARD_DIR=str(data / "compact"),
        QGRAPH_PREFIX=str(data / "qgraph/qchain"), RGRAPH_BIN=str(data / "rgraph.bin"),
        GRAPH_BIN=str(graph), FAST_EXPORT_DIR=str(data / "expanded"),
        FAST_STEP_DIR=str(data / "step"),
        RAYON_NUM_THREADS="5", PRUNE_SHARDS="16", ZXCL_BUILD_MIB="1",
    )

    def run(script, stage, destination="fast", fail=None):
        start = time.monotonic()
        p = subprocess.run(
            [ROOT / "scripts" / script, stage],
            env=dict(env, PRUNED_DIR=str(data / destination)),
            capture_output=True, text=True,
        )
        if fail:
            assert p.returncode and fail in p.stderr, p.stderr
        elif p.returncode:
            raise RuntimeError(p.stdout + p.stderr)
        print(f"{script} {stage} {time.monotonic() - start:.3f}s", flush=True)
        return p.stderr

    run("build_mdp.sh", "all", "reference")
    compare(expected, data / "backward", "layer?q.*.bin")
    run("build_fast.sh", "all")
    run("build_fast.sh", "check")
    run("build_fast.sh", "prune-original", "from-original")
    for mode in ("reference", "fast", "from-original"):
        compare(expected, data / mode, "layer*q_pruned.*.bin")
    assert run("build_fast.sh", "all").count("reusing ") == 20
    for k in (4, 5, 9):
        run("build_fast.sh", f"expand-{k}")
        compare(data / "backward", data / "expanded", f"layer{k}q.*.bin")

    # Directories of versions without the two-line terminal are refused.
    lacks = "without the two-line terminal"
    for directory in ("compact", "fast"):
        marker = data / directory / MARKER
        current = marker.read_text()
        marker.write_text(current.removesuffix(" two-line"))
        run("build_fast.sh", "all", fail=lacks)
        marker.write_text(current)
    (data / "backward" / MARKER).unlink()
    run("build_mdp.sh", "backward", "reference", fail=lacks)
    run("build_mdp.sh", "prune", "again", fail=lacks)
    # An unmarked index may be the published one, so step-K only prints a note.
    old = data / "reference"
    (old / MARKER).unlink()
    assert "has no marker" in run("build_fast.sh", "step-4", "reference")
    compare(expected, data / "step", "layer4q_pruned.*.bin")
    # Prune refuses even a single unmarked layer. It would mark the directory,
    # and after an interruption the old layers would count as current.
    for gone in ("none", "layer0q*", "layer[1-8]q*"):
        for path in old.glob(gone):
            path.unlink()
        run("build_mdp.sh", "prune", "reference", fail="may lack states")
        assert not (old / MARKER).exists()
    write(data / "backward", "layer{}q", {5: ordinary[5]})
    run("build_fast.sh", "prune-original", "again", fail=lacks)

    # The terminal needs no edges of its own. Old directories do not fit this graph.
    raw = graph.read_bytes()
    graph.write_bytes(raw[:5] + bytes(7) + raw[15:])
    run("build_fast.sh", "all", fail="graph or build mode changed")
    env["FAST_BACKWARD_DIR"] = str(data / "compact-2")
    run("build_fast.sh", "all", "fast-2")
    compare(expected, data / "fast-2", "layer*q_pruned.*.bin")
    print("All 20 pruned files matched for each builder. Restart checks passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="zxcl-fast-") as tmp:
        test(Path(tmp))
