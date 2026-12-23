#!/usr/bin/env python3
"""Fetch or verify the pinned, position-aligned state index. No values or policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "config/forward_pruned.json").read_text())
FILES = MANIFEST["files"]
BASE = "https://huggingface.co/datasets/{repo}/resolve/{revision}/".format(**MANIFEST)


def verify(path, name):
    expected = FILES[name]
    if path.stat().st_size != expected["size"]:
        raise ValueError(f"size mismatch for {path}, expected {expected['size']} bytes")
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    print(f"verified {path}", flush=True)


def obtain(path, name, download):
    if path.exists() or not download:
        verify(path, name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".hf-part")
    if part.is_symlink() or path.is_symlink():
        raise ValueError(f"refusing to write through a symlink at {path}")
    if not part.exists() or part.stat().st_size < FILES[name]["size"]:
        print(f"fetching {name}", flush=True)
        subprocess.run(
            ["curl", "--fail", "--location", "--retry", "4", "--continue-at", "-",
             "--output", str(part), BASE + name], check=True,
        )
    verify(part, name)
    # A link on the same filesystem publishes a complete file without
    # overwriting a file created concurrently.
    os.link(part, path)
    part.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "reuse", "verify"))
    parser.add_argument("--layers", type=int, choices=range(10), nargs="+",
                        default=list(range(10)), help="limit to the specified layers")
    args = parser.parse_args()
    data = Path(os.environ.get("ZXCL_DATA_DIR", ROOT / "data"))
    graph = Path(os.environ.get("GRAPH_BIN", data / "graph.bin"))
    out = Path(os.environ.get("PRUNED_DIR", data / "forward_pruned"))
    wanted = []
    states = 0
    for k in sorted(set(args.layers)):
        name = f"layer{k}q_pruned.chains.u24.bin"
        states += FILES[name]["size"] // 3
        wanted.extend([name, f"layer{k}q_pruned.field_index.bin"])
    bulk = sum(FILES[n]["size"] for n in wanted)
    print(f"{MANIFEST['repo']} @ {MANIFEST['revision']}", flush=True)
    print(f"{states:,} states, {len(wanted)} index files, {bulk:,} bytes under {out}")
    print(f"Graph {graph} ({FILES['graph.bin']['size']:,} bytes)", flush=True)
    if args.action == "plan":
        return
    download = args.action == "reuse"
    obtain(graph, "graph.bin", download)
    for name in wanted:
        obtain(out / name, name, download)
    if len(wanted) == 20:
        print(f"Complete. Use GRAPH_BIN={graph} and PRUNED_DIR={out}")
    else:
        print("Selected layers verified. All ten layers are required to solve.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Index operation stopped. {exc}")
