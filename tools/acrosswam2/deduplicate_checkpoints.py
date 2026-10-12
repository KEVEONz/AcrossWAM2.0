#!/usr/bin/env python3
"""Lossless hard-link deduplication of identical, completed same-step snapshots."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deduplicate(run: Path, *, apply: bool) -> dict:
    finals = list((run / "checkpoints").glob("final_step_*/checkpoint_complete.json"))
    if not finals or not (run / "final_model/pytorch_model.pt").is_file():
        return {"run": str(run), "status": "SKIP_NOT_FINAL", "saved_bytes": 0, "links": []}
    groups = defaultdict(list)
    for directory in (run / "checkpoints").iterdir():
        step = re.fullmatch(r"(?:steps_|best_step_|final_step_)(\d+)", directory.name)
        if not step or not (directory / "checkpoint_complete.json").is_file():
            continue
        for name in ("model.safetensors", "optimizer.bin"):
            path = directory / name
            if path.is_file() and not path.is_symlink():
                st = path.stat()
                groups[(step[1], name, st.st_size, st.st_dev, st.st_mode)].append(path)
    links, saved = [], 0
    for paths in groups.values():
        if len(paths) < 2:
            continue
        seen = {}
        for path in sorted(paths):
            st = path.stat()
            checksum = digest(path)
            if checksum not in seen:
                seen[checksum] = path
                continue
            source = seen[checksum]
            if (st.st_dev, st.st_ino) == (source.stat().st_dev, source.stat().st_ino):
                continue
            record = {"source": str(source), "target": str(path), "sha256": checksum, "bytes": st.st_size}
            links.append(record)
            if apply:
                fd, temporary = tempfile.mkstemp(prefix=".dedup-", dir=path.parent)
                os.close(fd)
                os.unlink(temporary)
                try:
                    os.link(source, temporary)
                    # Refuse a concurrent rewrite between hashing and replacement.
                    now = path.stat()
                    if (now.st_ino, now.st_size, now.st_mtime_ns) != (st.st_ino, st.st_size, st.st_mtime_ns):
                        raise RuntimeError(f"Checkpoint changed while hashing: {path}")
                    os.replace(temporary, path)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                assert os.path.samefile(source, path)
            saved += st.st_size
    return {"run": str(run), "status": "APPLIED" if apply else "DRY_RUN", "saved_bytes": saved, "links": links}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        record = deduplicate(run.resolve(), apply=args.apply)
        with args.report.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, sort_keys=True) + "\n")
        print(json.dumps({k: v for k, v in record.items() if k != "links"}), flush=True)


if __name__ == "__main__":
    main()
