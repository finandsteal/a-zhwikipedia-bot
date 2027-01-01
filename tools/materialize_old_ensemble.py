"""Materialize a previous ensemble from git history for live A/B shadowing.

The old model files stay in git history instead of being duplicated in the
working tree.  This copies one historical ``artifacts/ensemble`` directory to
a new location and rewrites the manifest/member paths so the daemon can load
it as a separate scoring model.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


def _rewrite_member_paths(
    directory: Path, old_prefix: str, new_prefix: str
) -> None:
    for name in ("manifest.json", "metrics.json"):
        path = directory / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        members = data.get("members", [])
        if not isinstance(members, list):
            continue
        for entry in members:
            if not isinstance(entry, dict):
                continue
            member_path = str(entry.get("path", ""))
            if member_path == old_prefix:
                entry["path"] = new_prefix
            elif member_path.startswith(old_prefix + "/"):
                entry["path"] = new_prefix + member_path[len(old_prefix):]
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".")
    parser.add_argument("--commit", default="e1b27ec")
    parser.add_argument("--source", default="artifacts/ensemble")
    parser.add_argument("--out", default="artifacts/ensemble_previous")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    out_arg = Path(args.out)
    out = out_arg if out_arg.is_absolute() else repo / out_arg
    if out.exists():
        raise SystemExit(f"output already exists: {out}")
    source = args.source.rstrip("/")
    result = subprocess.run(
        ["git", "archive", "--format=tar", args.commit, source],
        cwd=repo,
        capture_output=True,
    )
    if result.returncode != 0:
        raise SystemExit(result.stderr.decode("utf-8", "replace"))

    with tarfile.open(fileobj=io.BytesIO(result.stdout)) as archive:
        with tempfile.TemporaryDirectory() as tmp:
            archive.extractall(tmp, filter="data")
            source_dir = Path(tmp) / source
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source_dir, out)

    new_prefix = out_arg.as_posix() if not out_arg.is_absolute() else out.as_posix()
    _rewrite_member_paths(out, source, new_prefix)
    print(f"materialized {args.commit}:{source} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
