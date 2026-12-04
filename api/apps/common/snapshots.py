"""Find, verify and fetch the snapshot bundle pinned in ``api/snapshot.lock.json``.

The bundle is a ``scripts/snapshot.sh`` archive (database dump + every dataset, fit, run and study
result) kept in a Google Drive folder shared as "anyone with the link can view". It comes from,
in this order:

1. a directory that already holds it: baked into the bundled image, or downloaded earlier;
2. a local copy, such as ``data/snapshots`` where ``scripts/snapshot.sh`` writes it;
3. Google Drive, by the file ID in the lock (plain HTTPS, no Drive client needed).

The file must match the size and SHA-256 in the lock, so a half-finished download or a newer
snapshot nobody re-locked is refused instead of restored.

No Django imports: CI runs this file on its own before ``docker build``.

    python3 api/apps/common/snapshots.py verify data/image-snapshot
    python3 api/apps/common/snapshots.py fetch --dest data/image-snapshot --from data/snapshots
    python3 api/apps/common/snapshots.py lock data/snapshots/<bundle>.tar.zst --drive-id <file id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

LOCK_PATH = Path(__file__).resolve().parents[2] / "snapshot.lock.json"
DRIVE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
CHUNK = 1 << 20


class SnapshotError(RuntimeError):
    pass


def load_lock(path: Path = LOCK_PATH) -> dict:
    """The lock's ``file`` entry (name, size, sha256, drive_id) plus its ``drive_folder``."""
    lock = json.loads(Path(path).read_text())
    return {**lock["file"], "drive_folder": lock.get("drive_folder")}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def problems(path: Path, spec: dict, full: bool = True) -> list[str]:
    """What is wrong with ``path`` (a bundle file, or a directory holding it under its locked name);
    empty when it matches the lock. ``full=False`` checks the size only (cheap at every start)."""
    path = Path(path)
    p = path / spec["name"] if path.is_dir() else path
    if not p.is_file():
        return [f"{p}: missing"]
    if p.stat().st_size != spec["size"]:
        return [f"{p}: {p.stat().st_size} bytes, expected {spec['size']}"]
    if full and sha256(p) != spec["sha256"]:
        return [f"{p}: SHA-256 differs from the lock"]
    return []


def find(dirs, spec: dict | None = None, full: bool = False) -> Path | None:
    """The locked bundle in the first of ``dirs`` that holds it intact."""
    spec = spec or load_lock()
    for d in dirs:
        if d and Path(d).is_dir() and not problems(Path(d), spec, full=full):
            return Path(d) / spec["name"]
    return None


def _install(tmp: Path, dest: Path, spec: dict) -> Path:
    if sha256(tmp) != spec["sha256"]:
        raise SnapshotError(f"{spec['name']}: SHA-256 of the copy differs from the lock")
    if tmp.stat().st_mode & 0o444 != 0o444:  # the containers may run as another user
        tmp.chmod(0o644)
    target = dest / spec["name"]
    os.replace(tmp, target)
    return target


def _download(file_id: str, out: Path, size: int, log) -> None:
    """Download a shared Drive file, resuming a partial ``out`` with a Range request."""
    have = out.stat().st_size if out.exists() else 0
    req = urllib.request.Request(DRIVE_URL.format(id=file_id), headers={"User-Agent": "bayesian-credit"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        if resp.headers.get_content_type() == "text/html":
            raise SnapshotError(
                f"Google Drive answered with a web page instead of file {file_id}: is it shared as "
                "'anyone with the link', or is today's download quota used up?"
            )
        if have and resp.status != 206:  # the server ignored the Range: start over
            have = 0
        step, shown = max(size // 20, CHUNK), have
        with open(out, "ab" if have else "wb") as f:
            for chunk in iter(lambda: resp.read(CHUNK), b""):
                f.write(chunk)
                have += len(chunk)
                if have - shown >= step:
                    log(f"  {have / 2**20:,.0f} / {size / 2**20:,.0f} MiB")
                    shown = have


def fetch(dest: Path, spec: dict | None = None, sources=(), drive_id: str | None = None, log=print) -> Path:
    """Make ``dest`` hold the locked bundle: already there, else copied (hard-linked when possible)
    from one of ``sources``, else downloaded from Drive. Returns the bundle's path."""
    spec = spec or load_lock()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if not problems(dest, spec):
        log(f"snapshot already in {dest}")
        return dest / spec["name"]

    for src_dir in sources:
        src = Path(src_dir) / spec["name"]
        if src.is_file() and not problems(src, spec, full=False):
            log(f"{spec['name']}: copying from {src_dir}")
            tmp = dest / f".{spec['name']}.{os.getpid()}.tmp"
            tmp.unlink(missing_ok=True)
            try:
                try:
                    os.link(src, tmp)
                except OSError:
                    shutil.copyfile(src, tmp)
                return _install(tmp, dest, spec)
            finally:
                tmp.unlink(missing_ok=True)

    drive_id = drive_id or spec.get("drive_id")
    if not drive_id:
        raise SnapshotError(
            f"no source for {spec['name']}: put a copy in data/snapshots (scripts/snapshot.sh) or set "
            "drive_id in api/snapshot.lock.json"
        )
    part = dest / f".{spec['name']}.part"  # kept on failure, so the next attempt resumes
    log(f"{spec['name']}: downloading {spec['size'] / 2**30:.2f} GiB from Google Drive")
    for attempt in range(3):
        try:
            _download(drive_id, part, spec["size"], log)
            break
        except (OSError, TimeoutError) as exc:
            if attempt == 2:
                raise SnapshotError(f"download failed: {exc}") from exc
            log(f"  interrupted ({exc}); resuming")
    if part.stat().st_size != spec["size"]:
        got = part.stat().st_size
        part.unlink()
        raise SnapshotError(f"Drive returned {got} bytes, expected {spec['size']}")
    try:
        return _install(part, dest, spec)
    finally:
        part.unlink(missing_ok=True)


def write_lock(bundle: Path, drive_id: str, path: Path = LOCK_PATH) -> dict:
    """Pin ``bundle`` (its name, size and SHA-256) and its Drive file ID in the lock."""
    lock = json.loads(Path(path).read_text())
    lock["file"] = {"name": bundle.name, "size": bundle.stat().st_size, "sha256": sha256(bundle), "drive_id": drive_id}
    Path(path).write_text(json.dumps(lock, indent=2) + "\n")
    return lock["file"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="check a bundle (or the directory holding it) against the lock")
    v.add_argument("path", type=Path)
    f = sub.add_parser("fetch", help="fill a directory from a local copy or Google Drive")
    f.add_argument("--dest", type=Path, required=True)
    f.add_argument("--from", dest="sources", type=Path, action="append", default=[])
    f.add_argument("--drive-id", help="Drive file ID (default: the lock's)")
    lk = sub.add_parser("lock", help="pin a new bundle after uploading it to the Drive folder")
    lk.add_argument("bundle", type=Path)
    lk.add_argument("--drive-id", required=True, help="the uploaded file's Drive ID")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "verify":
            found = problems(args.path, load_lock())
            for line in found:
                print(line)
            print("ok" if not found else "snapshot does not match the lock")
            return 1 if found else 0
        if args.cmd == "lock":
            print(json.dumps(write_lock(args.bundle, args.drive_id), indent=2))
            return 0
        fetch(args.dest, sources=args.sources, drive_id=args.drive_id)
        return 0
    except SnapshotError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
