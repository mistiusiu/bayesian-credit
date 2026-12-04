"""The snapshot bundle behind the bundled image: the lock, local copies, and ``seed_snapshot``'s guards,
unpacking and path rewrite. The full restore (``pg_restore`` replaces the whole database) is exercised
by starting the bundled image against an empty PostgreSQL (docs/DEPLOY.md)."""

from __future__ import annotations

import io
import json
import shutil
import tarfile

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import connection

from apps.common import snapshots
from apps.common.management.commands.seed_snapshot import Command

pytestmark = pytest.mark.django_db


def _spec(path) -> dict:
    return {"name": path.name, "size": path.stat().st_size, "sha256": snapshots.sha256(path), "drive_id": None}


def _quiet(_msg: str) -> None:
    pass


def test_the_lock_pins_a_shared_bundle():
    spec = snapshots.load_lock()
    assert spec["name"].endswith(".tar.zst") and spec["size"] > 0 and len(spec["sha256"]) == 64
    assert spec["drive_id"] and spec["drive_folder"]


def test_fetch_copies_a_matching_local_bundle(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    bundle = src / "b.tar.zst"
    bundle.write_bytes(b"x" * 1000)
    spec = _spec(bundle)
    dest = tmp_path / "dest"

    out = snapshots.fetch(dest, spec, sources=[tmp_path / "elsewhere", src], log=_quiet)
    assert out == dest / "b.tar.zst" and out.read_bytes() == bundle.read_bytes()
    assert snapshots.find([tmp_path / "nope", dest], spec) == out
    assert snapshots.fetch(dest, spec, log=_quiet) == out  # already in place: nothing to copy
    assert snapshots.main(["verify", str(tmp_path / "nope")]) == 1


def test_fetch_refuses_a_bundle_that_differs_from_the_lock(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "b.tar.zst").write_bytes(b"x" * 1000)
    spec = _spec(src / "b.tar.zst")
    assert "expected 999" in snapshots.problems(src, dict(spec, size=999))[0]

    dest = tmp_path / "dest"
    with pytest.raises(snapshots.SnapshotError, match="SHA-256"):
        snapshots.fetch(dest, dict(spec, sha256="0" * 64), sources=[src], log=_quiet)
    assert not list(dest.iterdir())  # no half-installed copy left behind
    with pytest.raises(snapshots.SnapshotError, match="no source"):
        snapshots.fetch(tmp_path / "other", spec, log=_quiet)


def test_lock_pins_a_new_bundle(tmp_path):
    lock = tmp_path / "snapshot.lock.json"
    shutil.copyfile(snapshots.LOCK_PATH, lock)
    bundle = tmp_path / "new.tar.zst"
    bundle.write_bytes(b"new")
    snapshots.write_lock(bundle, "drive-id", path=lock)
    spec = snapshots.load_lock(lock)
    assert spec == {**_spec(bundle), "drive_id": "drive-id", "drive_folder": spec["drive_folder"]}


# ----------------------------------------------------------------------------- seed_snapshot
@pytest.fixture
def data_root(settings, tmp_path):
    settings.DATA_ROOT = tmp_path
    settings.ARTIFACT_ROOT = tmp_path / "artifacts"
    settings.SNAPSHOT_DIRS = [tmp_path / "image"]
    settings.SNAPSHOT_DOWNLOAD = False
    return tmp_path


def _seed(*args) -> str:
    out = io.StringIO()
    call_command("seed_snapshot", *args, stdout=out)
    return out.getvalue()


def test_seed_never_touches_a_populated_database(data_root):
    from apps.datasets.models import Dataset

    Dataset.objects.create(name="kept", source="synthetic")
    assert "already holds" in _seed()
    assert Dataset.objects.filter(name="kept").exists()


def test_seed_without_a_bundle_starts_empty(data_root, monkeypatch):
    monkeypatch.setattr(Command, "_populated", lambda self, cur: 0)
    assert "starting empty" in _seed()
    (data_root / ".snapshot-seeded").write_text("{}")
    assert "already seeded" in _seed()


def test_seed_needs_artifacts_under_the_data_root(data_root, settings):
    settings.ARTIFACT_ROOT = data_root / "elsewhere"
    with pytest.raises(CommandError, match="ARTIFACT_ROOT"):
        _seed()


def test_unpack_swaps_the_bundle_in_and_keeps_what_it_replaces(tmp_path):
    files = {
        "MANIFEST.json": json.dumps({"data_roots": ["/app/data"]}),
        "db/bc.dump": "dump",
        "data/artifacts/datasets/1/loans.parquet": "new",
        "data/runs/ablation-pilot/results.json": "new",
    }
    bundle = tmp_path / "b.tar.zst"
    with tarfile.open(bundle, "w:zst") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text.encode()))
    root = tmp_path / "data"
    (root / "artifacts").mkdir(parents=True)
    (root / "artifacts" / "old.txt").write_text("old")
    (root / "runs" / "ablation-pilot").mkdir(parents=True)

    cmd, stage = Command(stdout=io.StringIO()), root / ".seed-x"
    stage.mkdir()
    assert cmd._unpack(bundle, stage)["data_roots"] == ["/app/data"]
    cmd._move_in(stage, root, "x")
    assert (root / "artifacts" / "datasets" / "1" / "loans.parquet").read_text() == "new"
    assert (root / "runs" / "ablation-pilot" / "results.json").read_text() == "new"
    assert (root / "backups" / "pre-seed-x" / "artifacts" / "old.txt").read_text() == "old"
    assert (root / "backups" / "pre-seed-x" / "runs" / "ablation-pilot").is_dir()


def test_rewrite_points_stored_paths_at_this_data_root():
    from apps.datasets.models import Dataset

    ds = Dataset.objects.create(
        name="moved",
        source="synthetic",
        parquet_path="/opt/old/data/artifacts/datasets/1/loans.parquet",
        params={"out": "/opt/old/data/x"},
    )
    with connection.cursor() as cur:
        assert Command(stdout=io.StringIO())._rewrite_paths(cur, "/opt/old/data/", "/app/data/") >= 1
    ds.refresh_from_db()
    assert ds.parquet_path == "/app/data/artifacts/datasets/1/loans.parquet"
    assert ds.params == {"out": "/app/data/x"}
