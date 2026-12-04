"""``python manage.py seed_snapshot [--bundle PATH] [--force]`` — fill an empty platform from a snapshot.

The container entrypoint runs this before ``migrate`` (``BC_SEED_SNAPSHOT=false`` skips it). With an
empty application database it restores a ``scripts/snapshot.sh`` bundle in place: every dataset, fit,
simulation and study result, ready to browse without re-running anything. The bundle is the one
pinned in ``api/snapshot.lock.json``, found in ``SNAPSHOT_DIRS`` (the bundled image carries it in
``/opt/bayesian-credit/snapshot``) or, with ``BC_SNAPSHOT_DOWNLOAD=true``, downloaded from Google Drive
into ``<DATA_ROOT>/snapshots``. Without one it does nothing.

A database that already holds a dataset, fit or simulation is never touched (``scripts/restore.sh``
replaces one deliberately), and ``<DATA_ROOT>/.snapshot-seeded`` records a finished seed so an
emptied database is not refilled behind the operator's back (``--force`` ignores the record).

Steps, like ``scripts/restore.sh`` but inside the container: unpack into ``<DATA_ROOT>/.seed-*``; move
any ``artifacts`` / ``runs/ablation-*`` already there into ``<DATA_ROOT>/backups/pre-seed-<time>/``; move
the bundle's in; ``pg_restore`` the dump in one transaction; rewrite the absolute paths the database
stores from the snapshot's data roots to ``DATA_ROOT``. ``migrate`` then brings the schema forward.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from apps.common import snapshots

MARKER = ".snapshot-seeded"
LOCK_KEY = "bayesian-credit:seed-snapshot"
POPULATED_TABLES = ("datasets_dataset", "fits_fit", "simulations_simulation")
STORED_PATHS = (  # (table, column) holding absolute paths, checked after the restore
    ("datasets_dataset", "parquet_path"),
    ("fits_fit", "fit_dir"),
    ("simulations_simulation", "run_dir"),
)


class Command(BaseCommand):
    help = "Restore the locked snapshot bundle into an empty database and data root (no-op otherwise)."

    def add_arguments(self, parser):
        parser.add_argument("--bundle", type=Path, help="a scripts/snapshot.sh bundle (default: the locked one)")
        parser.add_argument("--force", action="store_true", help=f"seed even though {MARKER} records an earlier seed")

    def log(self, msg: str) -> None:
        self.stdout.write(f"seed_snapshot: {msg}")

    def handle(self, *args, **opts):
        if connection.vendor != "postgresql":
            self.log(f"skipped: needs PostgreSQL (this database is {connection.vendor})")
            return
        data_root = Path(settings.DATA_ROOT)
        if Path(settings.ARTIFACT_ROOT) != data_root / "artifacts":
            raise CommandError(f"ARTIFACT_ROOT must be DATA_ROOT/artifacts to seed ({settings.ARTIFACT_ROOT})")
        marker = data_root / MARKER
        if marker.is_file() and not opts["force"]:
            self.log(f"skipped: already seeded ({marker}; delete it or pass --force to seed again)")
            return
        with connection.cursor() as cur:
            cur.execute("SELECT pg_advisory_lock(hashtext(%s))", [LOCK_KEY])  # one API replica seeds
            try:
                self._seed(cur, data_root, marker, opts["bundle"])
            finally:
                cur.execute("SELECT pg_advisory_unlock(hashtext(%s))", [LOCK_KEY])

    # ------------------------------------------------------------------------------------------
    def _seed(self, cur, data_root: Path, marker: Path, bundle: Path | None) -> None:
        rows = self._populated(cur)
        if rows:
            self.log(f"skipped: the database already holds {rows} dataset/fit/simulation row(s)")
            return
        bundle = bundle or self._locate(data_root)
        if bundle is None:
            self.log("no snapshot bundle here (BC_SNAPSHOT_DOWNLOAD=true fetches one); starting empty")
            return

        t0 = time.monotonic()
        ts = time.strftime("%Y%m%d-%H%M%S")
        stage = data_root / f".seed-{ts}"
        stage.mkdir(parents=True)
        try:
            self.log(f"unpacking {bundle.name} ({bundle.stat().st_size / 2**30:.2f} GiB)")
            manifest = self._unpack(bundle, stage)
            self.log(
                f"from {manifest['host']} ({manifest['created_at']}, commit {str(manifest['git_commit'])[:12]}): "
                + "; ".join(f"{k} {sum(v.values())}" for k, v in manifest["counts"].items())
            )
            self._move_in(stage, data_root, ts)
            self.log("loading the database")
            self._pg_restore(stage / "db" / "bc.dump")
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        for root in manifest["data_roots"]:
            if root.rstrip("/") != str(data_root):
                n = self._rewrite_paths(cur, root.rstrip("/") + "/", f"{data_root}/")
                self.log(f"paths: {root}/ -> {data_root}/ ({n} row(s))")
        missing = self._missing(cur)
        marker.write_text(
            json.dumps(
                {
                    "bundle": bundle.name,
                    "created_at": manifest["created_at"],
                    "seeded_at": ts,
                    "missing_paths": missing,
                },
                indent=1,
            )
        )
        self.log(f"done in {time.monotonic() - t0:.0f} s; {missing} stored path(s) missing on disk")

    def _populated(self, cur) -> int:
        tables = set(connection.introspection.table_names(cur))
        total = 0
        for t in POPULATED_TABLES:
            if t in tables:
                cur.execute(f"SELECT count(*) FROM {connection.ops.quote_name(t)}")
                total += cur.fetchone()[0]
        return total

    def _locate(self, data_root: Path) -> Path | None:
        spec = snapshots.load_lock()
        found = snapshots.find(settings.SNAPSHOT_DIRS, spec)
        if found or not settings.SNAPSHOT_DOWNLOAD:
            return found
        try:
            return snapshots.fetch(data_root / "snapshots", spec, log=self.log)
        except snapshots.SnapshotError as exc:
            raise CommandError(str(exc)) from exc

    def _unpack(self, bundle: Path, stage: Path) -> dict:
        name = bundle.name
        mode = "r|zst" if name.endswith(".zst") else "r|gz" if name.endswith((".gz", ".tgz")) else None
        if mode is None:
            raise CommandError(f"expected a .tar.zst or .tar.gz bundle: {bundle}")
        with tarfile.open(bundle, mode) as tar:
            tar.extractall(stage, filter="data")
        try:
            return json.loads((stage / "MANIFEST.json").read_text())
        except FileNotFoundError as exc:
            raise CommandError(f"{bundle} has no MANIFEST.json: not a scripts/snapshot.sh bundle") from exc

    def _move_in(self, stage: Path, data_root: Path, ts: str) -> None:
        """Swap the bundle's artifacts and study results in; keep whatever they replace."""
        backup = data_root / "backups" / f"pre-seed-{ts}"
        old = data_root / "artifacts"
        if old.is_dir() and any(old.iterdir()):
            backup.mkdir(parents=True, exist_ok=True)
            old.rename(backup / "artifacts")
        elif old.is_dir():
            old.rmdir()
        (stage / "data" / "artifacts").rename(old)
        (data_root / "runs").mkdir(exist_ok=True)
        for src in sorted((stage / "data" / "runs").glob("ablation-*")):
            dst = data_root / "runs" / src.name
            if dst.exists():
                (backup / "runs").mkdir(parents=True, exist_ok=True)
                dst.rename(backup / "runs" / src.name)
            src.rename(dst)
        raw = stage / "data" / "raw"  # a --with-raw bundle: the CSV, unless one is already there
        for csv in raw.glob("*") if raw.is_dir() else ():
            if not (data_root / "raw" / csv.name).exists():
                (data_root / "raw").mkdir(exist_ok=True)
                csv.rename(data_root / "raw" / csv.name)
        if backup.is_dir():
            self.log(f"moved what the snapshot replaces to {backup}")

    def _pg_restore(self, dump: Path) -> None:
        db = connection.settings_dict
        env = {**os.environ, "PGPASSWORD": db["PASSWORD"] or ""}
        if sslmode := db.get("OPTIONS", {}).get("sslmode"):
            env["PGSSLMODE"] = sslmode
        cmd = [
            "pg_restore",
            "--no-owner",
            "--no-privileges",
            "--clean",
            "--if-exists",
            "--single-transaction",
            "--exit-on-error",
            "-d",
            db["NAME"],
        ]
        for flag, key in (("-h", "HOST"), ("-p", "PORT"), ("-U", "USER")):
            if db.get(key):
                cmd += [flag, str(db[key])]
        try:
            subprocess.run([*cmd, str(dump)], env=env, check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise CommandError("pg_restore not found: install the PostgreSQL client") from exc
        except subprocess.CalledProcessError as exc:
            raise CommandError(f"pg_restore failed: {exc.stderr.strip()}") from exc

    def _rewrite_paths(self, cur, src: str, dst: str) -> int:
        """Replace the ``src`` prefix with ``dst`` in every text / JSON column (as restore.sh does)."""
        cur.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'public' AND data_type IN ('text', 'character varying', 'json', 'jsonb')"
        )
        q, n = connection.ops.quote_name, 0
        for table, column, dtype in cur.fetchall():
            cast = "text" if dtype == "character varying" else dtype
            cur.execute(
                f"UPDATE {q(table)} SET {q(column)} = replace({q(column)}::text, %s, %s)::{cast} "
                f"WHERE strpos({q(column)}::text, %s) > 0",
                [src, dst, src],
            )
            n += cur.rowcount
        return n

    def _missing(self, cur) -> int:
        missing = 0
        for table, column in STORED_PATHS:
            cur.execute(f"SELECT {column} FROM {table} WHERE {column} <> ''")
            for (path,) in cur.fetchall():
                if not Path(path).exists():
                    self.log(f"  missing on disk: {path}")
                    missing += 1
        return missing
