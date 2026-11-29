#!/usr/bin/env bash
# Restore a bundle made by scripts/snapshot.sh: the application database plus every dataset, fit,
# simulation and study result, ready to browse and extend without re-running anything (docs/REPRODUCE.md).
#
#   scripts/restore.sh <bundle.tar.zst|.tar.gz> <docker|cli> [--yes]
#
#   docker   restore into the compose stack (deploy/docker), then start it: console http://localhost:8080
#   cli      restore into `make infra`'s Postgres and ./data for the local processes (make api / worker / web)
#   --yes    do not ask before replacing the current database
#
# What it does:
#   1. checks the bundle against its .sha256 (when present) and prints its MANIFEST.json
#   2. backs up what it replaces into data/backups/pre-restore-<time>/: a pg_dump of the current
#      database, and data/artifacts plus data/runs/ablation-* (moved, not copied)
#   3. unpacks the bundle into ./data, replaces the `bc` database with the bundled one
#   4. rewrites the absolute paths stored in the database (the snapshot's data roots) to this
#      mode's data root: /app/data in docker, <repo>/data in cli
#   5. migrates the schema up to this checkout and starts the stack (docker), then checks that every
#      dataset, fit and simulation directory the database names exists on disk
# Undo: restore the backup's bc.dump the same way (pg_restore) and move its directories back.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() { sed -n '2,21p' "$0"; exit 2; }
BUNDLE="${1:-}"; MODE="${2:-}"; YES=0
[[ $# -ge 2 ]] && shift 2 || usage
while [[ $# -gt 0 ]]; do case "$1" in --yes|-y) YES=1; shift ;; *) usage ;; esac; done
case "$MODE" in docker|cli) ;; *) usage ;; esac
[[ -f "$BUNDLE" ]] || { echo "no such bundle: $BUNDLE" >&2; exit 1; }
BUNDLE="$(cd "$(dirname "$BUNDLE")" && pwd)/$(basename "$BUNDLE")"
case "$BUNDLE" in
  *.tar.zst) command -v zstd >/dev/null || { echo "zstd is required for $BUNDLE" >&2; exit 1; }; DECOMP=(zstd -dc -T0) ;;
  *.tar.gz|*.tgz) DECOMP=(gzip -dc) ;;
  *) echo "expected a .tar.zst or .tar.gz bundle" >&2; exit 1 ;;
esac
cd "$ROOT"
COMPOSE=(docker compose -f deploy/docker/docker-compose.yml -f deploy/docker/docker-compose.ablation.yml)
psql_() { "${COMPOSE[@]}" exec -T postgres psql -U postgres -v ON_ERROR_STOP=1 -At "$@"; }

# 1. check and describe
if [[ -f "$BUNDLE.sha256" ]]; then
  echo "checking $(basename "$BUNDLE") against its .sha256"
  (cd "$(dirname "$BUNDLE")" && sha256sum --quiet -c "$(basename "$BUNDLE").sha256")
fi
# tar stops at the first member, so the decompressor ends on SIGPIPE: judge by the output instead
MANIFEST="$("${DECOMP[@]}" "$BUNDLE" 2>/dev/null | tar -xO --occurrence=1 MANIFEST.json 2>/dev/null || true)"
[[ -n "$MANIFEST" ]] || { echo "$BUNDLE has no MANIFEST.json: not a scripts/snapshot.sh bundle" >&2; exit 1; }
python3 - "$MANIFEST" "$(git rev-parse HEAD 2>/dev/null || true)" <<'PY'
import json, sys
m, head = json.loads(sys.argv[1]), sys.argv[2]
print(f"bundle from {m['host']} ({m['mode']}), {m['created_at']}, commit {m['git_commit']}")
for kind, by in m["counts"].items():
    print(f"  {kind}: " + ", ".join(f"{n} {s}" for s, n in sorted(by.items())))
print("  studies: " + (", ".join(m["studies"]) or "none"))
print(f"  options: {m['options']}")
if head and m["git_commit"] and head != m["git_commit"]:
    print(f"  note: this checkout is {head[:12]}, the snapshot {m['git_commit'][:12]}; the schema is migrated forward")
PY
if [[ "$MODE" == docker ]]; then TARGET=/app/data; else TARGET="$ROOT/data"; fi
if (( ! YES )); then
  read -r -p "replace this machine's database and data/artifacts with the bundle ($MODE, paths -> $TARGET)? [y/N] " a
  [[ "$a" == [yY]* ]] || { echo "nothing changed"; exit 1; }
fi

# 2. stop writers (both modes share the compose Postgres), back up
"${COMPOSE[@]}" stop api worker web >/dev/null 2>&1 || true   # (their processes are visible to pgrep too)
if pgrep -f "manage.py (runserver|temporal_worker|run_job)" >/dev/null; then
  echo "stop the local API / worker processes first (make api, make worker)" >&2; exit 1
fi
if [[ "$MODE" == cli ]]; then make infra >/dev/null 2>&1; else "${COMPOSE[@]}" up -d --wait postgres >/dev/null 2>&1; fi
TS="$(date +%Y%m%d-%H%M%S)"
BK="$ROOT/data/backups/pre-restore-$TS"
mkdir -p "$BK/runs"
if [[ -n "$(psql_ -d postgres -c "SELECT 1 FROM pg_database WHERE datname = 'bc'")" ]]; then
  "${COMPOSE[@]}" exec -T postgres pg_dump -U postgres -Fc bc > "$BK/bc.dump"
fi
[[ -d data/artifacts ]] && mv data/artifacts "$BK/artifacts"
for d in data/runs/ablation-*; do [[ -e "$d" ]] && mv "$d" "$BK/runs/"; done
echo "backup of the replaced state: $BK"

# 3. unpack (into data/, same filesystem: moves are instant) and load the database
STAGE="$(mktemp -d "$ROOT/data/.restore-$TS.XXXX")"
trap 'rm -rf "$STAGE"' EXIT
echo "unpacking $(du -h "$BUNDLE" | cut -f1)"
"${DECOMP[@]}" "$BUNDLE" | tar -x -C "$STAGE"
mv "$STAGE/data/artifacts" data/artifacts
mkdir -p data/runs
for d in "$STAGE"/data/runs/ablation-*; do [[ -e "$d" ]] && mv "$d" data/runs/; done
if [[ -f "$STAGE/data/raw/Loan_status_2007-2020Q3.csv" && ! -f data/raw/Loan_status_2007-2020Q3.csv ]]; then
  mkdir -p data/raw && mv "$STAGE/data/raw/Loan_status_2007-2020Q3.csv" data/raw/
fi
echo "loading the database"
psql_ -d postgres -c "DROP DATABASE IF EXISTS bc WITH (FORCE)" -c "CREATE DATABASE bc OWNER bc" >/dev/null
"${COMPOSE[@]}" exec -T postgres pg_restore -U postgres -d bc --no-owner --role=bc --exit-on-error < "$STAGE/db/bc.dump"

# 4. point the stored paths at this machine's data root
ROOTS="$(python3 -c "import json,sys; print('\n'.join(json.loads(sys.argv[1])['data_roots']))" "$MANIFEST")"
while IFS= read -r SRC; do
  [[ -z "$SRC" || "$SRC" == "$TARGET" ]] && continue
  psql_ -d bc -v src="$SRC/" -v dst="$TARGET/" >/dev/null <<'SQL'
SELECT set_config('restore.src', :'src', false), set_config('restore.dst', :'dst', false);
DO $$
DECLARE r record; src text := current_setting('restore.src'); dst text := current_setting('restore.dst');
BEGIN
  FOR r IN SELECT table_name, column_name, data_type FROM information_schema.columns
           WHERE table_schema = 'public' AND data_type IN ('text', 'character varying', 'json', 'jsonb') LOOP
    EXECUTE format('UPDATE %I SET %I = replace(%I::text, %L, %L)::%s WHERE strpos(%I::text, %L) > 0',
                   r.table_name, r.column_name, r.column_name, src, dst,
                   CASE r.data_type WHEN 'character varying' THEN 'text' ELSE r.data_type END,
                   r.column_name, src);
  END LOOP;
END $$;
SQL
  echo "paths: $SRC/ -> $TARGET/"
done <<< "$ROOTS"
if [[ $(id -u) -eq 0 ]]; then  # files must belong to the user the containers / processes run as
  chown -R "${HOST_UID:-1000}:${HOST_GID:-1000}" data/artifacts data/runs/ablation-* 2>/dev/null || true
fi

# 5. migrate, start, verify
if [[ "$MODE" == docker ]]; then
  export HOST_UID="${HOST_UID:-$(id -u)}" HOST_GID="${HOST_GID:-$(id -g)}"
  "${COMPOSE[@]}" up -d --wait api worker web   # the API migrates on start
else
  (cd api && "$ROOT/.venv/bin/python" manage.py migrate --noinput)
fi
MISSING=0; N=0
while IFS= read -r p; do
  [[ -z "$p" ]] && continue
  N=$((N + 1)); local_path="$ROOT/data/${p#"$TARGET"/}"
  [[ -e "$local_path" ]] || { echo "  missing on disk: $p"; MISSING=$((MISSING + 1)); }
done < <(psql_ -d bc -c "SELECT parquet_path FROM datasets_dataset WHERE parquet_path <> '' UNION ALL
                         SELECT fit_dir FROM fits_fit WHERE fit_dir <> '' UNION ALL
                         SELECT run_dir FROM simulations_simulation WHERE run_dir <> ''")
echo "restored: $N stored paths, $MISSING missing on disk$( (( MISSING )) && echo ' (a --no-datasets bundle leaves out loans.parquet)')"
if [[ "$MODE" == docker ]]; then
  echo "console: http://localhost:${WEB_PORT:-8080}"
else
  echo "start the platform: make api, make worker, make web"
fi
echo "backup of what was replaced: $BK"
