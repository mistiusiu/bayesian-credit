#!/usr/bin/env bash
# Snapshot the platform into one compressed bundle that scripts/restore.sh brings back on any machine,
# so finished studies (a full ablation run takes hours) never need re-running (docs/REPRODUCE.md).
#
#   scripts/snapshot.sh <docker|cli> [--out DIR] [--with-checkpoints] [--with-raw] [--no-datasets] [--force]
#
#   docker | cli     how this machine runs the platform; both keep the database in the compose
#                    `postgres` service and the files in ./data (cli starts `make infra` if needed)
#   --out DIR        where the bundle goes (default data/snapshots)
#   --with-checkpoints  also bundle simulation checkpoints/ (only needed to resume an unfinished run)
#   --with-raw       also bundle data/raw/Loan_status_2007-2020Q3.csv (1.8 GB; otherwise download it)
#   --no-datasets    leave out the datasets' loans.parquet (pages still show; new fits on them fail)
#   --force          snapshot even while a job is queued or running (its files may be half-written)
#
# Writes bayesian-credit-<host>-<YYYYmmdd-HHMMSS>.tar.zst (.tar.gz without zstd) and a .sha256 holding:
#   MANIFEST.json          commit, versions, the data roots the database's paths start with, counts, sizes
#   db/bc.dump             pg_dump -Fc of the application database (datasets, fits, simulations, jobs, reviews)
#   data/artifacts/        dataset parquet, fits, simulation run directories, job logs
#   data/runs/ablation-*   study results (state.json, results.*, RESULTS.md, PDFs) and their logs
# Temporal's databases are not bundled: every job in a snapshot has finished, and a restored
# platform starts with a fresh Temporal.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() { sed -n '2,23p' "$0"; exit 2; }
MODE="${1:-}"; [[ $# -gt 0 ]] && shift
case "$MODE" in docker|cli) ;; *) usage ;; esac
OUT="$ROOT/data/snapshots"; CHECKPOINTS=0; RAW=0; DATASETS=1; FORCE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$(mkdir -p "$2" && cd "$2" && pwd)"; shift 2 ;;
    --with-checkpoints) CHECKPOINTS=1; shift ;;
    --with-raw) RAW=1; shift ;;
    --no-datasets) DATASETS=0; shift ;;
    --force) FORCE=1; shift ;;
    *) usage ;;
  esac
done
mkdir -p "$OUT"
COMPOSE=(docker compose -f deploy/docker/docker-compose.yml)
psql_() { "${COMPOSE[@]}" exec -T postgres psql -U postgres -d bc -v ON_ERROR_STOP=1 -At "$@"; }

if [[ "$MODE" == cli ]]; then make infra >/dev/null 2>&1; else "${COMPOSE[@]}" up -d --wait postgres >/dev/null 2>&1; fi

ACTIVE="$(psql_ -c "SELECT
  (SELECT count(*) FROM common_job WHERE status IN ('queued','running')) +
  (SELECT count(*) FROM simulations_simulation WHERE status IN ('queued','running','paused','awaiting_review'))")"
if (( ACTIVE > 0 && ! FORCE )); then
  echo "$ACTIVE job(s) or simulation(s) are still active; wait for them (or --force)" >&2; exit 1
fi

TS="$(date +%Y%m%d-%H%M%S)"
NAME="bayesian-credit-$(hostname -s)-$TS"
STAGE="$(mktemp -d "$OUT/.$NAME.XXXX")"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/db"
echo "dumping the application database"
"${COMPOSE[@]}" exec -T postgres pg_dump -U postgres -Fc bc > "$STAGE/db/bc.dump"

PATHS=(data/artifacts)
for d in data/runs/ablation-*; do [[ -e "$d" ]] && PATHS+=("$d"); done
(( RAW )) && PATHS+=(data/raw/Loan_status_2007-2020Q3.csv)
EXCLUDES=()  # same patterns for tar and du
(( CHECKPOINTS )) || EXCLUDES+=(--exclude=checkpoints)
(( DATASETS )) || EXCLUDES+=(--exclude=loans.parquet)

python3 - "$STAGE/MANIFEST.json" "$ROOT" "$MODE" "$CHECKPOINTS" "$RAW" "$DATASETS" "$TS" "${PATHS[@]}" <<'PY'
import json, os, socket, subprocess, sys
out, root, mode, ck, raw, ds, ts, *paths = sys.argv[1:]
excl = ([] if ck == "1" else ["--exclude=checkpoints"]) + ([] if ds == "1" else ["--exclude=loans.parquet"])

def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=root).stdout.strip()

def counts():
    q = ("SELECT 'datasets', status, count(*) FROM datasets_dataset GROUP BY status UNION ALL "
         "SELECT 'fits', status, count(*) FROM fits_fit GROUP BY status UNION ALL "
         "SELECT 'simulations', status, count(*) FROM simulations_simulation GROUP BY status")
    rows = sh("docker", "compose", "-f", "deploy/docker/docker-compose.yml", "exec", "-T", "postgres",
              "psql", "-U", "postgres", "-d", "bc", "-At", "-F", "\t", "-c", q)
    c = {}
    for line in rows.splitlines():
        kind, status, n = line.split("\t")
        c.setdefault(kind, {})[status] = int(n)
    return c

manifest = {
    "format": 1,
    "created_at": ts,
    "host": socket.gethostname(),
    "mode": mode,
    "git_commit": sh("git", "rev-parse", "HEAD") or None,
    # every root the database's absolute paths may start with; restore.sh rewrites them to its own
    "data_roots": ["/app/data", os.path.join(root, "data")],
    "options": {"checkpoints": ck == "1", "raw_csv": raw == "1", "dataset_parquet": ds == "1"},
    "contents": {p: int((sh("du", "-sb", *excl, p).split() or ["0"])[0]) for p in paths},
    "counts": counts(),
    "studies": sorted(os.path.basename(p) for p in paths if "/runs/ablation-" in p),
}
json.dump(manifest, open(out, "w"), indent=1)
PY

if command -v zstd >/dev/null; then EXT=tar.zst; COMP=(zstd -T0 -3 -q); else EXT=tar.gz; COMP=(gzip -6); fi
BUNDLE="$OUT/$NAME.$EXT"
SIZE="$(du -sbc "${EXCLUDES[@]}" "${PATHS[@]}" | tail -1 | cut -f1)"
FREE="$(df -B1 --output=avail "$OUT" | tail -1)"
(( FREE > SIZE )) || { echo "not enough space in $OUT: need about $((SIZE / 2**30)) GiB" >&2; exit 1; }
echo "bundling $(( SIZE / 2**20 )) MiB (before compression) into $BUNDLE"
tar -c "${EXCLUDES[@]}" -C "$STAGE" MANIFEST.json db -C "$ROOT" "${PATHS[@]}" | "${COMP[@]}" > "$BUNDLE.part"
mv "$BUNDLE.part" "$BUNDLE"
(cd "$OUT" && sha256sum "$(basename "$BUNDLE")" > "$(basename "$BUNDLE").sha256")
echo "snapshot: $BUNDLE ($(du -h "$BUNDLE" | cut -f1))"
python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print('  commit', m['git_commit']); [print(f'  {k}: {v}') for k,v in m['counts'].items()]" "$STAGE/MANIFEST.json"
echo "restore on another machine: scripts/restore.sh $(basename "$BUNDLE") <docker|cli>"
