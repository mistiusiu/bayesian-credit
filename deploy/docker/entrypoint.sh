#!/bin/sh
# serve      -> seed + migrate + gunicorn API (starts jobs as Temporal workflows; runs none itself)
# seed       -> restore the image's snapshot into an empty database and /app/data (serve does this
#               first; BC_SEED_SNAPSHOT=false skips it): entrypoint.sh seed [--bundle PATH] [--force]
# worker     -> Temporal worker that executes the jobs:  entrypoint.sh worker [--concurrency N]
# run-job    -> run one job in the foreground (debugging): entrypoint.sh run-job <job_id>
# simulate   -> run a run-dir outside the API:  entrypoint.sh simulate <run_dir>
# resume     -> resume a run-dir outside the API: entrypoint.sh resume <run_dir>
# demo       -> seed a synthetic dataset, fit, small simulation (needs a running worker)
set -e
case "$1" in
  serve)
    if [ "${BC_SEED_SNAPSHOT:-true}" != "false" ]; then python manage.py seed_snapshot; fi
    python manage.py migrate --noinput
    python manage.py collectstatic --noinput >/dev/null 2>&1 || true
    exec gunicorn config.wsgi:application \
      --bind 0.0.0.0:${PORT:-8000} \
      --workers ${GUNICORN_WORKERS:-2} --threads ${GUNICORN_THREADS:-4} \
      --timeout ${GUNICORN_TIMEOUT:-600} --access-logfile - --error-logfile -
    ;;
  seed)     shift; python manage.py seed_snapshot "$@" && exec python manage.py migrate --noinput ;;
  worker)   shift; exec python manage.py temporal_worker "$@" ;;
  run-job)  shift; exec python manage.py run_job "$@" ;;
  simulate) shift; exec python -m bayesian_credit.simulation.cli run --run-dir "$@" ;;
  resume)   shift; exec python -m bayesian_credit.simulation.cli resume --run-dir "$@" ;;
  demo)     python manage.py migrate --noinput && exec python manage.py demo ;;
  *)        exec "$@" ;;
esac
