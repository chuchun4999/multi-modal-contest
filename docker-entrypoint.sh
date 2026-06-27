#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -eq 0 ]]; then
    set -- python3.10 /app/runpod_job.py
elif [[ "${1:0:1}" == "-" ]]; then
    set -- python3.10 /app/runpod_job.py "$@"
fi

exec "$@"
