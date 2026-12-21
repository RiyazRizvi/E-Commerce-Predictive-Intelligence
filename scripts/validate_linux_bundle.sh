#!/usr/bin/env bash
# Validate the deployment bundle on the TARGET platform (linux/amd64, what Vercel runs) from an Apple-Silicon Mac, using Docker emulation.
# 1) installs the pinned requirements exactly as the deployment would (no pyarrow), 2) measures the installed size, 3) runs scripts/verify_bundle.py.
# Needs: build/vercel-backend (python scripts/stage_vercel.py backend) and build/validation/parity_reference.json (python scripts/make_parity_reference.py).
set -euo pipefail
cd "$(dirname "$0")/.."
docker run --rm --platform linux/amd64 -v "$PWD/build:/build:ro" -v "$PWD/scripts:/scripts:ro" python:3.12-slim bash -c '
  set -e
  uname -m; python --version
  pip install --quiet --no-cache-dir --target /bundle -r /build/vercel-backend/requirements.txt
  echo "installed dependency size (MB, as installed incl. .pyc):"; du -sm /bundle | cut -f1
  find /bundle -name "*.pyc" -delete; echo "installed dependency size without .pyc (MB):"; du -sm /bundle | cut -f1
  echo "largest packages (MB):"; du -sm /bundle/* | sort -rn | head -8
  test ! -d /bundle/pyarrow && echo "pyarrow present: no"
  cp -r /build/vercel-backend /app
  echo "application files (code + models + runtime snapshot) MB:"; du -sm /app | cut -f1
  pip install --quiet --no-cache-dir --target /tools httpx2 >/dev/null 2>&1
  PYTHONPATH=/bundle:/tools PYTHONDONTWRITEBYTECODE=1 python -W ignore /scripts/verify_bundle.py /app /build/validation/parity_reference.json
'
