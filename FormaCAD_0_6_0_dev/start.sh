#!/usr/bin/env sh
# First start installs everything into this folder; later starts open the program at once.
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "First start: installing. This needs the internet and takes a few minutes."
  sh setup.sh
fi
if [ "$#" -eq 0 ]; then set -- --open; fi
exec .venv/bin/python main.py "$@"
