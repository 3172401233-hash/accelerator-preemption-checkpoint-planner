#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "== Python compile =="
python3 -m py_compile checkpoint_planner/*.py tests/*.py

echo "== Unit tests =="
python3 -m unittest discover -s tests -v

echo "== Double-preemption drill (strict) =="
python3 -m checkpoint_planner --strict

echo "== Repeated cycles (strict) =="
python3 -m checkpoint_planner --cycles 4 --strict >/tmp/accelerator-checkpoint-cycles.txt
tail -8 /tmp/accelerator-checkpoint-cycles.txt

echo "== Fleet budget isolation (strict) =="
python3 -m checkpoint_planner --fleet --strict

echo "All checks passed."
