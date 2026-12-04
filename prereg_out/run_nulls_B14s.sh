#!/bin/bash
cd /mlsteam/lab/sarcopenia_qaoa && source .venv/bin/activate && export PYTHONPATH=src
QUICK=1 PRETEND_SEED=11 OUT_DIR=prereg_out/null14s_11b python examples/run_partB.py > prereg_out/null14s_11b.txt 2>&1
for s in $(seq 11 22); do QUICK=1 PRETEND_SEED=$s OUT_DIR=prereg_out/null14s_$s python examples/run_partB.py > prereg_out/null14s_$s.txt 2>&1; done
OUT_DIR=prereg_out/pretest_B14s python examples/run_partB.py > prereg_out/partB14s_full_pretest.txt 2>&1
