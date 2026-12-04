#!/bin/bash
cd /mlsteam/lab/sarcopenia_qaoa && source .venv/bin/activate
while pgrep -f "examples/run_partB.py" > /dev/null; do sleep 60; done
cp prereg_out/run_partB_B14.py examples/run_partB.py
for s in $(seq 11 22); do QUICK=1 PRETEND_SEED=$s OUT_DIR=prereg_out/null14_$s python examples/run_partB.py > prereg_out/null14_$s.txt 2>&1; done
OUT_DIR=prereg_out/pretest_B14 python examples/run_partB.py > prereg_out/partB14_full_pretest.txt 2>&1
