#!/bin/bash
# Reproduce the paper from scratch: data -> preprocessing -> training (3 seeds, with and without the loop)
# -> test-set evaluation -> numbers and figures.
# Usage: bash scripts/reproduce.sh [--from data|train|eval|paper]
# Every step is skipped when its output exists. Training one run takes about 2 h on an RTX 5070.
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python}
FROM=data; [ "${1:-}" = "--from" ] && FROM=${2:?}
DATA=data/data_flair
COMMON="--wave --pred x0 --deep 128 --lr-end 1e-5 --patch 96,240,240 --steps 50000 --stop-at 25000 \
        --probe-every 2500 --ddim 5 --ddpm 1,5,25 --out runs/v2"

if [ "$FROM" = data ]; then
  $PY prep/download_wmh.py data/WMH                  # MICCAI WMH 2017 from DataverseNL (CC BY-NC 4.0), SHA-1 checked
  $PY prep/wmh.py data/WMH $DATA                      # 1 mm in-plane, head mask from T1, split from prep/wmh2017.csv
  FROM=train
fi

if [ "$FROM" = train ]; then
  for s in 42 43 44; do
    $PY wmh.py train --place dec8 --loops 4 --step-aware --seed $s $COMMON   # ours
    $PY wmh.py train --place none --seed $s $COMMON                          # same model without the loop
  done
  FROM=eval
fi

if [ "$FROM" = eval ]; then
  $PY tools/paper_eval.py --quick --skip-meddpm-all --out runs/paper_quick   # 2 cases, checks that everything loads
  $PY tools/paper_eval.py                                                    # 2-3 h; results in runs/paper/
  FROM=paper
fi

if [ "$FROM" = paper ]; then
  $PY paper/make_numbers.py runs/paper/test_scores.csv runs/paper/bench.csv paper/numbers.tex
  $PY paper/fig2_qualitative.py $DATA runs/paper paper/fig2_qualitative.pdf
  $PY paper/fig3_cost_steps.py runs/paper/test_scores.csv runs/paper/bench.csv paper/fig3_cost_steps.pdf
fi
echo "done"
