#!/bin/sh
# Extra-seed runs for the variance analysis (seed 42 = the main models in models/).
# TF-IDF + LR is deterministic, so it is not rerun.
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
LOG=../results/seeds/run_seeds.log
mkdir -p ../results/seeds
for s in 2 3 4; do
  ../.venv/bin/python train_bilstm.py --seed $s > ../results/seeds/bilstm_s$s.log 2>&1; echo "bilstm seed $s exit $?" >> $LOG
done
for s in 1 2 3 4; do
  ../.venv/bin/python train_roberta.py --reply_only --seed $s > ../results/seeds/roberta_reply_s$s.log 2>&1; echo "roberta_reply seed $s exit $?" >> $LOG
  ../.venv/bin/python train_roberta.py --seed $s > ../results/seeds/roberta_s$s.log 2>&1; echo "roberta seed $s exit $?" >> $LOG
done
echo "ALL DONE" >> $LOG
