#!/bin/bash
# P0 offline screen on sorting_val (40 eps, not trained on): baseline act_cs_v1 300k, then act_csp_v1 at 100k/200k/300k.
# Templates (true chunks per bin) come from each model's own training set, normalized with its own stats.
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
P=".venv/bin/python notes/act/raw/advanced/latent_shortcut.py"
OFF="--offsets 80,100,120,140"
echo "$(date '+%F %T') baseline cs_v1 300k on sorting_val"
$P outputs/train/act_cs_v1/checkpoints/300000/pretrained_model --root datasets/local/sorting_val --every 1 $OFF --templates outputs/latent/train300k_dec.npz --out outputs/latent/val_cs300k_dec.npz > outputs/latent/probe_val_cs_v1_300000.log 2>&1
grep "^all" outputs/latent/probe_val_cs_v1_300000.log
for N in 100000 200000 300000; do
  d=outputs/train/act_csp_v1/checkpoints/$N/pretrained_model
  until [ -f $d/model.safetensors ] && [ -f $d/../training_state/training_step.json ]; do sleep 120; done; sleep 60
  echo "$(date '+%F %T') csp $N"
  $P $d --root datasets/local/sorting_paired_v1 --every 5 $OFF --out outputs/latent/csp_train${N}_dec.npz > outputs/latent/probe_train_csp_$N.log 2>&1
  grep "^all" outputs/latent/probe_train_csp_$N.log | sed 's/^/train /'
  $P $d --root datasets/local/sorting_val --every 1 $OFF --templates outputs/latent/csp_train${N}_dec.npz --out outputs/latent/val_csp${N}_dec.npz > outputs/latent/probe_val_csp_$N.log 2>&1
  grep "^all" outputs/latent/probe_val_csp_$N.log | sed 's/^/val   /'
done
echo "probe all done"
