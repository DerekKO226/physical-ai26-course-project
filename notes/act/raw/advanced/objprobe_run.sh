#!/bin/bash
# object_probe.py (P1 / P2, exp log 12.22) for the frozen towers, CPU. Ends with "objprobe finished".
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
export CUDA_VISIBLE_DEVICES=""
for t in resnet18 dinov2_s; do
  echo "$(TZ=Asia/Taipei date '+%F %T') extract $t"
  .venv/bin/python notes/act/raw/advanced/object_probe.py extract --tower $t 2>&1 | grep -v -i warn
  echo "$(TZ=Asia/Taipei date '+%F %T') fit $t"
  .venv/bin/python notes/act/raw/advanced/object_probe.py fit --tower $t 2>&1 | grep -v -i warn
done
echo "$(TZ=Asia/Taipei date '+%F %T') objprobe finished"
