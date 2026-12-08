#!/bin/bash
# Chain 25 (2026-12-08): green grasp tolerance, v4 (green descends 7 cm) vs v5 (green 6 cm = v3b depth), green grasp
# target shifted 1.2 cm in +-x / +-y, 16 eps each; then v5 diagnose 32 eps without shift.
cd /c/pai
while read t; do
  [ -z "$t" ] && continue
  echo "$(date -u +%T) start $t"
  cmd.exe /c "C:\pai\tol5\\$t.cmd" > /c/pai/tol5/$t.log 2>&1 < /dev/null
  echo "$(date -u +%T) end $t exit=$? $(grep -a 'success [0-9]*/' /c/pai/tol5/$t.log | tail -1)"
done < /c/pai/tol5/order_rest.txt
echo "$(date -u +%T) all done"
