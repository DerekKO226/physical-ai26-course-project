#!/bin/bash
# Chain 27 (2026-12-08): v6 = v4short + green grasp target -x 0.6 cm; diagnose 32 eps + tolerance +-x 1.2 cm
cd /c/pai
while read t; do
  [ -z "$t" ] && continue
  echo "$(date -u +%T) start $t"
  cmd.exe /c "C:\pai\tol6\\$t.cmd" > /c/pai/tol6/$t.log 2>&1 < /dev/null
  echo "$(date -u +%T) end $t exit=$? $(grep -a 'success [0-9]*/' /c/pai/tol6/$t.log | tail -1)"
done < /c/pai/tol6/order.txt
echo "$(date -u +%T) all done"
