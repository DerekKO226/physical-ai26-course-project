#!/bin/bash
# usage: watch_chain.sh CHAIN_LOG CHAIN_PID RUN : exit when RUN ends, any sim fails, the chain dies, or nothing is written for 25 min
C=$1; P=$2; R=$3
while :; do
  grep -q "end $R exit" $C && { echo "DONE $R"; break; }
  grep -q "end .*exit=[1-9]\|Traceback" $C && { echo FAILURE; break; }
  kill -0 $P 2>/dev/null || { echo "CHAIN GONE"; break; }
  s=$(grep -o " start [a-z0-9_]*_s[0-9]*$" $C | tail -1 | awk '{print $2}')
  t=$(stat -c %Y $C); f=/c/pai/adv/$s.log
  [ -n "$s" ] && [ -f $f ] && u=$(stat -c %Y $f) && [ $u -gt $t ] && t=$u
  [ $(( $(date +%s) - t )) -gt 1500 ] && { echo "STALE $s"; break; }
  sleep 30
done
date; tail -12 $C
