#!/bin/bash
# sim.sh LOG ARGS... : one Windows simulator run
L=$1; shift; cd /c/pai && cmd.exe /c "C:\\pai\\sim.cmd $*" > /c/pai/adv/$L.log 2>&1 < /dev/null; echo "exit $?"
