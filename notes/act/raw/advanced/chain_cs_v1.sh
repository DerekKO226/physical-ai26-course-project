#!/bin/bash
echo "start $(date '+%F %T')"
cd /c/pai && cmd.exe /c "C:\pai\adv\gen_cs_v1.cmd" > /c/pai/adv/gen_cs_v1.log 2>&1
echo "record exit $? $(date '+%F %T')"
echo "all done"
