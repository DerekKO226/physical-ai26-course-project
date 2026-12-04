@echo off
rem Windows equivalent of scripts/sim_env.sh: run a simulator script from the repo root.
rem Usage: C:\pai\sim.cmd scripts\datagen\generate.py --task ... 
set ACCEPT_EULA=Y
set OMNI_KIT_ACCEPT_EULA=YES
set PRIVACY_CONSENT=Y
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set HF_LEROBOT_HOME=C:\pai\physical-ai26-course-project\datasets
cd /d C:\pai\physical-ai26-course-project
.venv-sim\Scripts\python.exe %*
