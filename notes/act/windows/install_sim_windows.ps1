# Windows-native simulator environment (Isaac Sim 5.1.0 + Isaac Lab + LeIsaac + LeRobot + packages/simulator).
# Mirrors scripts/install_sim_host.sh; versions constrained by requirements-sim.txt (Linux-only lines removed).
$ErrorActionPreference = "Stop"
$env:ACCEPT_EULA = "Y"; $env:OMNI_KIT_ACCEPT_EULA = "YES"; $env:PRIVACY_CONSENT = "Y"
$env:UV_LINK_MODE = "copy"
$Root = "C:\pai\physical-ai26-course-project"
$IL = "$Root\dependencies\IsaacLab\source"
$Py = "$Root\.venv-sim\Scripts\python.exe"
$C = "C:\pai\constraints-sim-windows.txt"
$Idx = @("--index-strategy", "unsafe-best-match", "--extra-index-url", "https://pypi.nvidia.com", "--extra-index-url", "https://download.pytorch.org/whl/cu128")
Set-Location $Root
if (-not (Test-Path $Py)) { uv venv .venv-sim --python 3.11 --seed --prompt simulator }
Write-Host "== torch (cu128) =="
uv pip install --python $Py @Idx -c $C "torch==2.7.0" "torchvision==0.22.0"
if ($LASTEXITCODE) { throw "torch failed" }
Write-Host "== Isaac Sim 5.1.0 =="
uv pip install --python $Py @Idx -c $C "isaacsim[all,extscache]==5.1.0"
if ($LASTEXITCODE) { throw "isaacsim failed" }
Write-Host "== Isaac Lab (editable) =="
uv pip install --python $Py @Idx -c $C -e "$IL\isaaclab" -e "$IL\isaaclab_assets" -e "$IL\isaaclab_tasks"
if ($LASTEXITCODE) { throw "isaaclab failed" }
uv pip install --python $Py --no-deps -e "$IL\isaaclab_contrib" -e "$IL\isaaclab_mimic" -e "$IL\isaaclab_rl"
if ($LASTEXITCODE) { throw "isaaclab extras failed" }
Write-Host "== LeIsaac, LeRobot, packages/simulator =="
uv pip install --python $Py @Idx -c $C -e "$Root\packages\simulator"
if ($LASTEXITCODE) { throw "simulator failed" }
Write-Host "== Import check =="
& $Py -c "import importlib.metadata as md; [print(f'{n:10s} {md.version(n)}') for n in ('isaacsim','isaaclab','leisaac','lerobot','simulator','torch','numpy')]; import torch; print('torch CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
Write-Host "DONE"
