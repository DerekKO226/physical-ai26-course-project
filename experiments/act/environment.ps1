$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
$repo=(Resolve-Path "$PSScriptRoot/../..").Path
$root=$env:ACT_RUNTIME
if (!$root -or !(Test-Path "$root/isaacsim-win/python.bat")) {throw 'Set ACT_RUNTIME to the parent of isaacsim-win'}
$source=Join-Path $PSScriptRoot 'source'
$plan=Get-Content "$PSScriptRoot/protocol.json" -Raw | ConvertFrom-Json
$lab="$repo/dependencies/IsaacLab/source"
$env:PYTHONPATH=(@("$root/sim-python-win-compat","$source/packages/simulator/src") + @(Get-ChildItem -LiteralPath $lab -Directory | Select-Object -ExpandProperty FullName) + @("$root/sim-python-win")) -join ';'
$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:PYTHONUNBUFFERED='1'
Set-Location -LiteralPath $repo
