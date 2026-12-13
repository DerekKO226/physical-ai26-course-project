# Extract the exact v6 simulator and two entry points without switching branches.
$ErrorActionPreference='Stop'
$repo=(Resolve-Path "$PSScriptRoot/../..").Path
$src="$PSScriptRoot/source"
$plan=Get-Content "$PSScriptRoot/protocol.json" -Raw | ConvertFrom-Json
if (Test-Path $src) {throw 'Use a fresh directory. source already exists.'}
$assets=Resolve-Path "$repo/packages/simulator/assets"
git -C $repo fetch --no-tags origin $plan.source
if ($LASTEXITCODE) {throw 'Could not fetch pinned ACT-Eric revision'}
New-Item -ItemType Directory -Path $src | Out-Null
git -C $repo -c core.autocrlf=false archive --format=tar -o "$src/v6.tar" $plan.source packages/simulator/src scripts/rollout.py scripts/datagen/generate.py
if ($LASTEXITCODE) {throw 'Archive failed'}
tar -xf "$src/v6.tar" -C $src
if ($LASTEXITCODE) {throw 'Extraction failed'}
New-Item -ItemType Junction -Path "$src/packages/simulator/assets" -Target $assets.Path | Out-Null
