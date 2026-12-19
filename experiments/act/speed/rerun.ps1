param(
    [Parameter(Mandatory)][ValidateSet('pilot32','pilot50','audit','blind','long','outer32','fresh','replay','series')][string]$Stage,
    [Parameter(Mandatory)][ValidateSet('m1360','mean678','fix19')][string]$Model,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$rows = Import-Csv "$PSScriptRoot/episodes.csv" | Where-Object { $_.stage -eq $Stage -and $_.model -eq $Model }
if (!$rows) { throw "No archived rows for $Stage $Model" }
foreach ($batch in ($rows | Group-Object condition,seed)) {
    $r = $batch.Group[0]
    $tag = "$Stage-$Model-$($r.condition)-s$($r.seed)"
    if ($DryRun) { Write-Host "$tag $($batch.Count)"; continue }
    & pwsh -NoProfile -File "$PSScriptRoot/evaluate.ps1" -Model "$PSScriptRoot/$Model/pretrained_model" -Tag $tag -Condition $r.condition -Seed $r.seed -Rounds $batch.Count
    if ($LASTEXITCODE) { throw "Batch failed: $tag" }
}
