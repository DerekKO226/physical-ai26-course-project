param(
    [Parameter(Mandatory)][ValidateScript({[IO.Path]::IsPathFullyQualified($_) -and (Test-Path -LiteralPath $_ -PathType Container)})][string]$Model,
    [Parameter(Mandatory)][ValidatePattern('\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\z')][string]$Tag,
    [ValidateRange(0,[int]::MaxValue)][int]$Seed=85123,
    [ValidateRange(1,10000)][int]$Rounds=8,
    [double]$K=0.003,
    [ValidateSet('public','outer','wide','dim','combo','south')][string]$Condition='public')
. "$PSScriptRoot/../environment.ps1"
if ((Get-FileHash -LiteralPath "$repo/eval/toy_blocks_collection_eval.py").Hash -ne $plan.eval_sha256) {throw 'Evaluation file changed'}
$task=if ($Condition -eq 'public') {'eval/toy_blocks_collection_eval.py'} else {(Resolve-Path -LiteralPath "$PSScriptRoot/../robustness/$Condition.py").Path}
$taskHash=(Get-FileHash -LiteralPath $task).Hash
$config=Get-Content -LiteralPath "$Model/config.json" -Raw | ConvertFrom-Json
if ($config.type -ne 'act') {throw 'Not an ACT checkpoint'}
$weight=(Get-FileHash -LiteralPath "$Model/model.safetensors").Hash

$run="$PSScriptRoot/runs/$Tag"
if (Test-Path -LiteralPath $run) {throw "Run already exists: $run"}
$copy="$run/model"
New-Item -ItemType Directory -Path $copy | Out-Null
Get-ChildItem -LiteralPath $Model -File | Where-Object Name -ne 'config.json' | Copy-Item -Destination $copy
$config | Add-Member -NotePropertyName temporal_ensemble_coeff -NotePropertyValue $K -Force
$config | Add-Member -NotePropertyName n_action_steps -NotePropertyValue 1 -Force
$config | ConvertTo-Json -Depth 100 | Out-File -LiteralPath "$copy/config.json" -NoClobber -Encoding utf8
if ((Get-FileHash -LiteralPath "$copy/model.safetensors").Hash -ne $weight) {throw 'Model copy mismatch'}

$log="$run/run.log"
$cli=@("--task=$task",'--policy_type=lerobot-act','--policy_checkpoint_path',$copy,
    '--device=cuda','--enable_cameras','--headless','--num_envs','4','--eval_rounds',"$Rounds",'--seed',"$Seed",
    '--step_hz','0','--rerender_on_reset','5','--kit_args=--/app/vulkan=false')
Write-Host "Starting evaluation $Tag seed $Seed"
$clock=[Diagnostics.Stopwatch]::StartNew()
& "$root/isaacsim-win/python.bat" "$source/scripts/rollout.py" @cli > $log 2>&1
$code=$LASTEXITCODE
$clock.Stop()
if ($code) {throw "Rollout failed. Check $log"}
$match=Select-String -LiteralPath $log -Pattern 'per-episode log: .*?([0-9]{8}-[0-9]{6}\.jsonl)' | Select-Object -Last 1
if (!$match) {throw "Missing rollout log in $log"}
$data="$run/rollout.jsonl"
[IO.File]::Copy("$repo/outputs/rollout/$($match.Matches[0].Groups[1].Value)",$data,$false)

$rows=@(Get-Content -LiteralPath $data | ForEach-Object {$_ | ConvertFrom-Json})
$header=$rows[0]
if ($rows.Count -ne ($Rounds+1) -or $header.seed -ne $Seed -or $header.num_envs -ne 4 -or $header.episode_length_s -ne 60 -or
    $header.eval_sha256 -ne $taskHash -or $header.num_rerenders_on_reset -ne 5 -or $header.checkpoint -ne $copy) {throw 'Invalid evaluation header or episode count'}
foreach ($i in 1..$Rounds) {
    if ($rows[$i].episode -ne ($i-1) -or $rows[$i].status -notin 'succeeded','failed') {throw "Missing episode $i"}
}
if ((Get-FileHash -LiteralPath "$copy/model.safetensors").Hash -ne $weight) {throw 'Model changed'}

$times=@($rows | Where-Object status -eq 'succeeded' | ForEach-Object {($_.progress.tracked_steps+1)/60} | Sort-Object)
$n=$times.Count
$median=$null
if ($n) {$median=[math]::Round(($times[[math]::Floor(($n-1)/2)]+$times[[math]::Floor($n/2)])/2,3)}
[ordered]@{condition=$Condition;seed=$Seed;rounds=$Rounds;successes=$n;median_success_sim_s=$median;wall_s=[math]::Round($clock.Elapsed.TotalSeconds,1)} |
    ConvertTo-Json | Out-File -LiteralPath "$run/result.json" -NoClobber -Encoding utf8
Get-Content -LiteralPath "$run/result.json"
