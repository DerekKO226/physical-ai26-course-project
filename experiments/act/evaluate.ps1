param([Parameter(Mandatory)][ValidateSet('te01','avg01','avg003','edges','late')][string]$Variant,
      [ValidateSet('wide','outer','dim','public','left','right')][string]$Condition='public',
      [ValidateSet('development','test','confirmation','focused')][string]$Phase='test')
. "$PSScriptRoot/environment.ps1"
if ((Get-FileHash "$repo/eval/toy_blocks_collection_eval.py").Hash -ne $plan.eval_sha256) {throw 'Check evaluator hash and LF line endings'}
if ($Phase -eq 'test' -or ($Phase -eq 'development' -and $Condition -eq 'public')) {
    if ($Condition -ne 'public') {throw 'Only the public task is used for test'}
    $seeds=$plan.eval_seeds
    $rounds=$plan.eval_rounds
    if ($Phase -eq 'development') {
        $dev=Get-Content "$PSScriptRoot/variants.json" -Raw | ConvertFrom-Json
        $seeds=@($dev.validation_seed)
        $rounds=$dev.validation_trials
    }
    $base="$PSScriptRoot/$Phase/$Variant"
} else {
    $file='plan'
    $key=$Phase
    if ($Phase -eq 'focused') {$file='corner-short'; $key='confirmation'}
    $stress=Get-Content "$PSScriptRoot/robustness/$file.json" -Raw|ConvertFrom-Json
    $seeds=@($stress.$key.$Condition)
    if (!$seeds[0]) {throw 'Unknown combination'}
    $rounds=$stress.($key+'_rounds')
    $base="$PSScriptRoot/robustness/$Phase/$Condition/$Variant"
}
$model="$PSScriptRoot/$Variant/pretrained_model"
$weight=(Get-FileHash "$model/model.safetensors").Hash
$config=Get-Content "$model/config.json" -Raw | ConvertFrom-Json
$coeff=if ($Variant -in 'te01','avg01') {0.01} else {0.003}
if ($config.temporal_ensemble_coeff -ne $coeff -or $config.n_action_steps -ne 1 -or $config.chunk_size -ne 100) {throw 'Inference mode changed'}
$task=if ($Condition -eq 'public') {'eval/toy_blocks_collection_eval.py'} else {"$PSScriptRoot/robustness/$Condition.py"}
$evalHash=(Get-FileHash $task).Hash
Write-Host "$Variant $Phase $Condition $rounds"
$results=@()
$positions=[System.Collections.Generic.HashSet[string]]::new()
foreach ($seed in $seeds) {
    $folder="$base/seed-$seed"
    $data="$folder/rollout.jsonl"
    if (!(Test-Path $data)) {
        if (!(Test-Path $folder)) {New-Item -ItemType Directory -Path $folder | Out-Null}
        $log="$folder/run-$(Get-Date -Format yyyyMMdd-HHmmss).log"
        Write-Host "Starting evaluation seed $seed"
        $cli=@("--task=$task",'--policy_type=lerobot-act','--policy_checkpoint_path',$model,
            '--device=cuda','--enable_cameras','--headless','--num_envs','4','--eval_rounds',"$rounds",'--seed',"$seed",
            '--step_hz','0','--rerender_on_reset','5','--kit_args=--/app/vulkan=false')
        & "$root/isaacsim-win/python.bat" "$source/scripts/rollout.py" @cli > $log 2>&1
        if ($LASTEXITCODE) {throw "Rollout failed. Check $log"}
        $match=Select-String -LiteralPath $log -Pattern 'per-episode log: .*?([0-9]{8}-[0-9]{6}\.jsonl)'|Select-Object -Last 1
        if (!$match) {throw "Missing rollout log in $log"}
        $dataPath="$repo/outputs/rollout/$($match.Matches[0].Groups[1].Value)"
    } else { $dataPath=$data }
    $rows=@(Get-Content -LiteralPath $dataPath | ForEach-Object {$_ | ConvertFrom-Json})
    $header=$rows[0]
    if ($rows.Count -ne ($rounds+1) -or $header.seed -ne $seed -or $header.num_envs -ne 4 -or $header.episode_length_s -ne 60 -or
        $header.eval_sha256 -ne $evalHash -or $header.num_rerenders_on_reset -ne 5 -or $header.checkpoint -ne $model) {throw "Invalid evaluation header or episode count $seed"}
    foreach ($i in 1..$rounds) {
        if ($rows[$i].episode -ne ($i-1) -or $rows[$i].status -notin 'succeeded','failed') {throw "Missing episode at $seed/$i"}
        $null=$positions.Add(($rows[$i].factors.object_position | ConvertTo-Json -Depth 6 -Compress))
    }
    if ((Get-FileHash "$model/model.safetensors").Hash -ne $weight) {throw 'Model changed'}
    if ($dataPath -ne $data) { [IO.File]::Copy($dataPath,$data,$false) }
    $hits=@($rows|Where-Object status -eq 'succeeded').Count
    $results+=[pscustomobject]@{seed=$seed;successes=$hits;episodes=$rounds}
    Write-Host "Seed $seed succeeded $hits/$rounds"
}
$total=($results | Measure-Object -Property successes -Sum).Sum
$trials=$rounds*$seeds.Count
$summary="$base/summary.json"
if (!(Test-Path $summary)) {
    [ordered]@{checkpoint_sha256=$weight;results=$results;successes=$total;trials=$trials;unique_positions=$positions.Count;success_rate=$total/$trials} |
        ConvertTo-Json -Depth 6 | Out-File $summary -NoClobber -Encoding utf8
}
Get-Content $summary
