. "$PSScriptRoot/environment.ps1"
if ($plan.sm_constants.Count -ne 5) {throw 'Missing v6 constants'}
$env:HF_LEROBOT_HOME="$PSScriptRoot/datasets"
$batchRoot="$PSScriptRoot/batches"
if (!(Test-Path $batchRoot)) {New-Item -ItemType Directory -Path $batchRoot | Out-Null}
[int]$count=0
$completed=@(Get-ChildItem $batchRoot -Recurse -Filter accepted.json | ForEach-Object {Get-Content $_.FullName -Raw|ConvertFrom-Json})
$count=[int](($completed | Measure-Object -Property accepted -Sum).Sum)
while ($count -lt $plan.goal) {
    $index=1
    while (Test-Path "$batchRoot/b$index") {$index++}
    $seed=81000+17*$index
    $remaining=[int]$plan.goal-$count
    $parallel=[Math]::Min(4,$remaining)
    $attempts=[int]([Math]::Min(5,[Math]::Floor($remaining/$parallel))*$parallel)
    $folder=New-Item -ItemType Directory -Path "$batchRoot/b$index"
    $name="v6-b$index"
    $cli=@('--task','HCIS-ToyBlocksCollection-SingleArm-v0','--num_envs',$parallel,'--device','cuda','--enable_cameras','--headless','--record','--use_lerobot_recorder','--num_demos',$attempts,'--lerobot_dataset_repo_id',"local-validation/$name",'--seed',$seed,'--step_hz','240','--dataset_file',"$PSScriptRoot/datasets/$name.hdf5",'--kit_args=--/app/vulkan=false')
    foreach ($setting in $plan.sm_constants) {$cli+=@('--sm_const',$setting)}
    $cli | ConvertTo-Json | Out-File "$folder/args.json" -NoClobber
    Write-Host "Recording $name seed $seed, $attempts attempts, $count already saved"
    & "$root/isaacsim-win/python.bat" "$source/scripts/datagen/generate.py" @cli > "$folder/record.log" 2>&1
    if ($LASTEXITCODE -ne 0) {throw "Recording failed in $folder"}
    $log=Get-Content "$folder/record.log" -Raw
    $saved=[regex]::Matches($log,"\[Data Usage\]\d+/$attempts success\.").Count
    if (!$log.Contains("Completed all $attempts episodes.") -or !$saved -or $saved -gt $attempts) {throw "Check recording in $folder"}
    $info=Get-Content "$env:HF_LEROBOT_HOME/local-validation/$name/meta/info.json" -Raw|ConvertFrom-Json
    if ($info.total_episodes -ne $saved -or $info.total_frames -ne 2275*$saved -or $info.fps -ne 60) {throw "Dataset mismatch in $folder"}
    $count+=$saved
    [ordered]@{name=$name;seed=$seed;attempts=$attempts;accepted=$saved;frames=$info.total_frames;cumulative=$count}|ConvertTo-Json|Out-File "$folder/accepted.json" -NoClobber
    Write-Host "Saved $saved of $attempts. Total $count."
}
