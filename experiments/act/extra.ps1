. "$PSScriptRoot/environment.ps1"
$env:HF_LEROBOT_HOME="$PSScriptRoot/repair/datasets"
foreach ($region in 'left','right','wide') {
    $folder="$PSScriptRoot/repair/$region"
    if (Test-Path "$folder/accepted.json") {continue}
    $seed=@{left=101111;right=102181;wide=103217}[$region]
    $attempts=if ($region -eq 'wide') {8} else {12}
    $env:ACT_V6_REGION=$region
    New-Item -ItemType Directory -Path $folder | Out-Null
    $name="v6-$region"
    $cli=@('--task','HCIS-ToyBlocksCollection-SingleArm-v0','--num_envs','4','--device','cuda','--enable_cameras','--headless','--record','--use_lerobot_recorder','--num_demos',$attempts,'--lerobot_dataset_repo_id',"local-validation/$name",'--seed',$seed,'--step_hz','240','--dataset_file',"$env:HF_LEROBOT_HOME/$name.hdf5",'--kit_args=--/app/vulkan=false')
    foreach ($setting in $plan.sm_constants) {$cli+=@('--sm_const',$setting)}
    $cli|ConvertTo-Json|Out-File "$folder/args.json" -NoClobber
    Write-Host "Recording $name seed $seed, $attempts attempts"
    & "$root/isaacsim-win/python.bat" "$PSScriptRoot/repair/record.py" @cli > "$folder/record.log" 2>&1
    if ($LASTEXITCODE -ne 0) {throw "Recording failed in $folder"}
    $log=Get-Content "$folder/record.log" -Raw
    $saved=[regex]::Matches($log,"\[Data Usage\]\d+/$attempts success\.").Count
    if (!$log.Contains("Completed all $attempts episodes.") -or !$saved -or $saved -gt $attempts) {throw "Check recording in $folder"}
    $info=Get-Content "$env:HF_LEROBOT_HOME/local-validation/$name/meta/info.json" -Raw|ConvertFrom-Json
    if ($info.total_episodes -ne $saved -or $info.total_frames -ne 2275*$saved -or $info.fps -ne 60) {throw "Dataset mismatch in $folder"}
    [ordered]@{name=$name;seed=$seed;attempts=$attempts;accepted=$saved;frames=$info.total_frames}|ConvertTo-Json|Out-File "$folder/accepted.json" -NoClobber
    Write-Host "Saved $saved of $attempts"
}
