param(
    [string]$Config = "configs/servo/ibvs_step_sample.yaml"
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    python -m src.servo_pipeline.ibvs_runner --config $Config
}
finally {
    Pop-Location
}

