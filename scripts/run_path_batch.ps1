param(
    [string]$Config = "configs/path/sample_batch.yaml"
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    python -m src.servo_pipeline.path_batch --config $Config
}
finally {
    Pop-Location
}

