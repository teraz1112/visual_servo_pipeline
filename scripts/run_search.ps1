param(
    [string]$Config = "configs/retrieval/two_stage_sample.yaml"
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    python -m src.retrieval_pipeline.two_stage_search --config $Config
}
finally {
    Pop-Location
}

