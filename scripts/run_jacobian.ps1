param(
    [string]$Config = "configs/servo/rabbit_rgb_sample.yaml",
    [string]$Target = ""
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    if ([string]::IsNullOrWhiteSpace($Target)) {
        python -m src.servo_pipeline.jacobian_builder --config $Config
    } else {
        python -m src.servo_pipeline.jacobian_builder --config $Config --target $Target
    }
}
finally {
    Pop-Location
}

