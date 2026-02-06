$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    python -m pytest tests/smoke -m smoke -q
}
finally {
    Pop-Location
}

