param(
    [string]$Manifest = "third_party/sources.lock"
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    if (-not (Test-Path $Manifest)) {
        throw "Manifest not found: $Manifest"
    }

    $raw = Get-Content $Manifest -Raw
    if ([string]::IsNullOrWhiteSpace($raw)) {
        Write-Host "Manifest is empty. Nothing to install."
        exit 0
    }

    $items = $raw | ConvertFrom-Json
    if ($items.Count -eq 0) {
        Write-Host "No third-party sources declared."
        exit 0
    }

    foreach ($item in $items) {
        $name = $item.name
        $repo = $item.repo
        $commit = $item.commit
        $dest = Join-Path "third_party" $name

        if (Test-Path $dest) {
            Write-Host "Skip existing: $dest"
            continue
        }

        git clone $repo $dest
        Push-Location $dest
        try {
            if ($commit) {
                git checkout $commit
            }
        }
        finally {
            Pop-Location
        }

        if (Test-Path (Join-Path $dest ".git")) {
            Remove-Item -Recurse -Force (Join-Path $dest ".git")
        }
        Write-Host "Installed third_party/$name (nested .git removed)."
    }
}
finally {
    Pop-Location
}

