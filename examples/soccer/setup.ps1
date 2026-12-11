param(
    [switch]$IncludeSamples
)

$ErrorActionPreference = "Stop"

$dataDirectory = Join-Path $PSScriptRoot "data"
New-Item -ItemType Directory -Force -Path $dataDirectory | Out-Null

$downloads = @(
    @{ Name = "football-ball-detection.pt"; Id = "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V" },
    @{ Name = "football-player-detection.pt"; Id = "17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q" },
    @{ Name = "football-pitch-detection.pt"; Id = "1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf" }
)

if ($IncludeSamples) {
    $downloads += @(
        @{ Name = "0bfacc_0.mp4"; Url = "https://huggingface.co/datasets/dbal0503/Bundesliga/resolve/main/Bundesliga/Clips/0bfacc_0.mp4" },
        @{ Name = "2e57b9_0.mp4"; Url = "https://huggingface.co/datasets/dbal0503/Bundesliga/resolve/main/Bundesliga/Clips/2e57b9_0.mp4" },
        @{ Name = "08fd33_0.mp4"; Url = "https://huggingface.co/datasets/dbal0503/Bundesliga/resolve/main/Bundesliga/Clips/08fd33_0.mp4" },
        @{ Name = "573e61_0.mp4"; Url = "https://huggingface.co/datasets/dbal0503/Bundesliga/resolve/main/Bundesliga/Clips/573e61_0.mp4" },
        @{ Name = "121364_0.mp4"; Url = "https://huggingface.co/datasets/dbal0503/Bundesliga/resolve/main/Bundesliga/Clips/121364_0.mp4" }
    )
}

$gdown = Get-Command gdown -ErrorAction SilentlyContinue
foreach ($download in $downloads) {
    $target = Join-Path $dataDirectory $download.Name
    if ((Test-Path -LiteralPath $target) -and (Get-Item -LiteralPath $target).Length -gt 0) {
        Write-Output "Already present: $($download.Name)"
        continue
    }

    Write-Output "Downloading $($download.Name)"
    if ($download.Url) {
        Invoke-WebRequest -Uri $download.Url -OutFile $target
    }
    else {
        $url = "https://drive.google.com/uc?id=$($download.Id)"
        if ($gdown) {
            & $gdown.Source -O $target $url
        }
        else {
            python -m gdown -O $target $url
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Download failed for $($download.Name). Install gdown with: python -m pip install gdown"
        }
    }
    if (-not (Test-Path -LiteralPath $target) -or (Get-Item -LiteralPath $target).Length -eq 0) {
        throw "Download failed for $($download.Name); the downloaded file is missing or empty."
    }
}

Write-Output "Model weights are ready in $dataDirectory"
