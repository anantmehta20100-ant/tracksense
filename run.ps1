<#
Sets up TrackSense if needed, then starts it.
  .\run.ps1                 webcam
  .\run.ps1 -Demo           synthetic contact chain clip (rendered on first use, downloads about 25 MB of photos)
  .\run.ps1 -File my.mp4    a video placed in the videos folder
  .\run.ps1 -Test           run the test suite instead
#>
param([switch]$Demo, [string]$File, [int]$Port = 5000, [switch]$NoBrowser, [switch]$SetupOnly, [switch]$Test)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$windows = $env:OS -eq "Windows_NT"
$python = if ($windows) { ".venv\Scripts\python.exe" } else { ".venv/bin/python" }
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot "data/yolo_config"
New-Item -ItemType Directory -Force $env:YOLO_CONFIG_DIR, "videos" | Out-Null

function Run { param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path $python)) {
    Write-Host "Creating the Python 3.12 environment"
    if (Get-Command py -ErrorAction SilentlyContinue) { Run "py" @("-3.12", "-m", "venv", ".venv") }
    elseif (Get-Command python3.12 -ErrorAction SilentlyContinue) { Run "python3.12" @("-m", "venv", ".venv") }
    else { throw "Python 3.12 was not found. Install it from python.org, then run this again." }
}

$stamp = ".venv/tracksense-requirements.txt"
if (-not (Test-Path $stamp) -or (Get-FileHash $stamp).Hash -ne (Get-FileHash "requirements.txt").Hash) {
    Write-Host "Installing Python packages. The first time takes several minutes."
    Run $python @("-m", "pip", "install", "--upgrade", "pip", "--quiet")
    if ($windows) {
        $torch = @(Get-Content "requirements.txt" | Where-Object { $_ -match "^torch" })
        & $python -m pip install @torch --index-url https://download.pytorch.org/whl/cu132
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "That PyTorch build was not found. Trying the newest CUDA 12.8 build."
            Run $python @("-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128")
            Get-Content "requirements.txt" | Where-Object { $_ -notmatch "^torch" } | Set-Content ".venv/rest.txt"
            Run $python @("-m", "pip", "install", "-r", ".venv/rest.txt")
        } else { Run $python @("-m", "pip", "install", "-r", "requirements.txt") }
    } else { Run $python @("-m", "pip", "install", "-r", "requirements.txt") }
    Copy-Item "requirements.txt" $stamp
}

$built = Get-Item "frontend/dist/index.html" -ErrorAction SilentlyContinue
$newest = Get-ChildItem "frontend/src", "frontend/index.html", "frontend/package.json" -Recurse -File |
    Sort-Object LastWriteTime | Select-Object -Last 1
if (-not $built -or $built.LastWriteTime -lt $newest.LastWriteTime) {
    $npm = if ($windows) { "npm.cmd" } else { "npm" }       # some versions of npm.ps1 mangle their arguments
    if (-not (Get-Command $npm -ErrorAction SilentlyContinue)) { throw "Node.js was not found. Install it from nodejs.org, then run this again." }
    $node = [version]((& node --version).TrimStart("v") -replace "-.*")
    if ($node -lt [version]"20.19.0" -or ($node.Major -eq 21) -or ($node.Major -eq 22 -and $node.Minor -lt 12)) {
        throw "Node.js $node is too old. Install version 22.12 or newer from nodejs.org, then run this again."
    }
    Write-Host "Building the frontend"
    Push-Location frontend
    try { Run $npm @("ci", "--no-audit", "--no-fund"); Run $npm @("run", "build") } finally { Pop-Location }
}

if ($Test) { Run $python @("-m", "pytest", "-q"); return }

& $python scripts/check_gpu.py
if ($LASTEXITCODE -ne 0) { Write-Warning "No working GPU was found. TrackSense will run on the CPU, which is slower." }

if ($Demo) {
    $File = "contact_chain_01.mp4"
    if (-not (Test-Path "data/scenes/contact_chain/contact_chain_01.json")) {
        Write-Host "Rendering the demo clip"
        Run $python @("scripts/get_data.py", "--cutouts")
        Run $python @("make_scenes.py", "--only", "contact_chain", "--count", "2")
    }
}
if ($SetupOnly) { return }

$arguments = @("-m", "tracksense.server", "--port", "$Port")
if ($File) { $arguments += @("--file", $File) }
if (-not $NoBrowser) {
    $url = "http://127.0.0.1:$Port"
    Start-Job { param($u) for ($i = 0; $i -lt 120; $i++) { try { Invoke-WebRequest "$u/api/state" -UseBasicParsing | Out-Null; Start-Process $u; return } catch { Start-Sleep 1 } } } -ArgumentList $url | Out-Null
}
Run $python $arguments
