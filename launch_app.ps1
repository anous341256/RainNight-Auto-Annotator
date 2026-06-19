$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvDir = Join-Path $root ".venv_d312"
$python = Join-Path $venvDir "Scripts\python.exe"

function Find-ModernPython {
    $candidates = @(
        $env:RAINNIGHT_PYTHON,
        (Join-Path $root "..\.autoanno-venv\Scripts\python.exe"),
        (Join-Path $root ".python\python.exe"),
        "py -3.12",
        "py -3.11",
        "python"
    )

    foreach ($candidate in $candidates) {
        if ([string]::IsNullOrWhiteSpace($candidate)) {
            continue
        }
        try {
            if ($candidate -like "* *") {
                $parts = $candidate.Split(" ", 2)
                $exe = $parts[0]
                $arg = $parts[1]
                $version = & $exe $arg -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
                if ([version]$version -ge [version]"3.10") {
                    return @{ Exe = $exe; Args = @($arg) }
                }
            } elseif (Test-Path $candidate -PathType Leaf) {
                $version = & $candidate -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
                if ([version]$version -ge [version]"3.10") {
                    return @{ Exe = $candidate; Args = @() }
                }
            } else {
                $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
                if ($cmd) {
                    $version = & $candidate -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
                    if ([version]$version -ge [version]"3.10") {
                        return @{ Exe = $candidate; Args = @() }
                    }
                }
            }
        } catch {
            continue
        }
    }

    throw "Python 3.10+ was not found. Install Python 3.11/3.12 outside C: or set RAINNIGHT_PYTHON to a Python 3.10+ executable path, then rerun this script."
}

if (!(Test-Path $python)) {
    Write-Host "Creating .venv_d312 with Python 3.10+..." -ForegroundColor Yellow
    $modernPython = Find-ModernPython
    & $modernPython.Exe @($modernPython.Args) -m venv $venvDir
}

Write-Host "Installing dependencies..." -ForegroundColor Yellow
& $python -c "import sys; raise SystemExit('Python 3.10+ required; delete .venv_d312 and rerun launch_app.ps1' if sys.version_info < (3, 10) else 0)"
& $python -m pip install --upgrade pip
& $python -m pip install -r (Join-Path $root "requirements.txt")

Write-Host ""
Write-Host "Checking CUDA PyTorch..." -ForegroundColor Yellow
& $python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing CUDA PyTorch cu126..." -ForegroundColor Yellow
    & $python -m pip uninstall -y torch torchvision torchaudio
    & $python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
}

& $python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

& $python (Join-Path $root "app.py")
