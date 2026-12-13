#requires -Version 7.0
# First-time setup only. Ordinary use of the app is offline.
param(
    [switch]$SoulX,
    [ValidateSet('cu130','cu128')][string]$TorchIndex = 'cu130'
)
$ErrorActionPreference = 'Stop'
function Invoke-CheckedProgram {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Program $Arguments" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            Invoke-CheckedProgram 'py' @('-3.13','-m','venv','.venv')
        } else {
            Invoke-CheckedProgram 'python' @('-m','venv','.venv')
        }
    }
    Invoke-CheckedProgram $python @('-c','import sys,struct; assert sys.version_info[:2]==(3,13) and struct.calcsize("P")==8, "Use CPython 3.13 x64"')
    Invoke-CheckedProgram $python @('-m','pip','install','torch','--index-url',"https://download.pytorch.org/whl/$TorchIndex")
    Invoke-CheckedProgram $python @('-m','pip','install','-r','requirements.txt')
    Invoke-CheckedProgram $python @('-c','import torch; assert torch.cuda.is_available(), "Check NVIDIA driver and PyTorch CUDA build"')
    & .\setup_rvc.ps1
    & .\setup_separation.ps1
    & .\setup_similarity.ps1
    if ($SoulX) { & .\setup_soul_weights.ps1 }
    Invoke-CheckedProgram $python @('-X','utf8','tests/create_demo.py')
    Invoke-CheckedProgram $python @('-X','utf8','check_install.py')
    Write-Host 'Ready. Open the launcher or run .\.venv\Scripts\python.exe -X utf8 studio.py --open'
} finally {
    Pop-Location
}
