# Dot-source to activate in PowerShell; -PrintPath is consumed by .envrc.
param([switch]$PrintPath)

$shlyErrorPreference = $ErrorActionPreference
$shlySavedStore = $env:SHLY_STORE_DIR
try {
    $ErrorActionPreference = 'Stop'
    $shlyRoot = Split-Path -Parent $PSScriptRoot
    $shlyManifest = Join-Path $shlyRoot 'shly.windows.env'
    $shlyCommand = Get-Command shly.cmd -CommandType Application -ErrorAction SilentlyContinue
    $shlyLibrary = if ($shlyCommand) { $shlyCommand.Source } else {
        Join-Path $env:LOCALAPPDATA 'shly\shly.cmd'
    }
    if (-not (Test-Path -LiteralPath $shlyLibrary -PathType Leaf)) {
        throw 'Install shly for Windows before loading this project environment.'
    }
    $env:SHLY_STORE_DIR = Join-Path $shlyRoot '.shly'
    $shlyCallback = Join-Path $PSScriptRoot 'shly-install-recipe.cmd'
    $shlyBins = @()
    foreach ($shlyLine in [IO.File]::ReadAllLines($shlyManifest)) {
        if ($shlyLine.Length -eq 0 -or $shlyLine.StartsWith('#')) { continue }
        if ($shlyLine -cnotmatch '^[a-z0-9][a-z0-9._+-]*@[a-z0-9][a-z0-9._+-]*$') {
            throw "Invalid package ID in shly.windows.env: $shlyLine"
        }
        $shlyPrefix = @(& $shlyLibrary shly_store_install $shlyLine $shlyCallback $shlyLine)
        if ($LASTEXITCODE -ne 0 -or $shlyPrefix.Count -ne 1) {
            throw "Could not install $shlyLine through shly."
        }
        # Compiler discovery (CMake, Python, etc.) needs the native executable,
        # while bin also provides the tinycc/tcc batch aliases for shly run.
        if ($shlyLine.StartsWith('tinycc@')) {
            $shlyNativeBin = Join-Path $shlyPrefix[0] 'lib\tinycc'
            if (-not (Test-Path -LiteralPath (Join-Path $shlyNativeBin 'tcc.exe'))) {
                throw 'The TinyCC package does not contain its native compiler.'
            }
            $shlyBins += $shlyNativeBin
        }
        $shlyBins += Join-Path $shlyPrefix[0] 'bin'
    }
    if ($PrintPath) {
        Write-Output ($shlyBins -join ';')
    } else {
        $shlyExistingBins = @($env:Path -split ';')
        $shlyNewBins = @($shlyBins | Where-Object { $shlyExistingBins -notcontains $_ })
        if ($shlyNewBins.Count -gt 0) { $env:Path = ($shlyNewBins -join ';') + ';' + $env:Path }
    }
} finally {
    $env:SHLY_STORE_DIR = $shlySavedStore
    $ErrorActionPreference = $shlyErrorPreference
}
