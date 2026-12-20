$ErrorActionPreference = 'Stop'

$cmd  = if ($args.Count -gt 0) { [string]$args[0] } else { '' }
$rest = if ($args.Count -gt 1) { @($args[1..($args.Count - 1)]) } else { @() }

function Show-Usage([switch]$Stderr) {
    $text = @'
Usage: .\dd.ps1 <command> [args...]   (or: dd <command> [args...])

Commands:
  build         Configure and build Debug and Release
  debug         Configure and build Debug
  release       Configure and build Release
  test          Build and run CTest for Debug and Release
  test-debug    Build and run CTest for Debug
  test-release  Build and run CTest for Release
  asan          Build isolated sanitizer Debug and run CTest
  run           Build Release and run llmcpu (its arguments follow: .\dd.ps1 run -m NAME)
  download      Build Release and download a model: llmcpu --download [NAME] [-y]
  example       Fetch Fashion-MNIST into data\ and train the mlp example on it (its arguments follow)
  vs            Open this folder in Visual Studio
  clean         Remove Windows build directories
  fmt           Run clang-format on repo sources
  env           Import the MSVC compiler environment into this shell
  help          Show this help
'@
    if ($Stderr) { [Console]::Error.WriteLine($text) } else { Write-Host $text }
}

if (-not $cmd -or $cmd -in @('help', '-h', '--help', '/?')) {
    Show-Usage
    exit 0
}

function Enter-Msvc {
    if ($env:VSCMD_VER -and (Get-Command cl.exe -ErrorAction SilentlyContinue)) { return }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Visual Studio installer (vswhere.exe) not found.' }
    # x64 alone: llmcpu emits x86-64 code.
    $arch = 'x64'
    $vs = @(& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath) |
        Select-Object -First 1
    if (-not $vs) { throw 'Visual Studio with the x64 C++ build tools not found.' }
    $env:VSCMD_VER = $null
    $env:VSCMD_ARG_TGT_ARCH = $null
    $env:VSCMD_ARG_HOST_ARCH = $null
    $vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvarsall.bat'
    & $env:ComSpec /d /s /c "`"$vcvars`" $arch >nul && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') {
            [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
        }
    }
    foreach ($tool in @('cl.exe', 'link.exe', 'rc.exe')) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            throw "MSVC environment incomplete: $tool not found after vcvarsall.bat."
        }
    }
}

if ($cmd -eq 'env') {
    Enter-Msvc
    return
}

function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Build-Config([string]$Preset, [string[]]$Extra) {
    Enter-Msvc
    Invoke-Checked cmake @('--preset', $Preset)
    Invoke-Checked cmake (@('--build', '--preset', $Preset) + $Extra)
}

function Test-Config([string]$BuildPreset, [string]$TestPreset, [string[]]$Extra) {
    Build-Config $BuildPreset @()
    Invoke-Checked ctest (@('--preset', $TestPreset) + $Extra)
}

Push-Location $PSScriptRoot
try {
    switch ($cmd) {
        'vs'           {
            if ($rest.Count -gt 0) { throw 'vs does not accept arguments.' }
            $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
            if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Visual Studio installer (vswhere.exe) not found.' }
            $devenv = & $vswhere -latest -find 'Common7\IDE\devenv.exe'
            if ($LASTEXITCODE -ne 0) { throw "vswhere failed with exit code $LASTEXITCODE." }
            if (-not $devenv) { throw 'Visual Studio IDE not found. Build Tools alone cannot open a folder.' }
            Start-Process -FilePath $devenv -ArgumentList ('"{0}"' -f $PSScriptRoot) -WorkingDirectory $PSScriptRoot
        }
        'build'        { Build-Config 'windows-debug' $rest; Build-Config 'windows-release' $rest }
        'debug'        { Build-Config 'windows-debug' $rest }
        'release'      { Build-Config 'windows-release' $rest }
        'test'         { Test-Config 'windows-debug' 'windows-debug' $rest; Test-Config 'windows-release' 'windows-release' $rest }
        'test-debug'   { Test-Config 'windows-debug' 'windows-debug' $rest }
        'test-release' { Test-Config 'windows-release' 'windows-release' $rest }
        'asan'         { Test-Config 'windows-asan' 'windows-asan' $rest }
        'run'          { Build-Config 'windows-release' @(); Invoke-Checked (Join-Path $PSScriptRoot 'exe\llmcpu.exe') $rest }
        'download'     {
            Build-Config 'windows-release' @()
            Invoke-Checked (Join-Path $PSScriptRoot 'exe\llmcpu.exe') (@('--download') + $rest)
        }
        'example'      {
            Invoke-Checked python @((Join-Path $PSScriptRoot 'tools\fetch_fashion_mnist.py'))
            Build-Config 'windows-release' @()
            Invoke-Checked (Join-Path $PSScriptRoot 'build\x64-windows\release\fashion_mnist.exe') $rest
        }
        'clean'        { Remove-Item -Recurse -Force -ErrorAction SilentlyContinue build\x64-windows }
        'fmt'          {
            $cf = Get-Command clang-format -ErrorAction SilentlyContinue
            if (-not $cf) { throw 'clang-format not found on PATH.' }
            $files = Get-ChildItem src, examples, tests -Recurse -File -ErrorAction SilentlyContinue |
                Where-Object { $_.Extension -in @('.h', '.hpp', '.c', '.cpp') } |
                Select-Object -ExpandProperty FullName
            if ($files) { Invoke-Checked $cf.Source (@('-i') + $files) }
        }
        default {
            [Console]::Error.WriteLine("Unknown command: $cmd`n")
            Show-Usage -Stderr
            exit 2
        }
    }
}
finally {
    Pop-Location
}
