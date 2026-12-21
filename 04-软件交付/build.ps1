param(
    [ValidateSet('App', 'Installer', 'All')]
    [string]$Stage = 'All',
    [string]$Python
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$workspace = Split-Path -Parent $projectRoot
$source = Join-Path $projectRoot 'app'
$build = Join-Path $projectRoot 'build'
$dist = Join-Path $projectRoot 'dist'
$appDist = Join-Path $build 'windows-app'
$appDirectory = Join-Path $appDist 'FieldDiagnosis'
$appExe = Join-Path $appDirectory 'FieldDiagnosis.exe'
$models = Join-Path $build 'staged-models'
$examples = Join-Path $source 'examples'
$payload = Join-Path $build 'application.zip'
$setup = Join-Path $dist '田间识别.exe'

if (-not $Python) {
    $localPython = Join-Path $workspace '.venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $localPython) {
        $Python = $localPython
    } else {
        $Python = (Get-Command python.exe -ErrorAction Stop).Source
    }
}

function Invoke-Checked {
    param([string]$File, [string[]]$Arguments)
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$File exited with code $LASTEXITCODE" }
}

function Test-AppLaunch {
    if (-not (Test-Path -LiteralPath $appExe -PathType Leaf)) {
        throw 'The onedir application is missing. Build the App stage first.'
    }
    $process = Start-Process -FilePath $appExe -WindowStyle Hidden -PassThru
    try {
        $opened = $false
        for ($attempt = 0; $attempt -lt 20; $attempt++) {
            $process.Refresh()
            if ($process.HasExited) { throw "The desktop app exited with code $($process.ExitCode)." }
            if ($process.MainWindowTitle -like '*农作物病虫害助手*') {
                $opened = $true
                break
            }
            Start-Sleep -Milliseconds 500
        }
        if (-not $opened) { throw 'The desktop app did not show its main window.' }
        Write-Host 'Verified onedir application launch.'
        $null = $process.CloseMainWindow()
        $null = $process.WaitForExit(5000)
    } finally {
        if (-not $process.HasExited) { Stop-Process -Id $process.Id -ErrorAction SilentlyContinue }
    }
}

if ($Stage -in @('App', 'All')) {
    New-Item -ItemType Directory -Path $build -Force | Out-Null
    Invoke-Checked -File $Python -Arguments @('-X', 'utf8', (Join-Path $projectRoot 'compact_models.py'),
        (Join-Path $source 'models'), $models)
    Invoke-Checked -File $Python -Arguments @('-m', 'PyInstaller', '--noconfirm', '--onedir', '--windowed',
        '--name', 'FieldDiagnosis', '--exclude-module', 'torch', '--exclude-module', 'torchvision',
        '--exclude-module', 'ultralytics', '--exclude-module', 'onnx',
        '--add-data', "${models}:models", '--add-data', "${examples}:examples",
        '--specpath', $build, '--workpath', (Join-Path $build 'pyinstaller'),
        '--distpath', $appDist, (Join-Path $source 'app.py'))
}

Test-AppLaunch

if ($Stage -in @('Installer', 'All')) {
    New-Item -ItemType Directory -Path $dist -Force | Out-Null
    Invoke-Checked -File $Python -Arguments @('-X', 'utf8', (Join-Path $projectRoot 'make_payload.py'),
        $appDirectory, $payload)
    $framework = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319'
    if ((Get-Item -LiteralPath $payload).Length -ge 100000000) {
        throw 'Compressed application files already exceed the installer size limit.'
    }
    Invoke-Checked -File (Join-Path $framework 'csc.exe') -Arguments @(
        '/nologo', '/target:winexe', '/platform:x64', '/optimize+', '/codepage:65001',
        '/main:Installer', "/out:$setup", "/resource:$payload,FieldDiagnosis.Payload",
        '/reference:System.Windows.Forms.dll', '/reference:System.Drawing.dll',
        '/reference:System.IO.Compression.dll', '/reference:Microsoft.CSharp.dll',
        (Join-Path $projectRoot 'Installer.cs'), (Join-Path $projectRoot 'InstallEngine.cs'))
    $size = (Get-Item -LiteralPath $setup).Length
    if ($size -ge 100000000) { throw "Installer is $size bytes and exceeds the 100 MB limit." }
    Write-Host "Installer: $setup ($size bytes)"
}
