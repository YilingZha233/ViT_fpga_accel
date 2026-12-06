param(
    [Parameter(Mandatory)][string]$Archive,
    [Parameter(Mandatory)][string]$Output,
    [string]$Fp32Model,
    [string]$V37StreamRunner
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$demo = Join-Path $project 'demo'
$archivePath = (Resolve-Path -LiteralPath $Archive).Path
$archiveHash = '591b3d33bcf4cf85695ddad18dcf143389408858a59ebcfa3bc0db8746182668'
$v37Hash = '4fc4589601b213b4ad6ff3220c125cae6d14a0e9d6313061966d8dc542a82fe6'
$actualHash = (Get-FileHash -LiteralPath $archivePath).Hash
$v37 = $actualHash -eq $v37Hash
if ($actualHash -ne $archiveHash -and -not $v37) {
    throw 'Expected the qualified v37 or original 90 MHz deployment archive.'
}
if ($V37StreamRunner) {
    if (-not $v37) { throw 'The v37 stream runner requires the v37 deployment archive.' }
    $V37StreamRunner = (Resolve-Path -LiteralPath $V37StreamRunner).Path
}

$manifest = Get-Content -LiteralPath (Join-Path $demo 'models/manifest-5m.json') -Raw | ConvertFrom-Json
if ($Fp32Model) {
    $Fp32Model = (Resolve-Path -LiteralPath $Fp32Model).Path
    if ((Get-FileHash -LiteralPath $Fp32Model).Hash -ne $manifest.teammate_fp32_sha256) {
        throw 'FP32 checkpoint differs from the recorded upstream baseline.'
    }
}

if (Test-Path -LiteralPath $Output) {
    throw 'Choose a new output directory.'
}
$destination = New-Item -ItemType Directory -Path $Output
$models = New-Item -ItemType Directory -Path (Join-Path $destination.FullName 'models')
$bin = New-Item -ItemType Directory -Path (Join-Path $destination.FullName 'bin')

& tar -xzf $archivePath -C $destination.FullName
if ($LASTEXITCODE -ne 0) {
    throw 'Could not extract the qualified deployment archive.'
}
if (-not $v37) {
    $upstream = Join-Path $destination.FullName 'tinyvit-codesign-90mhz'
    foreach ($asset in @('tiny-vit-mixed-w8a8-accuracy.mnn', 'projection-nine.tsv')) {
        Copy-Item -LiteralPath (Join-Path $upstream $asset) -Destination $models.FullName
    }
}
foreach ($asset in @('manifest-5m.json', 'tinyvit-5m-fp32.mnn', 'tinyvit-5m-mixed.mnn')) {
    Copy-Item -LiteralPath (Join-Path $demo "models/$asset") -Destination $models.FullName
}
if ($Fp32Model) {
    Copy-Item -LiteralPath $Fp32Model -Destination (Join-Path $models.FullName 'tiny-vit.mnn')
}
foreach ($runner in @('tinyvit_stream_codesign', 'tinyvit_stream')) {
    Copy-Item -LiteralPath (Join-Path $demo "bin/$runner") -Destination $bin.FullName
}
if ($V37StreamRunner) {
    Copy-Item -LiteralPath $V37StreamRunner -Destination (Join-Path $bin.FullName 'tinyvit_stream_v37')
}
foreach ($asset in @('hps_local_demo.py', 'summarize_hps_local.py', 'imagenet_labels.txt', 'fixtures', 'MNN-LICENSE.txt')) {
    Copy-Item -LiteralPath (Join-Path $demo $asset) -Destination $destination.FullName -Recurse
}
Write-Output $destination.FullName
