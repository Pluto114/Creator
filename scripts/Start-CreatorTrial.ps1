[CmdletBinding()]
param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$BlenderPath = '',
    [string]$CorePython = '',
    [string]$PackagePath = '',
    [string]$ManifestPath = '',
    [string]$Workspace = '',
    [switch]$Prepare,
    [switch]$Open
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
if (-not $BlenderPath) {
    $CreatorKnownBlender = 'D:\CloudMusic\steam\steamapps\common\Blender\blender.exe'
    if (Test-Path -LiteralPath $CreatorKnownBlender -PathType Leaf) {
        $BlenderPath = $CreatorKnownBlender
    } else {
        $CreatorBlenderCommand = Get-Command blender.exe -ErrorAction SilentlyContinue
        if ($CreatorBlenderCommand) { $BlenderPath = $CreatorBlenderCommand.Source }
    }
}
if (-not $BlenderPath -or -not (Test-Path -LiteralPath $BlenderPath -PathType Leaf)) {
    throw 'Blender was not found. Supply -BlenderPath with the absolute path to blender.exe.'
}
if (-not $CorePython) { $CorePython = Join-Path $ProjectRoot 'backends\da3\.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $CorePython -PathType Leaf)) {
    throw 'Python was not found. Supply -CorePython with an existing external Python 3.11+ executable.'
}
if (-not $PackagePath) {
    $PackagePath = Join-Path $ProjectRoot '.runtime\deliveries\g3-workbench-20261111-001\creator_recon-0.4.0.zip'
}
if (-not $ManifestPath) {
    $ManifestPath = Join-Path $ProjectRoot 'data\inputs\g3-photo-replay-20261111-001\manifest.json'
}
if (-not $Workspace) {
    $CreatorTrialId = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
    $Workspace = Join-Path $ProjectRoot ('.runtime\trials\creator-0.4.0-' + $CreatorTrialId)
}
$CreatorTrialMode = 'plan'
if ($Prepare) { $CreatorTrialMode = 'prepare' }
if ($Open) { $CreatorTrialMode = 'open' }
if ($CreatorTrialMode -eq 'plan') {
    foreach ($CreatorTrialFile in @($PackagePath, $ManifestPath)) {
        if (-not (Test-Path -LiteralPath $CreatorTrialFile -PathType Leaf)) {
            throw "Trial input not found: $CreatorTrialFile. Supply -PackagePath or -ManifestPath."
        }
    }
    $CreatorTrialSha = (Get-FileHash -LiteralPath $PackagePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($CreatorTrialSha -ne '8a2fdd7cd9773c171461c9b4bd4fa38a5d9a08fbcba2f513d73b4f2664682b0b') {
        throw 'Expected the frozen local 0.4.0 ZIP; package SHA differs.'
    }
    [ordered]@{
        mode = 'plan'; writes_trial = $false; starts_blender = $false
        project_root = $ProjectRoot; blender = $BlenderPath; core_python = $CorePython
        package = $PackagePath; package_sha256 = $CreatorTrialSha; manifest = $ManifestPath
        workspace = $Workspace
        next_step = 'Use -Prepare for background preparation, or -Open to explicitly open the interactive window.'
    } | ConvertTo-Json
    return
}
# Enter the existing project environment only for this invocation. Restore the
# known process-local changes even when preparation fails; never change User/Machine env.
$CreatorTrialKeys = @('UV_CACHE_DIR','UV_PYTHON_INSTALL_DIR','PIP_CACHE_DIR','TEMP','TMP',
    'HF_HOME','HF_HUB_CACHE','TORCH_HOME','TORCH_EXTENSIONS_DIR','CUDA_CACHE_PATH','TRITON_CACHE_DIR',
    'XDG_CACHE_HOME','MPLCONFIGDIR','IMAGEIO_USERDIR','IPYTHONDIR','JUPYTER_CONFIG_DIR','PRE_COMMIT_HOME',
    'NUMBA_CACHE_DIR','UV_HTTP_TIMEOUT','HF_HUB_DISABLE_TELEMETRY','UV_LINK_MODE','UV_PYTHON_DOWNLOADS',
    'PYTHONNOUSERSITE','PIP_DISABLE_PIP_VERSION_CHECK','PATH')
$CreatorTrialEnvironment = @{}
foreach ($CreatorTrialKey in $CreatorTrialKeys) {
    $CreatorTrialEnvironment[$CreatorTrialKey] = [Environment]::GetEnvironmentVariable($CreatorTrialKey, 'Process')
}
try {
    . (Join-Path $ProjectRoot 'scripts\Enter-CreatorEnvironment.ps1')
    & $CorePython -B (Join-Path $PSScriptRoot 'prepare_g3_trial.py') --mode $CreatorTrialMode `
        --root $ProjectRoot --blender $BlenderPath --python $CorePython --zip $PackagePath `
        --manifest $ManifestPath --workspace $Workspace
    if ($LASTEXITCODE -ne 0) { throw "Creator trial $CreatorTrialMode failed (exit $LASTEXITCODE). Retain its logs." }
} finally {
    foreach ($CreatorTrialKey in $CreatorTrialKeys) {
        [Environment]::SetEnvironmentVariable($CreatorTrialKey, $CreatorTrialEnvironment[$CreatorTrialKey], 'Process')
    }
}
