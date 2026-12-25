<#
.SYNOPSIS
    One click: pack the source tree and push it to the GPU server.

.DESCRIPTION
    Step 1  scripts/ops/deploy/pack_source.py  ->  <repo-parent>\lingbot_mono_vo-src.tar.gz
            (git-tracked + untracked files, LF endings, NO top-level dir,
             data/ outputs/ logs/ weights/ .venv/ excluded)
    Step 2  scp the tarball       ->  user@server:~/Program/
    Step 3  ssh "tar -xzf ... -C ~/Program/lingbot_mono_vo"
            (in-place overwrite, so the Linux tree matches this Windows tree)

    Needs OpenSSH Client (ssh.exe / scp.exe). Password prompt is handled by ssh itself;
    set up a key (ssh-copy-id) if you want it fully unattended.

.PARAMETER Server
    GPU server host, default 192.168.110.192

.PARAMETER User
    Remote login name, default miji001

.PARAMETER RemoteProject
    Remote project dir, default ~/Program/lingbot_mono_vo

.PARAMETER NoPack
    Upload the existing tarball instead of rebuilding it.

.PARAMETER NoExtract
    Upload only, do not run the remote tar.

.PARAMETER DryRun
    Show the file list / commands, change nothing.

.EXAMPLE
    .\scripts\ops\deploy_source.ps1

.EXAMPLE
    .\scripts\ops\deploy_source.ps1 -DryRun

.EXAMPLE
    .\scripts\ops\deploy_source.ps1 -Server 192.168.110.192 -User miji001 -NoExtract
#>
[CmdletBinding()]
param(
    [string]$Server = "192.168.1.101",
    [string]$User = "miji001",
    [int]$Port = 22,
    [string]$RemoteUpload = "~/Program/lingbot_mono_vo",
    [string]$RemoteProject = "~/Program/lingbot_mono_vo",
    [string]$PythonExe = "",
    [switch]$NoPack,
    [switch]$NoExtract,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$PackScript = Join-Path $ProjectRoot "scripts\ops\deploy\pack_source.py"
$Tarball = Join-Path (Split-Path -Parent $ProjectRoot) "lingbot_mono_vo-src.tar.gz"
$Name = Split-Path -Leaf $Tarball
$Target = "$User@$Server"

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host "==> $Text" -ForegroundColor Cyan
}

if (-not (Test-Path -LiteralPath $PackScript)) {
    throw "pack_source.py not found at $PackScript"
}

# ---- 1. pick a python interpreter ----------------------------------------
if ($PythonExe) {
    $py = $PythonExe
} elseif (Test-Path -LiteralPath (Join-Path $ProjectRoot ".venv\Scripts\python.exe")) {
    $py = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
} else {
    $py = "python"
}

Write-Step "project : $ProjectRoot"
Write-Step "tarball : $Tarball"
Write-Step "target  : ${Target}:$RemoteProject"

# ---- 2. pack -------------------------------------------------------------
if ($NoPack) {
    if (-not (Test-Path -LiteralPath $Tarball)) {
        throw "-NoPack was given but $Tarball does not exist"
    }
    Write-Step "pack    : skipped (-NoPack)"
} else {
    Write-Step "pack    : $py scripts\ops\deploy\pack_source.py"
    $packArgs = @($PackScript, "--out", $Tarball)
    if ($DryRun) { $packArgs += "--dry-run" }
    & $py @packArgs
    if ($LASTEXITCODE -ne 0) { throw "pack_source.py failed (exit $LASTEXITCODE)" }
    if ($DryRun) {
        Write-Step "dry-run : only listed the files; nothing was written or uploaded"
        return
    }
}

$info = Get-Item -LiteralPath $Tarball
Write-Host ("[pack] {0}  {1:N0} bytes  {2}" -f $info.Name, $info.Length, $info.LastWriteTime)

# ---- 3. tools ------------------------------------------------------------
foreach ($tool in @("scp", "ssh")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "$tool not found on PATH. Install 'OpenSSH Client' in Windows Optional Features."
    }
}

$scpArgs = @("-P", "$Port", $Tarball, "${Target}:$RemoteUpload/")
$sshArgs = @("-p", "$Port", $Target, "tar -xzf $RemoteUpload/$Name -C $RemoteProject")

if ($DryRun) {
    Write-Step "dry-run : upload skipped, commands would be:"
    Write-Host ("  scp " + ($scpArgs -join " "))
    if (-not $NoExtract) { Write-Host ("  ssh " + ($sshArgs -join " ")) }
    return
}

# ---- 4. auth pre-flight --------------------------------------------------
Write-Step "preflight: $Target"
$previous = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -p $Port $Target "true" 2>$null
$keyAuth = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $previous
if ($keyAuth) {
    Write-Host "[preflight] key auth OK (no password needed)"
} else {
    Write-Host "[preflight] no key auth: scp and ssh will EACH ask for the password."
    Write-Host "            make it password-free once:  ssh-copy-id -p $Port $Target"
}

# ---- 5. upload -----------------------------------------------------------
Write-Step "upload  : scp -> ${Target}:$RemoteUpload/"
& scp @scpArgs
if ($LASTEXITCODE -ne 0) { throw "scp failed (exit $LASTEXITCODE)" }

# ---- 6. extract in place -------------------------------------------------
if ($NoExtract) {
    Write-Step "extract : skipped (-NoExtract)"
} else {
    Write-Step "extract : tar -xzf $RemoteUpload/$Name -C $RemoteProject"
    & ssh @sshArgs
    if ($LASTEXITCODE -ne 0) { throw "remote extract failed (exit $LASTEXITCODE)" }
}

Write-Step "done"
Write-Host ""
Write-Host "next on the server:"
Write-Host "  ssh -p $Port $Target"
Write-Host "  cd $RemoteProject && source .venv/bin/activate"
Write-Host "  python -m pytest tests/test_split_frames.py -q          # quick sanity check"
Write-Host "  python scripts/dataset/frames/split_frames.py --seq <seq> --parts 5 --dry-run"
Write-Host ""
