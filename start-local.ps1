# Purpose: prepare local dependencies and launch PostgreSQL-backed API, worker, and Vite frontend for development.
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendRoot = Join-Path $repoRoot 'backend'
$frontendRoot = Join-Path $repoRoot 'frontend'
$venvRoot = Join-Path $backendRoot '.venv'
$pythonExe = Join-Path $venvRoot 'Scripts\python.exe'
$envFile = Join-Path $backendRoot '.env'
$envTemplate = Join-Path $backendRoot '.env.example'
$requirementsFile = Join-Path $backendRoot 'requirements.txt'
$requirementsMarker = Join-Path $venvRoot '.fitvision-requirements.sha256'
$lockFile = Join-Path $frontendRoot 'package-lock.json'
$lockMarker = Join-Path $frontendRoot 'node_modules\.fitvision-lock.sha256'
$npmCmd = Join-Path $env:ProgramFiles 'nodejs\npm.cmd'

function Test-LocalPort([int] $Port) {
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $pending = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne(1200)) { return $false }
        $client.EndConnect($pending)
        return $true
    } catch { return $false }
    finally { $client.Dispose() }
}

function Test-BackendHealth {
    try {
        $response = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
        return $response.StatusCode -eq 200 -and $response.Content -match '"status"\s*:\s*"ok"'
    } catch { return $false }
}

if (-not (Test-Path -LiteralPath $envFile)) {
    Copy-Item -LiteralPath $envTemplate -Destination $envFile
    Write-Host 'Created backend\.env from the example. Set DATABASE_URL (and GEMINI_API_KEY if you want Gemini), save, then run this launcher again.' -ForegroundColor Yellow
    Start-Process -FilePath 'notepad.exe' -ArgumentList @($envFile) -Wait
    exit 1
}

$databaseSetting = Get-Content -LiteralPath $envFile | Where-Object { $_ -match '^\s*DATABASE_URL\s*=' } | Select-Object -First 1
if (-not $databaseSetting -or $databaseSetting -match 'change-me') {
    Write-Host 'Set DATABASE_URL in backend\.env to match your PostgreSQL user, password, and database, then run this launcher again.' -ForegroundColor Yellow
    Start-Process -FilePath 'notepad.exe' -ArgumentList @($envFile) -Wait
    exit 1
}

if (-not (Test-LocalPort 5432)) {
    Write-Host 'PostgreSQL is not listening on localhost:5432. Start the PostgreSQL Windows service, then run this launcher again.' -ForegroundColor Red
    Read-Host 'Press Enter to close'
    exit 1
}

if (-not (Test-Path -LiteralPath $pythonExe)) {
    Write-Host 'Creating the backend Python 3.13 environment…'
    & py -3.13 -m venv $venvRoot
    if ($LASTEXITCODE -ne 0) { throw 'Could not create backend\.venv with Python 3.13.' }
}

$pythonVersion = & $pythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($LASTEXITCODE -ne 0 -or [version]$pythonVersion -lt [version]'3.10') {
    throw "backend\.venv uses Python $pythonVersion. Recreate backend\.venv with Python 3.13 before continuing."
}

$requirementsHash = (Get-FileHash -LiteralPath $requirementsFile -Algorithm SHA256).Hash
$installedRequirementsHash = if (Test-Path -LiteralPath $requirementsMarker) { (Get-Content -LiteralPath $requirementsMarker -Raw).Trim() } else { '' }
if ($requirementsHash -ne $installedRequirementsHash) {
    Write-Host 'Installing backend dependencies…'
    & $pythonExe -m pip install -r $requirementsFile
    if ($LASTEXITCODE -ne 0) { throw 'Backend dependency installation failed.' }
    Set-Content -LiteralPath $requirementsMarker -Value $requirementsHash -NoNewline
}

if (-not (Test-Path -LiteralPath $npmCmd)) { throw "npm.cmd was not found at $npmCmd. Install Node.js, then try again." }
$lockHash = (Get-FileHash -LiteralPath $lockFile -Algorithm SHA256).Hash
$installedLockHash = if (Test-Path -LiteralPath $lockMarker) { (Get-Content -LiteralPath $lockMarker -Raw).Trim() } else { '' }
if (-not (Test-Path -LiteralPath (Join-Path $frontendRoot 'node_modules'))) {
    Write-Host 'Installing frontend dependencies…'
    Push-Location $frontendRoot
    try {
        & $npmCmd ci
        if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
    } finally { Pop-Location }
    Set-Content -LiteralPath $lockMarker -Value $lockHash -NoNewline
} elseif (-not $installedLockHash) {
    Write-Host 'Frontend dependencies are already present; keeping them and skipping npm ci.'
    Set-Content -LiteralPath $lockMarker -Value $lockHash -NoNewline
} elseif ($lockHash -ne $installedLockHash) {
    if (Test-LocalPort 5173) { throw 'package-lock.json changed while Vite is running. Stop the frontend window, then run this launcher again.' }
    Write-Host 'package-lock.json changed; updating frontend dependencies…'
    Push-Location $frontendRoot
    try {
        & $npmCmd ci
        if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
    } finally { Pop-Location }
    Set-Content -LiteralPath $lockMarker -Value $lockHash -NoNewline
}

Write-Host 'Applying database migrations…'
Push-Location $backendRoot
try {
    & $pythonExe -m alembic upgrade head
    if ($LASTEXITCODE -ne 0) { throw 'Database migration failed. Check DATABASE_URL and PostgreSQL.' }
} finally { Pop-Location }

$workerRunning = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'app\.jobs\.worker' }
if (-not $workerRunning) {
    Start-Process -FilePath $pythonExe -WorkingDirectory $backendRoot -ArgumentList @('-m', 'app.jobs.worker') -WindowStyle Normal
} else { Write-Host 'A FitVision worker is already running.' }

if (Test-BackendHealth) {
    Write-Host 'Backend health check passed on port 8000.'
} else {
    $listenerLines = @(netstat -ano | Select-String '127\.0\.0\.1:8000\s+.*LISTENING\s+(\d+)')
    foreach ($listenerLine in $listenerLines) {
        $listenerPid = [int]$listenerLine.Matches[0].Groups[1].Value
        $listenerProcess = Get-Process -Id $listenerPid -ErrorAction SilentlyContinue
        if ($listenerProcess -and $listenerProcess.ProcessName -ne 'python') {
            throw "Port 8000 is occupied by $($listenerProcess.ProcessName) (PID $listenerPid); it was not stopped."
        }
        if ($listenerProcess) {
            Write-Host "Stopping unresponsive FitVision backend (PID $listenerPid)…" -ForegroundColor Yellow
            Stop-Process -Id $listenerPid -Force
            Start-Sleep -Seconds 2
        }
    }

    Write-Host 'Starting the FitVision backend…'
    Start-Process -FilePath $pythonExe -WorkingDirectory $backendRoot -ArgumentList @('-m', 'uvicorn', 'app.main:app', '--reload') -WindowStyle Normal
    $backendReady = $false
    for ($attempt = 0; $attempt -lt 45; $attempt++) {
        if (Test-BackendHealth) { $backendReady = $true; break }
        Start-Sleep -Seconds 1
    }
    if (-not $backendReady) { throw 'FitVision backend did not pass its HTTP health check. Check the backend window for its startup error.' }
    Write-Host 'Backend health check passed on port 8000.' -ForegroundColor Green
}

if (Test-LocalPort 5173) { Write-Host 'Frontend already responds on port 5173.' }
else { Start-Process -FilePath $npmCmd -WorkingDirectory $frontendRoot -ArgumentList @('run', 'dev') -WindowStyle Normal }

Start-Sleep -Seconds 3
Start-Process 'http://localhost:5173'
Write-Host 'FitVision is starting. Keep the backend, worker, and frontend windows open.' -ForegroundColor Green
