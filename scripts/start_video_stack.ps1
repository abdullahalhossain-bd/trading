$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (Test-Path $venvPython) {
    $python = $venvPython
} else {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python was not found. Create the project .venv or add Python to PATH."
    }
    $python = $pythonCommand.Source
}

$hostName = if ($env:APP_HOST) { $env:APP_HOST } else { "127.0.0.1" }
$port = if ($env:APP_PORT) { $env:APP_PORT } else { "8000" }

$apiArguments = @(
    "-m", "uvicorn",
    "trading_intelligence.api.main:app",
    "--host", $hostName,
    "--port", $port,
    "--reload"
)
$workerArguments = @("-m", "trading_intelligence.video.worker")

$apiProcess = Start-Process -FilePath $python -ArgumentList $apiArguments -WorkingDirectory $projectRoot -PassThru

Start-Sleep -Seconds 2
$apiProcess.Refresh()
if ($apiProcess.HasExited) {
    throw "The API process exited during startup. Check its console output."
}

$workerProcess = Start-Process -FilePath $python -ArgumentList $workerArguments -WorkingDirectory $projectRoot -PassThru

Write-Host "Trading Intelligence API PID: $($apiProcess.Id)"
Write-Host "Video worker PID: $($workerProcess.Id)"
Write-Host "API docs: http://$($hostName):$($port)/docs"
Write-Host "Both console windows must remain open for automatic video processing."
Write-Host "Close the API and worker windows separately when stopping the local stack."
