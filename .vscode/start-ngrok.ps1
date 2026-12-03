$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Create the project virtual environment and install its dependencies first.'
}
if (-not (Get-Command ngrok -ErrorAction SilentlyContinue)) {
    throw 'ngrok is not available on PATH.'
}

$configValues = & $python -c 'from hotel_assistant.config import get_settings; s = get_settings(); print(s.port); print(s.public_base_url)'
if ($LASTEXITCODE -ne 0) {
    throw 'Could not load the project settings.'
}
$port = [int]$configValues[0]
$endpoint = $null
if (-not [Uri]::TryCreate($configValues[1], [UriKind]::Absolute, [ref]$endpoint) -or
    $endpoint.Scheme -ne 'https' -or
    $endpoint.AbsolutePath -ne '/' -or
    $endpoint.Query -or $endpoint.Fragment -or $endpoint.UserInfo) {
    throw 'PUBLIC_BASE_URL must be the HTTPS origin of your reserved ngrok endpoint.'
}

Write-Output "Starting ngrok for $($endpoint.GetLeftPart([UriPartial]::Authority)) on port $port."
& ngrok http "$port" --url "$($endpoint.GetLeftPart([UriPartial]::Authority))" --inspect=false --log=stdout --log-format=json
if ($LASTEXITCODE -ne 0) {
    throw "ngrok exited with code $LASTEXITCODE."
}
