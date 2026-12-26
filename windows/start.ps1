param(
    [Parameter(Mandatory=$true)][string]$Wallet,
    [string]$Worker = 'windows',
    [string]$Pool = 'vela.suprnova.cc:7601',
    [string]$Devices = '0',
    [string]$ModelDir = "$PSScriptRoot/models",
    [int]$Batch = 0,
    [int]$Lanes = 0,
    [switch]$Tls
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
# Two model files (1.2 GB each): the .vir file is what the network mines since block 15,000.
function Get-Model([string]$Name, [string]$Expected, [string[]]$Sources) {
    $file = Join-Path $ModelDir $Name
    if (!(Test-Path $file)) {
        New-Item -ItemType Directory -Force $ModelDir | Out-Null
        $part = "$file.download-$PID"
        Write-Host "Downloading $Name (~1.2 GB, one time)..."
        try {
            foreach ($url in $Sources) {
                Write-Host "Source: $url"
                & curl.exe --fail --location --retry 3 --connect-timeout 15 --proto '=https' --proto-redir '=https' `
                    --output $part $url | Out-Host
                if (!$LASTEXITCODE -and (Test-Path $part) -and
                    (Get-FileHash $part -Algorithm SHA256).Hash.ToLowerInvariant() -eq $Expected) {
                    Move-Item $part $file
                    break
                }
                Write-Host "Download failed or checksum mismatch: $url"
                if (Test-Path $part) { Remove-Item $part }
            }
            if (!(Test-Path $file)) { throw "Model download failed (all sources): $Name" }
        } finally { if (Test-Path $part) { Remove-Item $part } }
    }
    if ((Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Expected) { throw "Wrong model file; expected $Name" }
    return $file
}
$model = Get-Model 'sd-turbo-int.poisd' 'ba38ab96b3398e22ea631d8a457350f91833e57463199d063663308513651f36' @(
    'https://vela.suprnova.cc/dl/sd-turbo-int.poisd',
    'https://www.suprnova.cc/dl/sd-turbo-int.poisd',
    'https://huggingface.co/valereseach/vela-sd-turbo-int-v2/resolve/main/sd-turbo-int.poisd')
$vir = Get-Model 'sd-turbo-int.vir' '80c548386b613378cd6377319e28c38e8881487551ea6606611ed189381ddf17' @(
    'https://vela.suprnova.cc/dl/sd-turbo-int.vir')
$minerArgs = @('-o', $Pool, '-u', "$Wallet.$Worker", '--devices', $Devices, '--model', $model, '--vir', $vir)
if ($Batch -gt 0) { $minerArgs += @('--batch', $Batch) }
if ($Lanes -gt 0) { $minerArgs += @('--lanes', $Lanes) }
if ($Tls)         { $minerArgs += '--tls' }
& "$PSScriptRoot/supr-meow-vela.exe" @minerArgs
exit $LASTEXITCODE
