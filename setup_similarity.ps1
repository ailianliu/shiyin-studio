$ErrorActionPreference = 'Stop'
$filename = 'campplus_cn_common.bin'
$expected = '3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8'
$revision = '0817bacbf3f87a85962e3b7bbe231ff3c606f404'
$directory = Join-Path $PSScriptRoot 'models\similarity'
$null = New-Item -Path $directory -ItemType Directory -Force
$target = Join-Path $directory $filename
if ((Test-Path -LiteralPath $target) -and ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -eq $expected)) {
    Write-Host 'CAM++ verified.'
    return
}
$stage = "$target.part"
foreach ($site in @('huggingface.co', 'hf-mirror.com')) {
    $url = "https://$site/funasr/campplus/resolve/$revision/$filename"
    curl.exe --fail --location --proto '=https' --proto-redir '=https' --connect-timeout 15 --speed-limit 1024 --speed-time 45 --silent --show-error --retry 2 -o $stage $url
    if (($LASTEXITCODE -eq 0) -and ((Get-FileHash -LiteralPath $stage -Algorithm SHA256).Hash -eq $expected)) {
        Move-Item -LiteralPath $stage -Destination $target -Force
        Write-Host 'Installed and verified CAM++.'
        return
    }
}
throw 'Could not download verified CAM++ weights. Please retry.'
