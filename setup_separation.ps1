$ErrorActionPreference = 'Stop'
$filename = 'MelBandRoformer_fp16.safetensors'
$expected = '6119aef379a6c7264e0b37db65ae1e6488b8ca4a00baf56d6d244737b8488226'
$directory = Join-Path $PSScriptRoot 'models\separation'
$null = New-Item -Path $directory -ItemType Directory -Force
$target = Join-Path $directory $filename
if ((Test-Path -LiteralPath $target) -and ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -eq $expected)) {
    Write-Host 'Mel-Band RoFormer verified.'
    return
}
$stage = "$target.part"
foreach ($site in @('huggingface.co', 'hf-mirror.com')) {
    $url = "https://$site/Kijai/MelBandRoFormer_comfy/resolve/main/$filename"
    curl.exe --fail --location --proto '=https' --proto-redir '=https' --connect-timeout 15 --speed-limit 1024 --speed-time 45 --silent --show-error --retry 2 -o $stage $url
    if (($LASTEXITCODE -eq 0) -and ((Get-FileHash -LiteralPath $stage -Algorithm SHA256).Hash -eq $expected)) {
        Move-Item -LiteralPath $stage -Destination $target -Force
        Write-Host 'Installed and verified Mel-Band RoFormer.'
        return
    }
}
throw 'Could not download verified Mel-Band RoFormer weights. Please retry.'
