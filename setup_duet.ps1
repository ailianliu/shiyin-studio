# Optional local BS-RoFormer weights for male/female duets. No recordings leave this PC.
$ErrorActionPreference = 'Stop'
$name = 'bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt'
$sha = '3cf11736d1b42a11ae55d8299316585921477dd2a671b24b663660846ca9861b'
$bytes = 527119779
$directory = Join-Path $PSScriptRoot 'models\duet'
$null = New-Item -Path $directory -ItemType Directory -Force
$target = Join-Path $directory 'male-female.ckpt'

function Test-DuetWeight([string]$Path) {
    return (Test-Path -LiteralPath $Path -PathType Leaf) -and
        ((Get-Item -LiteralPath $Path).Length -eq $bytes) -and
        ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $sha)
}

if (Test-DuetWeight $target) {
    Write-Host 'Verified the local duet model.'
    return
}

$stage = "$target.part"
$urls = @(
    "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/$name",
    "https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Roformer/BandSplit/$name"
)
foreach ($url in $urls) {
    if ((Test-Path -LiteralPath $stage) -and ((Get-Item -LiteralPath $stage).Length -ge $bytes) -and !(Test-DuetWeight $stage)) {
        Move-Item -LiteralPath $stage -Destination "$stage.$([guid]::NewGuid()).bad"
    }
    if (!(Test-DuetWeight $stage)) {
        Write-Host "Downloading the optional duet model from $([uri]::new($url).Host) ..."
        curl.exe --disable --fail --location --proto '=https' --proto-redir '=https' --connect-timeout 20 --speed-limit 1024 --speed-time 90 --continue-at - --max-filesize $bytes --retry 2 -o $stage $url
    }
    if (Test-DuetWeight $stage) {
        if (Test-Path -LiteralPath $target) {
            Move-Item -LiteralPath $target -Destination "$target.$([guid]::NewGuid()).bak"
        }
        Move-Item -LiteralPath $stage -Destination $target
        Write-Host 'Installed and verified the duet model.'
        return
    }
}
throw 'Could not download verified duet weights. Run setup_duet.ps1 again to resume.'
