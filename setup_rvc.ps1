# PowerShell 7 on Windows. Only public base weights, no user recordings.
# The paths and checksums come from the pinned Hugging Face Git LFS pointers.
$ErrorActionPreference = 'Stop'
$directory = Join-Path $PSScriptRoot 'models/rvc'
$null = New-Item -ItemType Directory -Path $directory -Force
$rvc = 'lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d'
$applio = 'IAHispano/Applio/resolve/5cab9acca00deb55a29bc2340acbcfc3568e00b5'

function Save-RvcWeight([string]$RemotePath, [long]$Bytes, [string]$Sha256) {
    $name = [IO.Path]::GetFileName($RemotePath)
    $target = Join-Path $directory $name
    if (Test-Path -LiteralPath $target) {
        if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $Sha256) {
            throw "Checksum mismatch. Move the existing file aside before retrying: $target"
        }
        Write-Output "$name verified."
        return
    }
    foreach ($site in @('huggingface.co', 'hf-mirror.com')) {
        $stage = Join-Path $directory ([IO.Path]::GetRandomFileName() + '.part')
        [IO.File]::Open($stage, [IO.FileMode]::CreateNew).Dispose()
        try {
            Write-Output "Downloading $name from $site ..."
            curl.exe --disable --fail --location --proto '=https' --proto-redir '=https' `
                --silent --show-error --max-filesize $Bytes --connect-timeout 15 `
                --speed-limit 1024 --speed-time 45 --retry 2 -o $stage "https://$site/$RemotePath"
            if ($LASTEXITCODE -ne 0 -or (Get-Item -LiteralPath $stage).Length -ne $Bytes) {
                continue
            }
            if ((Get-FileHash -LiteralPath $stage -Algorithm SHA256).Hash -ne $Sha256) {
                Write-Warning "Ignoring $name from $site due to a checksum mismatch."
                continue
            }
            # Same-directory move, never replace an existing file.
            [IO.File]::Move($stage, $target)
            Write-Output "$name installed and verified."
            return
        } finally {
            [IO.File]::Delete($stage)
        }
    }
    throw "Could not download a verified copy of $name. Please retry."
}

Save-RvcWeight "$rvc/pretrained_v2/f0D40k.pth" 142875703 '6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09'
Save-RvcWeight "$rvc/pretrained_v2/f0G40k.pth" 73106273 '3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb'
Save-RvcWeight "$rvc/rmvpe.pt" 181184272 '6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193'
Save-RvcWeight "$applio/Resources/embedders/contentvec/pytorch_model.bin" 378342945 'd8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e'
