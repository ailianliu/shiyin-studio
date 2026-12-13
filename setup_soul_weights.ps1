# PowerShell 7. Download only public model data, verify SHA-256 before publishing.
param([ValidateSet('all','singer','whisper')]$Model='all')
$ErrorActionPreference='Stop'
$root = (New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'models/SoulX-Singer')).FullName
function Save-SoulModel([string]$Name, [long]$Size, [string]$Sha256, [string[]]$Urls) {
    $target = Join-Path $root $Name
    if (Test-Path -LiteralPath $target) {
        if ((Get-FileHash -LiteralPath $target).Hash -eq $Sha256) {return}
        throw "Existing file has unexpected checksum: $target"
    }
    $scratch=(New-Item -ItemType Directory -Force -Path "$target.chunks").FullName
    $block=[long]8MB
    $n=[int][Math]::Ceiling($Size/$block)
    0..($n-1) | ForEach-Object -ThrottleLimit 8 -Parallel {
        $index=[long]$_
        $piece=Join-Path $using:scratch "$index"
        $start=$index*$using:block
        $end=[Math]::Min(($index+1)*$using:block-1,$using:Size-1)
        $need=$end-$start+1
        if((Test-Path -LiteralPath $piece) -and (Get-Item -LiteralPath $piece).Length -eq $need){return}
        foreach($url in $using:Urls){
            curl.exe -fsSL --max-time 75 --connect-timeout 12 --retry 1 --max-filesize $need -r "$start-$end" -o "$piece.incoming" $url
            if($LASTEXITCODE -eq 0 -and (Get-Item -LiteralPath "$piece.incoming").Length -eq $need){
                [IO.File]::Move("$piece.incoming",$piece,$true)
                return
            }
        }
        throw "Unable to retrieve part $index"
    }
    $stage="$target.joining"
    $output=[IO.File]::Create($stage)
    try {
        for($i=0;$i -lt $n;$i++){
            $file=[IO.File]::OpenRead((Join-Path $scratch "$i"))
            try {$file.CopyTo($output)} finally {$file.Dispose()}
        }
    } finally {$output.Dispose()}
    if((Get-FileHash -LiteralPath $stage).Hash -ne $Sha256){throw "SHA mismatch $Name"}
    [IO.File]::Move($stage,$target)
    for($i=0;$i -lt $n;$i++){[IO.File]::Delete((Join-Path $scratch "$i"))}
    if([IO.Directory]::GetFileSystemEntries($scratch).Length -eq 0){[IO.Directory]::Delete($scratch)}
    Write-Output "$Name verified"
}
if($Model -ne 'singer'){
Save-SoulModel 'whisper-base.safetensors' 290403936 '07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b' @(
  'https://huggingface.co/openai/whisper-base/resolve/main/model.safetensors',
  'https://hf-mirror.com/openai/whisper-base/resolve/main/model.safetensors')
}
if($Model -ne 'whisper'){
Save-SoulModel 'model-svc.pt' 2793965154 '38e72d9e15be6eef3cc937daaf81421a7b5b546816786530bb9aa346cee5d43c' @(
  'https://modelscope.cn/models/Soul-AILab/SoulX-Singer/resolve/master/model-svc.pt',
  'https://huggingface.co/Soul-AILab/SoulX-Singer/resolve/main/model-svc.pt',
  'https://hf-mirror.com/Soul-AILab/SoulX-Singer/resolve/main/model-svc.pt')
}
