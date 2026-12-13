"""Local deployment checks. Runs without the web server or an internet connection."""
from pathlib import Path
import hashlib
import subprocess
import sys
import os

BASE = Path(__file__).resolve().parent
MODELS = {
    'SoulX-Singer/model-svc.pt':'38e72d9e15be6eef3cc937daaf81421a7b5b546816786530bb9aa346cee5d43c',
    'SoulX-Singer/whisper-base.safetensors':'07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b',
    'similarity/campplus_cn_common.bin':'3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8',
    'rvc/f0D40k.pth':'6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09',
    'rvc/f0G40k.pth':'3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb',
    'rvc/pytorch_model.bin':'d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e',
    'rvc/rmvpe.pt':'6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193',
    'separation/MelBandRoformer_fp16.safetensors':'6119aef379a6c7264e0b37db65ae1e6488b8ca4a00baf56d6d244737b8488226'
}


def check():
    print('检查拾音工作室 · 只读取本机文件')
    import torch
    import imageio_ffmpeg
    import soundfile
    import fastapi
    import uvicorn
    import safetensors
    import numpy
    import scipy
    import python_multipart
    print('Python',sys.version.split()[0], '  PyTorch',torch.__version__)
    print('音频',subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),'-version']).splitlines()[0].decode())
    if not torch.cuda.is_available():
        raise RuntimeError('无法使用 NVIDIA 显卡，训练需要可用的 CUDA 驱动。')
    x = torch.eye(256,device='cuda')
    if not torch.equal(x @ x, x):
        raise RuntimeError('显卡计算测试失败。')
    print('显卡', torch.cuda.get_device_name(0))
    for file, expected in MODELS.items():
        if file.startswith('SoulX-Singer/') and not (BASE/'models/SoulX-Singer').exists():
            print('跳过未安装的可选模型',file)
            continue
        with (BASE/'models'/file).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() != expected:
                raise RuntimeError('文件不完整，请从备份恢复 '+file)
        print('校验通过',file)
    for file in ['studio.py','worker.py','profiles.py','sample_quality.py','similarity.py',
                 'refinement.py','vocal_pitch.py','vocal_shift.py','vocal_repair.py',
                 'vocal_levels.py','web/refine.js','web/refine.css',
                 'soul_engine.py','soul_layers.py','soul_whisper.py','soul_reference.py',
                 'soul_performance.py','web/soul.js','web/soul.css','audition.py','web/beauty.js',
                 'vendor/SoulX-Singer/soulxsinger/config/soulxsinger.yaml',
                 'vendor/SoulX-Singer/soulxsinger/models/soulxsinger_svc.py',
                 'web/index.html','web/app.js','web/style.css','web/voices.js','web/voices.css',
                 'vendor/Applio/rvc/lib/algorithm/synthesizers.py','vendor/separation/roformer.py']:
        if not (BASE/file).is_file():
            raise RuntimeError('缺少文件 '+file)
    print('环境和已选模型文件检查通过。')


if __name__=='__main__':
    check()
