"""Local deployment checks. Runs without the web server or an internet connection."""
from pathlib import Path
import hashlib
import subprocess
import sys
import os

BASE = Path(__file__).resolve().parent
MODELS = {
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
    from devices import describe, device_for
    print('计算设备', describe())
    for target in {device_for('rvc'), device_for('separation')}:
        x = torch.eye(256,device=target)
        if not torch.equal(x @ x, x):
            raise RuntimeError('计算设备测试失败。')
    for file, expected in MODELS.items():
        with (BASE/'models'/file).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() != expected:
                raise RuntimeError('文件不完整，请从备份恢复 '+file)
        print('校验通过',file)
    for file in ['studio.py','devices.py','portable.py','worker.py','profiles.py','sample_quality.py','similarity.py',
                 'refinement.py','vocal_pitch.py','vocal_shift.py','vocal_repair.py',
                 'vocal_levels.py','web/refine.js','web/refine.css',
                 'audition.py','web/beauty.js','web/performer.js','web/mac.css',
                 'web/index.html','web/app.js','web/style.css','web/voices.js','web/voices.css',
                 'vendor/Applio/rvc/lib/algorithm/synthesizers.py','vendor/separation/roformer.py']:
        if not (BASE/file).is_file():
            raise RuntimeError('缺少文件 '+file)
    print('环境和已选模型文件检查通过。')


if __name__=='__main__':
    check()
