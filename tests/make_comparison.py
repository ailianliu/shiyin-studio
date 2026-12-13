"""Rebuild the tiny, read-only A/B listening example, with no user data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from scipy.signal import resample_poly
import soundfile as sf
import shutil
from library import ROOT, read, write, uid
import profiles


def main(temp):
    def progress(p,m):
        print(f'{p:.1%}',m,flush=True)
    x,rate = sf.read(ROOT/'demo/vocals.wav',dtype='float32')
    corpus = temp/'voices'
    with patch.object(profiles,'VOICES',corpus):
        key = ''
        for i, (up,down) in enumerate([(5,4),(9,8)]):
            job = uid()
            work = temp/job
            work.mkdir()
            clip = work/'tone.wav'
            sf.write(clip,resample_poly(x,up,down,axis=0),rate)
            opts = dict(name='晴窗 · 对比示例',mode='train',profile=key,epochs=15)
            result = profiles.process(opts,[clip],work,job,progress)
            assert result['evaluated']
            key = result['profile']
        folder = corpus/key
        info = profiles.view(read(folder/'info.json'))
        target = ROOT/'web'/'example'
        target.mkdir(exist_ok=True)
        shutil.copyfile(folder/'reference.wav',target/'reference.wav')
        for v in info['versions']:
            shutil.copyfile(folder/'versions'/v['id']/'preview.wav',target/f"v{v['number']}.wav")
            print(v)
        write(target/'compare.json',dict(versions=info['versions'],reference=info['reference']))


if __name__=='__main__':
    (ROOT/'.cache').mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT/'.cache') as temp:
        main(Path(temp))
