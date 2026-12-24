"""GPU smoke test using only the built-in synthetic singer and generated tones."""
from io import BytesIO
from pathlib import Path
import tempfile
import time

import numpy as np
import soundfile as sf

from audition import render_pair
from library import ROOT, VOICES, catalog
from mixing import mix
from refinement import render
from voice import convert, DEVICE, MODELS, RMVPE0Predictor
from vocal_repair import LocalRepair


def say(p,text):
    print(round(p*100),text,flush=True)


def check():
    start = time.monotonic()
    demo = next(v for v in catalog(VOICES) if v.get('demo'))
    origin = dict(voice=demo['id'],engine='rvc',octave=0,blend=.45)
    settings = dict(preset='studio',tune=58,stability=62,vibrato=96,level=58,breath=30,tone=48,repair=True)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        src = ROOT/'demo/vocals.wav'
        original, revised = root/'dry.wav', root/'refined.wav'
        convert(src,VOICES/demo['id']/'voice.safetensors',original,0,.45,say)
        saved = original.read_bytes()
        report = render(original,src,revised,settings,origin,say)
        print('demo report',report,flush=True)
        assert report['tuned_seconds']>0 and report['checked_seconds']>0
        before, after = sf.read(original)[0], sf.read(revised)[0]
        assert sf.info(revised).samplerate==40000 and before.shape==after.shape
        assert np.isfinite(after).all() and np.max(abs(after))<=.991
        assert .85 < np.linalg.norm(after)/np.linalg.norm(before) < 1.15
        mix(revised,ROOT/'demo/music.wav',root/'mix.wav',beauty='natural',focus=settings['level'],beauty_output=root/'beauty.wav')
        assert sf.info(root/'mix.wav').frames==sf.info(ROOT/'demo/music.wav').frames
        (root/'vocals.wav').write_bytes(src.read_bytes())
        raw, wet, pos = render_pair(original,4.235,'off',0,refine=settings,origin=origin)
        assert pos==4.235 and raw!=wet
        a,b = (sf.read(BytesIO(x))[0] for x in (raw,wet))
        assert a.shape==b.shape==(12*44100,2)
        assert original.read_bytes()==saved
        print('preview and mix OK',flush=True)

        # Force one local retry using a synthetic guide, with an artificial
        # 100 ms pitch doubling in the middle of the dry vowel.
        r = LocalRepair(origin,RMVPE0Predictor(MODELS/'rmvpe.pt',DEVICE))
        t = np.arange(3*40000)/40000
        x = .25*np.sin(2*np.pi*220*t)
        x[40000-200:44000-200] = .25*np.sin(2*np.pi*440*t[40000-200:44000-200])
        hz = np.full(300,220.,dtype='float32')
        wrong = hz.copy()
        wrong[100:110] = 440
        source = .25*np.sin(2*np.pi*220*np.arange(3*16000)/16000)
        ok = r.attempt(x,source.astype('float32'),wrong,hz,100,110)
        assert r.singer is not None and np.isfinite(x).all()
        print('local resynthesis verified and accepted:',ok,flush=True)
    print('elapsed',round(time.monotonic()-start,2),'s')


if __name__=='__main__':
    check()
