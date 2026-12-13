"""Optional offline GPU smoke and control test, no real singer or user recordings."""
import tempfile
from pathlib import Path
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

import soul_engine
from soul_reference import DEMO_ID
from voice import RMVPE0Predictor, MODELS, DEVICE


def sustained_vowel():
    # Formant-filtered harmonic stack with a straight held A3.
    t = np.arange(44100*5)/44100.
    signal = np.zeros_like(t)
    for k in range(1, 33):
        f = k*220
        gain = sum(s*np.exp(-.5*((f-centre)/width)**2) for centre,width,s in
                   [(700,130,1.),(1220,140,.65),(2600,200,.23),(3700,200,.05)])
        signal += (.2+gain)*np.sin(2*np.pi*f*t)/k
    signal *= np.clip(np.minimum(t-.25,4.8-t)*7,0,1)
    return .7*signal/np.max(abs(signal))


def check():
    torch.set_num_threads(6)
    pitch = RMVPE0Predictor(MODELS/'rmvpe.pt',DEVICE)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        wav, output = root/'held-note.wav',root/'generated.wav'
        sf.write(wav,sustained_vowel(),44100)
        for style in ('original','expressive'):
            start=time.monotonic()
            soul_engine.convert(wav,output,dict(id=DEMO_ID,demo=True),
                                dict(performance=style,performance_amount=65,octave=0),lambda *_:None)
            x, sr=sf.read(output,dtype='float32')
            assert sr==40000 and len(x)==5*sr and np.isfinite(x).all()
            f=pitch.infer_from_audio(resample_poly(x,2,5))[120:440]
            assert np.mean(f>0)>.9 and abs(np.median(f)-220)<10, 'unexpected pitch'
            cents=1200*np.log2(np.clip(f,205,235)/220)
            bins=np.fft.rfftfreq(len(cents),.01)
            amp=abs(np.fft.rfft(cents-cents.mean()))*2/len(cents)
            band=(bins>=4.5)&(bins<=6.5)
            modulation=round(float(np.linalg.norm(amp[band])),2)
            print(style, 'pitch', np.median(f), 'Hz, 4.5-6.5 Hz band',modulation,
                  'cents, elapsed',round(time.monotonic()-start,1),'s')
            if style=='original':
                baseline=modulation
            else:
                assert modulation>baseline+3, 'vibrato did not transfer'
        print('peak GPU memory GiB',round(torch.cuda.max_memory_allocated()/2**30,2))


if __name__=='__main__':
    check()
