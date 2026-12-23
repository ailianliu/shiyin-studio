"""Run the real pitch network on a held, intentionally sharp synthetic vowel."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import soundfile as sf
from scipy import signal
from studio import Refinement
from voice import DEVICE
import refinement

def vowel(rate,cents):
    t=np.arange(rate*6)/rate
    hz=220*2**((cents+22*np.sin(2*np.pi*5.5*t))/1200)
    ph=np.cumsum(hz)*2*np.pi/rate
    audio=np.zeros_like(t)
    for k in range(1,32):
        f=220*k
        a=sum(x*np.exp(-.5*((f-c)/w)**2) for c,w,x in [(700,130,1.),(1220,140,.65),(2600,200,.23),(3700,200,.05)])
        audio+=(.4+a)*np.sin(k*ph)/k
    return (.7*audio/abs(audio).max()*np.clip(np.minimum(t-.1,5.9-t)*9,0,1)).astype('float32')

def measure(x):
    y=signal.sosfiltfilt(signal.butter(5,[144,310],fs=40000,output='sos',btype='bandpass'),x)
    h=np.unwrap(np.angle(signal.hilbert(y)))
    hz=np.diff(h)[40000:200000].reshape(-1,400).mean(1)*40000/(2*np.pi)
    cents=1200*np.log2(hz/220)
    return float(cents.mean()),float(abs(np.fft.rfft(cents)[22])/200)
if __name__=='__main__':
    print('DEVICE',DEVICE)
    with TemporaryDirectory() as folder:
        d=Path(folder)
        sf.write(d/'guide.wav',vowel(44100,0),44100,subtype='PCM_24')
        raw=vowel(40000,30)
        sf.write(d/'dry.wav',raw,40000,subtype='PCM_24')
        report=refinement.render(d/'dry.wav',d/'guide.wav',d/'auto.wav',Refinement(preset='auto').model_dump(),{'engine':'rvc'})
        wet,sr=sf.read(d/'auto.wav')
        before,after=measure(raw),measure(wet)
        print('bias and vibrato in cents',before,after,report)
        assert sr==40000 and len(raw)==len(wet) and np.isfinite(wet).all()
        assert abs(after[0])<abs(before[0])*.8 and abs(after[1]-before[1])<3 and report['tuned_seconds']>3
