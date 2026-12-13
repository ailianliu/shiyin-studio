"""Re-sing only confirmed isolated glitches, using the take's actual RVC model."""
import re
import numpy as np
from scipy.signal import resample_poly

from library import VOICES, read


def original_model(origin):
    """Never follow a later change to the voice bank's active version."""
    key = origin.get('voice','')
    if not re.fullmatch('[a-f0-9]{32}',key):
        return None
    root = VOICES/key
    if not (root/'info.json').is_file():
        return None
    bank = read(root/'info.json')
    if bank.get('id') != key:
        return None
    versions = bank.get('versions',[])
    if not versions:
        path = root/'voice.safetensors'
        return path if not origin.get('voice_version') and path.is_file() else None
    # Earlier manifests carried only the human-readable " · V3" suffix.
    version = origin.get('voice_version')
    if version is None:
        match = re.search(r' · V([0-9]+)$', origin.get('name',''))
        if match:
            version = next((v['id'] for v in versions if v['number']==int(match[1])),None)
    if (not version or not re.fullmatch('[a-f0-9]{32}',version)
            or not any(v['id']==version for v in versions)):
        return None
    path = root/'versions'/version/'voice.safetensors'
    return path if path.is_file() and not (path.parent/'saturation.json').exists() else None


def _periodicity(samples, hz):
    # Double check the physical periods before trusting an octave estimate.
    lag = round(40000/hz)
    if len(samples) < lag*2:
        return 0.
    left,right = samples[:-lag],samples[lag:]
    return float((2*np.dot(left,right))/(np.dot(left,left)+np.dot(right,right)+1.e-10))


def _splice(dry, candidate, start, end, hz):
    # Choose a common displacement of at most one period to make both joins
    # coherent. Keep the lyric in place, and match the neighbouring level.
    fade = 800
    left, right = start-fade, end+fade
    radius = min(760,round(40000/hz))
    if left < radius or right+radius >= len(dry):
        return False
    fit = np.zeros(radius*2+1)
    for ix in (left, end):
        ref = dry[ix:ix+fade]
        run = candidate[ix-radius:ix+fade+radius]
        fit += np.correlate(run,ref,mode='valid') / (np.dot(ref,ref)+1.e-8)
    shift = int(np.argmax(fit))-radius
    part = candidate[left+shift:right+shift].copy()
    raw = dry[left:right]
    ratio = np.linalg.norm(raw)/(np.linalg.norm(part)+1.e-9)
    if not .08 < ratio < 12:
        return False
    part *= ratio
    if np.max(np.abs(part)) > max(.98, 1.4*np.max(np.abs(raw))):
        return False
    ramp = np.sin(np.linspace(0.,np.pi/2,fade))**2
    part[:fade] = raw[:fade]*(1-ramp)+part[:fade]*ramp
    part[-fade:] = raw[-fade:]*ramp+part[-fade:]*(1-ramp)
    dry[left:right] = part
    return True


class LocalRepair:
    def __init__(self, origin, predictor):
        self.origin, self.predictor = origin, predictor
        self.singer = None

    def attempt(self, audio, source16, f0, target, a, b):
        """Return False rather than replacing a doubtful note or missing model."""
        hz = float(np.median(target[a:b]))
        old = float(np.median(f0[a:b]))
        if not 60 <= hz <= 1000 or not 55 <= old <= 1100:
            return False
        # RMVPE timestamps are frame centres. Need three physical cycles
        # and a consistent alternative period, not just a detector outlier.
        start, end = a*400-200,b*400-200
        note = audio[start:end]
        if len(note)*min(hz,old)<3*40000 or _periodicity(note,old)<.6:
            return False
        if _periodicity(note,hz)>.75 and abs(old/hz-2)>.1:
            return False
        lo, hi = max(0,a-90), min(len(f0),b+90)
        if (hi-lo)%2:
            hi -= 1
        if hi-lo < 35:
            return False
        if self.singer is None:
            model = original_model(self.origin)
            if model is None:
                return False
            from voice import PatchSinger
            self.singer = PatchSinger(model)
        clip = source16[lo*160:hi*160]
        blend = self.origin.get('blend',.45)*.72
        candidate = self.singer(clip, target[lo:hi], blend)
        # Validate the regenerated note with the same detector and a
        # separate waveform check. Do not splice an uncertain replacement.
        measured = self.predictor.infer_from_audio(resample_poly(candidate,2,5))[a-lo:b-lo]
        if len(measured)!=b-a or np.mean(np.abs(measured/hz-1) < .04) < .75:
            return False
        i, j = start-lo*400, end-lo*400
        if _periodicity(candidate[i:j],hz)<.55:
            return False
        return _splice(audio[lo*400:hi*400],candidate,i,j,hz)
