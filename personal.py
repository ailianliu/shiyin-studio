"""Per-voice, per-model tuning. The UI receives settings, never spectral profiles."""
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from library import read, write


Beauty = Literal['off','natural','warm','bright','clear']


class Refinement(BaseModel, extra="forbid"):
    preset: Literal['off','natural','studio','strong'] = 'off'
    tune: int = Field(58, ge=0, le=100, strict=True)
    stability: int = Field(62, ge=0, le=100, strict=True)
    vibrato: int = Field(96, ge=0, le=100, strict=True)
    level: int = Field(58, ge=0, le=100, strict=True)
    breath: int = Field(30, ge=0, le=100, strict=True)
    tone: int = Field(48, ge=0, le=100, strict=True)
    range_tone: int = Field(0, ge=0, le=100, strict=True)
    repair: bool = Field(True, strict=True)

    @model_validator(mode='before')
    @classmethod
    def defaults(cls, obj):
        if isinstance(obj, dict):
            for key, values in [('natural', (32,35,100,34,18,25)), ('strong', (78,78,88,72,45,65))]:
                if obj.get('preset') == key:
                    return {**dict(zip(('tune','stability','vibrato','level','breath','tone'),values)), **obj}
        return obj


class Tuning(BaseModel, extra='forbid', strict=True):
    blend: float = Field(ge=0, le=.85)
    beauty: Beauty
    beauty_amount: int = Field(ge=0, le=100)
    music_db: int = Field(ge=-24, le=12)
    vocal_db: int = Field(ge=-24, le=12)
    reverb: int = Field(ge=0, le=100)
    refine: Refinement

    @model_validator(mode='after')
    def complete(self):
        if abs(self.blend*20-round(self.blend*20))>1.e-7:
            raise ValueError('音色融合度的步长是 5%。')
        return self


class SaveTuning(BaseModel, extra='forbid'):
    version: str = Field(pattern='^[0-9a-f]{32}$')
    settings: Tuning | None


class Personal(BaseModel, extra='forbid'):
    recommended: Tuning
    custom: Tuning | None = None
    note: str = Field(max_length=120)


def load(folder):
    """Read only small, validated settings. No audio work on UI refresh."""
    path = folder/'personal.json'
    if not path.is_file() or (folder/'saturation.json').exists():
        return None
    try:
        return Personal.model_validate(read(path)).model_dump()
    except (OSError, ValueError):
        return None


def save_custom(folder, settings):
    data = load(folder)
    if not data:
        raise ValueError('这一版还没有个人调音推荐。')
    data['custom'] = settings.model_dump() if settings else None
    write(folder/'personal.json',data)
    return data


def _signature(path, limit=180):
    """Mean relative band powers of active 40 ms frames and robust dynamic range."""
    import numpy as np
    import soundfile as sf
    from scipy.fft import rfft, rfftfreq

    with sf.SoundFile(path) as track:
        rate = track.samplerate
        if rate not in (40000,44100) or len(track)<rate//2:
            raise ValueError('需要清晰的人声。')
        # Use multiple interior excerpts on very long inputs, bounded memory
        # even if one training clip spans the entire hour.
        size = min(len(track), limit*rate)
        parts = 1 if size==len(track) else 5
        segments = []
        for i in range(parts):
            track.seek((2*i+1)*len(track)//(2*parts)-size//(2*parts))
            segments.append(track.read(size//parts, dtype='float32',always_2d=True).mean(axis=1))
    signal = np.concatenate(segments)
    window = np.hanning(rate//25).astype('float32')
    frames = np.lib.stride_tricks.sliding_window_view(signal,len(window))[::len(window)//2]
    edges = np.searchsorted(rfftfreq(len(window),1/rate),[80,280,650,2300,4900,8900,14000])
    energy = []
    for start in range(0,len(frames),512):
        power = np.abs(rfft(frames[start:start+512]*window))**2
        energy.append(np.add.reduceat(power,edges,axis=1)[:,:-1])
    bands = np.concatenate(energy)
    total = bands.sum(axis=1)
    levels = 10*np.log10((total+1.e-9)/(.1875*len(window)**2))
    active = levels>max(-65,np.percentile(levels,90)-21)
    if active.sum()<20 or not np.isfinite(levels).all():
        raise ValueError('人声片段过短或过于安静。')
    # Equal weight per frame, then per recording. A loud vowel or a long
    # recording should not determine the EQ for the whole voice bank.
    relative = bands[active]/total[active,None]
    db = 10*np.log10(relative.mean(axis=0)+1.e-10)
    spread = np.diff(np.percentile(levels[active],[10,90]))[0]
    edge = np.percentile(10*np.log10(relative[:,3:5].sum(axis=1)+1.e-10),90)
    return np.r_[db[:5],spread,edge]


def _style(source, reference, rendered):
    """Compare real EQ, compression and de-essing on the same sung phrase."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from mixing import polish

    def cost(features, strength):
        # Favour the vowel range and intelligibility. Sibilance depends more
        # on the microphone. Avoid chasing it or heavily compressing a voice.
        error = np.clip(features[:5]-reference[:5],-5.,5.)
        score = np.dot(error**2,[1.,.8,1.,.6,.12])
        return score + .05*(features[5]-reference[5])**2 + .00016*strength**2

    best = (cost(rendered,0),'off',0)
    with TemporaryDirectory(prefix='shiyin-fit-') as temp:
        dry,wet = Path(temp)/'voice.wav',Path(temp)/'processed.wav'
        samples,rate = sf.read(source,frames=20*40000,dtype='float32',always_2d=True)
        sf.write(dry,resample_poly(samples.mean(axis=1),44100,rate),44100,subtype='FLOAT')
        for style in ('natural','warm','bright','clear'):
            for amount in (35,50,65):
                polish(dry,wet,style,amount)
                best = min(best,(cost(_signature(wet),amount),style,amount))
    return best[1:]


def _settings(signature, seconds, pitch, style, amount, drift):
    """Bounded listening defaults. Keep the song's own key, timing and output format."""
    import numpy as np

    def bounded(value, lo, hi):
        return int(round(float(np.clip(value,lo,hi))))

    bass,low_mid,mid,presence,treble,spread,edge = signature
    # A large, well-populated retrieval bank can support a higher blend.
    # Dial it back for sparse recordings and very narrow note coverage.
    # The inclusive interval between the 5th and 95th percentile notes
    # covers pitch+1 semitone bins.
    steps = min(4,int(seconds//120),int((pitch+1)//4))
    blend = (45+5*steps)/100
    full = bass>-3.2
    # Do not try to correct the user's personal intonation on a cover:
    # its melody comes from the original. Protect a wider expressive range.
    protection = bounded(92+.45*pitch,92,100)
    refine = Refinement(preset='studio',tune=bounded(58-.22*pitch,50,58),
                        stability=bounded(62-.18*pitch,54,62),vibrato=protection,
                        level=bounded(55+2.1*(spread-14)-.13*(amount-35),40,68),
                        breath=bounded(26+.9*(treble+17),18,35),
                        tone=bounded(48+1.6*(edge+12)+5*max(0,drift),36,67),
                        repair=True)
    return Tuning(blend=blend,beauty=style,beauty_amount=amount,
                  music_db=0,vocal_db=int(mid < -9.5 and presence < -12),
                  reverb=10 if full else 12,refine=refine)


def calibrate(root, folder, reference, rows):
    """Run once at training time or when upgrading a pre-existing bank."""
    import numpy as np

    if (folder/'saturation.json').exists() or (folder/'personal.json').exists():
        return None
    active = [s for s in rows if s.get('enabled') and s.get('guide_step')!='speech']
    sung = [s for s in active if s.get('guide_step') in ('melody','variety')]
    pool = sung or active
    if not pool:
        return None
    signatures = []
    for i in np.linspace(0,len(pool)-1,min(12,len(pool)),dtype=int):
        try:
            signatures.append(_signature(root/'samples'/pool[i]['id']/'clean.wav'))
        except (ValueError, RuntimeError, OSError):
            continue
    if not signatures:
        return None
    bank = np.median(signatures,axis=0)
    bins = np.sum([s.get('pitches',[0.]*128) for s in pool],axis=0)
    width = 0
    if bins.sum()>0:
        width = int(np.diff(np.searchsorted(np.cumsum(bins),bins.sum()*np.array([.05,.95])))[0])
    seconds = sum(s.get('voiced',0) for s in pool)
    source = folder/'resynthesis.wav'
    style,amount,drift = 'natural',35,0.
    if reference.is_file() and source.is_file():
        ref,same = _signature(reference),_signature(source)
        style,amount = _style(source,ref,same)
        drift = float(same[1]-ref[1])
    settings = _settings(bank,seconds,width,style,amount,drift)
    focus = {'natural':'平衡强弱和齿音','warm':'补一点厚度','bright':'增加明亮度',
             'clear':'轻收低中频，突出咬字','off':'保留原有音色'}[style]
    label = '清唱' if sung else '录音'
    note = f'参考 {len(signatures)} 段{label}，{focus}。'
    data = Personal(recommended=settings,note=note).model_dump()
    write(folder/'personal.json',data)
    return data


def upgrade(root, info):
    """Prepare older versions once. Never reset an existing personal choice."""
    for version in info.get('versions',[]):
        folder = root/'versions'/version['id']
        if not folder.is_dir() or (folder/'personal.json').exists():
            continue
        used = set(version.get('sample_ids',[]))
        rows = [s for s in info['samples'] if s['id'] in used]
        calibrate(root,folder,root/'reference.wav',rows)


if __name__ == '__main__':
    from library import VOICES, catalog
    for bank in catalog(VOICES):
        if bank.get('schema') and not bank.get('demo'):
            upgrade(VOICES/bank['id'],bank)
