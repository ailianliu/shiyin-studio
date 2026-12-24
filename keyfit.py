"""Choose one integer transposition for the entire song using the selected voice."""
import math

MISSING_VOICE = '这个版本的清唱音高资料不够。请先用清唱训练，或改用手动变调。'


def pitch_octaves(octave=0, semitones=0):
    """RVC and the reference contour must receive the identical F0 multiplier."""
    if (octave not in (-1,0,1) or type(semitones) is not int or
            abs(semitones)>11 or (semitones and octave)):
        raise ValueError('整曲变调和人声八度不能叠加。')
    return semitones/12 if semitones else octave


def voice_range(profile, version):
    """Pitch distribution of singing samples used by the selected training run."""
    if not version:
        raise ValueError(MISSING_VOICE)
    used = set(version.get('sample_ids',[]))
    hist = [0.]*128
    for row in profile.get('samples',[]):
        if row['id'] not in used or row.get('guide_step') not in ('melody','variety'):
            continue
        bins = row.get('pitches',[])
        if len(bins)!=128 or not all(math.isfinite(p) and p>=0 for p in bins):
            continue
        for i in range(31,96):
            hist[i] += bins[i]
    seconds = sum(hist)
    if seconds < 6.:
        raise ValueError(MISSING_VOICE)
    def percentile(q):
        need = seconds*q
        for note, weight in enumerate(hist):
            need -= weight
            if need <= 0:
                return note
    return tuple(percentile(p) for p in (.10,.50,.90))


def song_range(f0, rms):
    """Unvoiced gaps, faint separation bleed and momentary jumps should not set the key."""
    import numpy as np
    from scipy.ndimage import median_filter
    pitch = np.asarray(f0,dtype=float)
    level = np.asarray(rms,dtype=float)
    if pitch.shape!=level.shape or pitch.ndim!=1:
        raise ValueError('旋律与音量的长度不一致。')
    active = (pitch>=55) & (pitch<=1050) & np.isfinite(level) & (level>.0001)
    if np.any(active):
        active &= level > np.percentile(level[active],90)*.04
    clean = median_filter(np.where(active,pitch,0.),size=9,mode='constant')
    notes = clean[(clean>0)&active]
    if len(notes)<100:
        raise ValueError('可识别的旋律不足 1 秒，请检查人声分轨，或改用手动变调。')
    return tuple(float(v) for v in np.percentile(69+12*np.log2(notes/440.),[10,50,90]))


def choose_shift(voice, song):
    """Penalize range overflow, a mismatched vocal center and large backing shifts."""
    lo, mid, hi = voice
    bottom, center, top = song
    def cost(shift):
        fit = .60*(center+shift-mid)**2
        strain = .20*(max(0,lo-bottom-shift)**2 + max(0,top+shift-hi)**2)
        # Large shifts alter the sound of every instrument. Avoid forcing all
        # peaks into the training range at the expense of the rest of the song.
        return fit + strain + .4*shift**2, abs(shift)
    return min(range(-11,12),key=cost)


def recommend(source, profile, version, progress):
    """Measure the isolated lead only. Store no recording or pitch trace."""
    import numpy as np
    import soundfile as sf
    from voice import RMVPE0Predictor, MODELS, DEVICE
    from refinement import _read, _to16, _contour
    limits = voice_range(profile,version)
    progress(.01,'分析清唱音域和原唱旋律')
    predictor = RMVPE0Predictor(MODELS/'rmvpe.pt',DEVICE)
    with sf.SoundFile(source) as track:
        if track.samplerate!=44100 or not len(track):
            raise ValueError('自动选调需要有效的 44.1 kHz 原人声。')
        size = (len(track)+440)//441
        pitch, level = np.zeros((2,size),dtype='float32')
        for a in range(0,size,2000):
            b = min(size,a+2000)
            left, right = max(0,a-100),min(size,b+100)
            clip = _to16(_read(track,left,right),track.samplerate)
            core = slice(a-left,b-left)
            pitch[a:b] = _contour(predictor,clip,right-left)[core]
            level[a:b] = np.sqrt(np.mean(clip.reshape(-1,160)[core]**2,axis=1))
            progress(.02+.96*b/size, f'分析主歌与副歌的音高 · {b//100} / {size//100} 秒')
    shift = choose_shift(limits,song_range(pitch,level))
    progress(1.,'自动选调 · '+describe(shift))
    return shift


def describe(shift):
    return ('升' if shift>0 else '降')+str(abs(shift))+' 个半音' if shift else '保持原调'
