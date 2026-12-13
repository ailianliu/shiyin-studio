from pathlib import Path
from mixing import normalize, mix
from voice import train, convert
def show(p, message):
    print(round(p*100), message, flush=True)
if __name__ == '__main__':
    out=Path('.cache/check')
    out.mkdir(exist_ok=True, parents=True)
    normalize(Path('demo/vocals.wav'),out/'train.wav',40000,1)
    print(train([out/'train.wav'],out/'voice.safetensors',2,show))
    convert(Path('demo/vocals.wav'),out/'voice.safetensors',out/'new.wav',0,.48,show)
    mix(out/'new.wav',Path('demo/music.wav'),out/'final.wav')
