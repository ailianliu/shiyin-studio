"""Run two real training versions, evaluate, roll back and render in an isolated library."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import profiles
from library import ROOT, read, uid


def show(p, message):
    print(f'{p:5.1%}  {message}',flush=True)


def main(temp):
    signal, sr = sf.read(ROOT/'demo/vocals.wav',dtype='float32')
    # Change the register to keep the reference distinct from the probe.
    one, extra = temp/'first.wav', temp/'extra.wav'
    sf.write(one,resample_poly(signal,5,4,axis=0),sr)
    sf.write(extra,resample_poly(signal[:10*sr],4,5,axis=0),sr)
    dest = temp/'profiles'
    def task(mode, files, key=''):
        jid = uid()
        work = temp/jid
        work.mkdir()
        opts = dict(name='测试清唱', mode=mode, epochs=1, profile=key, names=[p.name for p in files])
        return profiles.process(opts,files,work,jid,show)
    with patch.object(profiles,'VOICES',dest):
        profile = task('ingest',[one,one])['profile']
        manifest = dest/profile/'info.json'
        info = read(manifest)
        print(profiles.view(info)['last_import'])
        assert len(info['samples'])==1 and len(info['last_import']['skipped'])==1
        assert task('train',[],profile)['evaluated']
        first = read(manifest)
        first_ver = first['current']
        first_model = profiles.model_path(first)
        assert first['reference']['held_out'] and first_model.is_file()
        assert task('train',[extra],profile)['evaluated']
        second = read(manifest)
        current = profiles.get_version(second)
        assert current['total_epochs']==2 and current['resumed'] and current['parent']==1
        assert second['reference']==first['reference'] and len(second['samples'])==2
        for v in second['versions']:
            wav = dest/profile/'versions'/v['id']/'preview.wav'
            assert v['preview'] and abs(sf.info(wav).duration-12)<.01
            source, rate = sf.read(dest/profile/'reference.wav')
            heard, out_rate = sf.read(wav.with_name('resynthesis.wav'))
            assert rate==out_rate==profiles.RATE and source.shape==heard.shape
            assert np.all(np.isfinite(heard)) and not np.allclose(source,heard,atol=1e-4)
            assert -1<=v['score']<=1
            print(f"V{v['number']} score={v['score']}, samples={len(v['sample_ids'])}, trained={v['duration']}s")
        profiles.activate(second, first_ver)
        assert profiles.model_path(read(manifest)) == first_model
        assert profiles.view(read(manifest))['new_count']==1
        from voice import convert
        convert(ROOT/'demo/vocals.wav',first_model,temp/'test.wav',0,.45,show)
        assert sf.info(temp/'test.wav').duration==29
        print('PASS: persistent ingest, hold-out reference, scores, continuation, rollback, rendering.')


if __name__=='__main__':
    with TemporaryDirectory(dir=ROOT/'.cache') as tmp:
        main(Path(tmp))
