"""Generate the bundled non-human test voice and exercise the regular training worker."""
from library import ROOT, JOBS, VOICES, write, read
import sys, shutil, subprocess

job = JOBS/('0'*31+'1')
work=job/'work'
if not (VOICES/job.name/'info.json').is_file():
    work.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ROOT/'demo/vocals.wav',work/'input000.wav')
    write(job/'request.json',dict(mode='train',name='晴窗 · 合成试音',synthetic=True,epochs=60))
    subprocess.run([sys.executable,'-X','utf8','-u',str(ROOT/'worker.py'),job.name],cwd=ROOT,check=True)
    print(read(job/'result.json'))
    shutil.rmtree(work)
