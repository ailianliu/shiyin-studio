"""Download the five Shiyin base weights and CAM++ with resumable, checked transfers."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess, hashlib, os, time, sys, shutil
from check_install import MODELS
ROOT=Path(__file__).resolve().parent/'models'
RVC='lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/'
FILES={
 'rvc/rmvpe.pt':(181184272, RVC+'rmvpe.pt'),
 'rvc/pytorch_model.bin':(378342945,'IAHispano/Applio/resolve/5cab9acca00deb55a29bc2340acbcfc3568e00b5/Resources/embedders/contentvec/pytorch_model.bin'),
 'rvc/f0G40k.pth':(73106273,RVC+'pretrained_v2/f0G40k.pth'),
 'rvc/f0D40k.pth':(142875703,RVC+'pretrained_v2/f0D40k.pth'),
 'separation/MelBandRoformer_fp16.safetensors':(456479072,'Kijai/MelBandRoFormer_comfy/resolve/main/MelBandRoformer_fp16.safetensors'),
 'similarity/campplus_cn_common.bin':(28036335,'funasr/campplus/resolve/0817bacbf3f87a85962e3b7bbe231ff3c606f404/campplus_cn_common.bin')
}
CHINA={
 'similarity/campplus_cn_common.bin':'iic/speech_campplus_sv_zh-cn_16k-common/resolve/master/campplus_cn_common.bin',
 'rvc/pytorch_model.bin':'tardigrade4ai/Applio/resolve/master/Resources/embedders/contentvec/pytorch_model.bin',
 'rvc/rmvpe.pt':'weizuo/rvc-model/resolve/master/assets/rmvpe/rmvpe.pt',
 'rvc/f0G40k.pth':'weizuo/rvc-model/resolve/master/assets/pretrained_v2/f0G40k.pth',
 'rvc/f0D40k.pth':'weizuo/rvc-model/resolve/master/assets/pretrained_v2/f0D40k.pth',
 'separation/MelBandRoformer_fp16.safetensors':'Kijai/MelBandRoFormer_comfy/resolve/master/MelBandRoformer_fp16.safetensors',
}
def verify(p,key):
 if not (p.is_file() and p.stat().st_size==FILES[key][0]): return False
 with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()==MODELS[key]
def download(key,workers):
 target=ROOT/key
 if verify(target,key): print(key,'OK',flush=True);return
 if target.exists(): raise OSError(f'Unexpected file, please move aside: {target}')
 total,location=FILES[key]
 parts=target.with_suffix(target.suffix+'.ms.chunks')
 parts.mkdir(parents=True,exist_ok=True)
 step=4*1024**2
 start=time.monotonic()
 def part(i):
  n=min(step,total-i)
  file=parts/str(i)
  if file.exists() and file.stat().st_size==n:return file
  tmp=file.with_suffix('.incoming')
  for k in range(6):
   have=tmp.stat().st_size if tmp.exists() else 0
   if have==n:break
   site=['huggingface.co','huggingface.co','hf-mirror.com'][k%3]
   url=('https://modelscope.cn/models/'+CHINA[key]) if key in CHINA and k<4 else ('https://'+site+'/'+location)
   piece=file.with_suffix('.recv')
   cmd=['curl','-q','-sSL','--fail','--proto','=https','--proto-redir','=https','--connect-timeout','12','--max-time','135','--speed-limit','5000','--speed-time','30','--max-filesize',str(n-have),'-r',f'{i+have}-{i+n-1}','-o',str(piece),'-w','%{response_code}',url]
   r=subprocess.run(cmd,capture_output=True,text=True)
   if r.stdout=='206' and piece.is_file() and 0<piece.stat().st_size<=n-have:
    with tmp.open('ab') as out, piece.open('rb') as src: shutil.copyfileobj(src,out)
    if tmp.stat().st_size==n:break
   print(key,i,'retry',k,r.stdout,r.returncode,flush=True)
   time.sleep(k+1)
  if not tmp.exists() or tmp.stat().st_size!=n: raise RuntimeError(f'{key} chunk {i}')
  tmp.replace(file)
  return file
 offsets=list(range(0,total,step))
 print('Starting',key,total,time.ctime(),flush=True)
 with ThreadPoolExecutor(max_workers=workers) as ex:
  for c,f in enumerate(as_completed([ex.submit(part,i) for i in offsets]),1):
   f.result()
   print(key,c,'/',len(offsets),round(time.monotonic()-start,1),flush=True)
 stage=target.with_suffix('.joining')
 with stage.open('wb') as dst:
  for i in offsets:
   with (parts/str(i)).open('rb') as src:shutil.copyfileobj(src,dst)
 if not verify(stage,key):raise RuntimeError(f'{key} SHA256 mismatch')
 stage.replace(target)
 for i in offsets:
  (parts/str(i)).unlink()
  (parts/(str(i)+'.recv')).unlink(missing_ok=True)
 parts.rmdir()
 print('Verified',key,flush=True)
if __name__=='__main__':
 for key in (sys.argv[1:] or FILES): download(key,int(os.getenv("SHIYIN_DOWNLOAD_JOBS","10")))
