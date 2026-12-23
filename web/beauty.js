'use strict';

const beautyStyles={
  off:['关闭','保留未美化的人声。'],
  natural:['自然','平衡强弱，轻柔收住齿音。'],
  warm:['温暖','增加厚度，让偏薄的声音更柔和。'],
  bright:['明亮','突出咬字，让偏闷的声音更清晰。']
};
function beautyLabel(v){
  return v.polished ? ' · '+beautyStyles[v.beauty][0]+' '+v.beauty_amount+'%' : '';
}
function renderBeauty(){
  const style=value('beauty'), amount=+$('beauty_amount').value;
  const off=style==='off';
  all('#beauty button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.val===style));
  $('beautyLevel').hidden=off;
  $('beautyTip').textContent=!off&&!amount?'强度为零，调高后生效。':beautyStyles[style][1];
  $('auditionBtn').hidden=!project;
  $('auditionBtn').disabled=busy||off||!amount;
  $('auditionBtn').title=off||!amount?'选好风格和强度后可试听':'从当前进度听约 12 秒，开头自动跳过前奏';
}
$('beauty_amount').addEventListener('input',renderBeauty);
renderBeauty();

const auditionDialog=$('beautyDialog');
const dryClip=$('dryClip'), wetClip=$('wetClip');
let auditionController;
function showClip(next){
  const other=next===wetClip?dryClip:wetClip;
  const playing=!other.paused;
  other.pause();
  if(!other.hidden){
    next.currentTime=other.ended?0:other.currentTime;
    next.volume=other.volume;
    next.muted=other.muted;
    next.playbackRate=other.playbackRate;
  }
  next.hidden=false;
  other.hidden=true;
  for(const [button,clip] of [[$('hearDry'),dryClip],[$('hearWet'),wetClip]]){
    button.classList.toggle('sel',clip===next);
    button.setAttribute('aria-pressed',clip===next);
  }
  if(playing)next.play().catch(e=>{
    if(e.name!=='AbortError'&&auditionDialog.open)$('auditionStatus').textContent='请点播放器的播放键继续试听。';
  });
}
$('hearDry').onclick=()=>showClip(dryClip);
$('hearWet').onclick=()=>showClip(wetClip);

function releaseClips(){
  auditionController?.abort();
  auditionController=null;
  for(const clip of [dryClip,wetClip]){
    clip.pause();
    if(clip.hasAttribute('src')){
      URL.revokeObjectURL(clip.src);
      clip.removeAttribute('src');
      clip.load();
    }
    clip.hidden=true;
  }
  $('auditionPlayer').hidden=true;
}
auditionDialog.onclose=()=>{if(!auditionDialog.open)releaseClips()};
$('auditionBtn').onclick=()=>auditionPair(false);
$('savedCompare').onclick=()=>auditionPair(false,true);
async function auditionPair(refineOnly,saved=false){
  if(!project||busy)return;
  const refine=!saved&&classicTake()&&value('refine')!=='off'?refineSettings():null;
  if(refineOnly&&!refine)return;
  a.pause();
  releaseClips();
  const request={
    project:project.id, take:version?.take||'vocals', position:a.currentTime||0,
    beauty:refineOnly?'off':value('beauty'), beauty_amount:refineOnly?0:+$('beauty_amount').value
  };
  if(refine)request.refine=refine;
  if(saved)request.saved_version=version.id;
  auditionController=new AbortController();
  const {signal}=auditionController, status=$('auditionStatus');
  $('auditionTitle').textContent=saved?'后期前后对比':refineOnly?'AI 调音试听':'人声美化试听';
  status.textContent=refine?'正在本机精修同一段人声，请稍候…':'正在本机准备同一段人声…';
  auditionDialog.showModal();
  let res;
  try{
    res=await fetch('/api/audition',{
      method:'POST',headers:{'X-Studio':'local','Content-Type':'application/json'},
      body:JSON.stringify(request),signal
    });
    if(!res.ok){
      const err=await res.json().catch(()=>({}));
      throw Error(typeof err.detail==='string'?err.detail:'无法生成试听，请重新打开作品。');
    }
    const data=await res.arrayBuffer();
    if(signal.aborted||!auditionDialog.open)return;
    const mid=Number(res.headers.get('X-Before-Bytes'));
    if(!(mid>44&&data.byteLength-mid>44))throw Error('试听音频不完整，请重试。');
    const start=Number(res.headers.get('X-Start-Seconds'));
    const style=saved?'已保存':refineOnly?refinePresets[refine.preset].name:beautyStyles[request.beauty][0]+' '+request.beauty_amount+'%';
    const dry=saved?'原始干声':refineOnly?'精修前':refine?'仅精修':'美化前';
    const wet=saved?'后期人声':refineOnly?'精修后':refine?'再美化':'美化后';
    $('hearDry').textContent=dry;
    $('hearWet').textContent=wet+' · '+style;
    dryClip.setAttribute('aria-label',dry);
    wetClip.setAttribute('aria-label',wet);
    status.textContent=(version?.name||'原人声')+' · 从 '+clock(start)+' 开始，最长 12 秒';
    const note=refineOnly?'本次只听精修，不含人声美化。':refine?'两段都已按「'+refineName(refine)+'」精修。':'';
    $('auditionHelp').textContent=saved?'对比当前版本的干声和已保存的后期人声。试听时已匹配响度，不改变导出文件。':note+'试听不会保存。关闭后点「'+(version?'重新混音':'混合原分轨')+'」可另存整首。';
    dryClip.src=URL.createObjectURL(new Blob([data.slice(0,mid)],{type:'audio/wav'}));
    wetClip.src=URL.createObjectURL(new Blob([data.slice(mid)],{type:'audio/wav'}));
    showClip(wetClip);
    $('auditionPlayer').hidden=false;
  }catch(err){
    if(!signal.aborted)status.textContent=res?err.message:'无法连接本机工作室，请检查服务是否运行。';
  }
}
