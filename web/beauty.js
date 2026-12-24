'use strict';

const beautyStyles={
  off:['关闭','保留未美化的人声。'],
  natural:['自然','平衡强弱，轻柔收住齿音。'],
  clear:['清晰','轻收低中频，突出咬字，保留人声厚度。'],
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
const auditionModes=all('#auditionMode button');
let audition;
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
  if(!audition)return;
  audition.controller.abort();
  for(const clip of [dryClip,wetClip]){
    clip.pause();
    clip.removeAttribute('src');
    clip.load();
    clip.hidden=true;
  }
  for(const pair of audition.pairs.values()){
    URL.revokeObjectURL(pair.dry);
    URL.revokeObjectURL(pair.wet);
  }
  audition=null;
  $('auditionPlayer').hidden=true;
}
auditionDialog.onclose=()=>{if(!auditionDialog.open)releaseClips()};
$('auditionBtn').onclick=()=>auditionPair('beauty');
auditionModes.forEach(btn=>btn.onclick=()=>loadPair(btn.dataset.val));

function auditionPair(compare){
  if(!project||busy)return;
  const refine=classicTake()&&value('refine')!=='off'?refineSettings():null;
  if(compare!=='beauty'&&!refine)return;
  a.pause();
  releaseClips();
  const request={project:project.id,take:version?.take||'vocals',position:a.currentTime||0,beauty:value('beauty')};
  for(const key of ['beauty_amount','vocal_db','music_db','delay_ms','reverb'])request[key]=+$(key).value;
  if(refine)request.refine=refine;
  if(compare!=='beauty')request.both=true;
  audition={request,controller:new AbortController(),pairs:new Map(),current:null};
  const beauty=compare==='beauty';
  $('auditionTitle').textContent=beauty?'人声美化试听':'AI 修音试听';
  $('auditionMode').hidden=beauty;
  auditionModes[0].textContent=isDuet()?(version.semitones?'带变调女声和伴奏':'带原女声和伴奏'):(version?.semitones?'带变调伴奏':'带伴奏');
  auditionModes[1].textContent=isDuet()?'只听新男声':'只听人声';
  const style=beauty?beautyStyles[request.beauty][0]+' '+request.beauty_amount+'%':refineName(refine);
  const dry=beauty?'美化前':'修音前',wet=beauty?'美化后':'修音后';
  $('hearDry').textContent=dry;
  $('hearWet').textContent=wet+' · '+style;
  dryClip.setAttribute('aria-label',dry);
  wetClip.setAttribute('aria-label',wet);
  $('auditionHelp').textContent='试听不会保存。关闭后点「'+(version?'重新混音':'混合原分轨')+'」可另存整首。';
  auditionDialog.showModal();
  return loadPair(compare);
}

async function fetchPairs(request,signal,pairs){
  let res;
  try{
    res=await fetch('/api/audition',{
      method:'POST',headers:{'X-Studio':'local','Content-Type':'application/json'},
      body:JSON.stringify(request),signal
    });
  }catch{throw Error('无法连接本机工作室，请检查服务是否运行。')}
  if(!res.ok){
    const err=await res.json().catch(()=>({}));
    throw Error(typeof err.detail==='string'?err.detail:'无法生成试听，请重新打开作品。');
  }
  const data=await res.arrayBuffer();
  if(signal.aborted||!auditionDialog.open)return;
  const mid=Number(res.headers.get('X-Before-Bytes'));
  const start=Number(res.headers.get('X-Start-Seconds'));
  // Without the extra headers, the response contains just the requested pair.
  const boundary=res.headers.get('X-Pair-Bytes'),otherMid=res.headers.get('X-Other-Before-Bytes');
  const both=request.both&&(boundary!=null||otherMid!=null);
  const end=both?Number(boundary):data.byteLength;
  const other=request.compare==='mix'?'vocal':'mix';
  const segments=[[request.compare,0,mid,end]];
  if(both)segments.push([other,end,end+Number(otherMid),data.byteLength]);
  if(segments.some(([,from,split,to])=>!Number.isInteger(split)||!Number.isInteger(to)||split-from<=44||to-split<=44)){
    throw Error('试听音频不完整，请重试。');
  }
  const wav=(from,to)=>URL.createObjectURL(new Blob([new Uint8Array(data,from,to-from)],{type:'audio/wav'}));
  for(const [mode,from,split,to] of segments){
    if(!pairs.has(mode))pairs.set(mode,{start,dry:wav(from,split),wet:wav(split,to)});
  }
}

async function loadPair(compare){
  if(!audition||compare===audition.current)return;
  const {request,controller:{signal},pairs}=audition;
  const status=$('auditionStatus'),player=$('auditionPlayer');
  const active=dryClip.hidden?wetClip:dryClip;
  const playing=!active.paused,position=active.ended?0:active.currentTime;
  active.pause();
  player.hidden=true;
  select('auditionMode',compare);
  auditionModes.forEach(btn=>btn.disabled=true);
  status.textContent=request.both?'正在本机准备带伴奏和纯人声的修音对比…':'正在本机准备同一段人声…';
  try{
    // Cache both listening modes only while the dialog is open.
    if(!pairs.has(compare))await fetchPairs({...request,compare},signal,pairs);
    if(signal.aborted||!auditionDialog.open)return;
    const pair=pairs.get(compare);
    audition.current=compare;
    dryClip.src=pair.dry;
    wetClip.src=pair.wet;
    showClip(active);
    active.currentTime=position;
    player.hidden=false;
    status.textContent=(version?versionName(version):'原人声')+' · 从 '+clock(pair.start)+' 开始，最长 12 秒';
    const note=compare==='mix'?'两段使用相同的伴奏、混音和美化设置。':
      compare==='vocal'?'只听换声后的人声，不加美化、伴奏和混响。':
      request.refine?'两段人声均使用「'+refineName(request.refine)+'」修音。':'只听人声，不含伴奏和混响。';
    $('auditionNote').textContent=(isDuet()&&compare==='beauty'?'美化只用于新男声。':'')+note+'播放中可随时切换，进度不变。';
    if(playing)active.play().catch(err=>{
      if(err.name!=='AbortError'&&!signal.aborted)status.textContent='请点播放器的播放键继续试听。';
    });
  }catch(err){
    if(signal.aborted)return;
    status.textContent=err.message;
    select('auditionMode',audition.current);
    player.hidden=!audition.current;
  }finally{
    if(!signal.aborted)auditionModes.forEach(btn=>btn.disabled=false);
  }
}
