'use strict';
const $ = id=>document.getElementById(id), all=s=>[...document.querySelectorAll(s)];
const icons={
 wave:'M2 10v4m4-8v12m4-15v18m4-16v14m4-11v8m4-6v4',
 mic:'M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0z M5 10v2a7 7 0 0 0 14 0v-2M12 19v3M9 22h6',
 album:'M3 6h18v15H3zM6 3h12 M13 14.5a2 2 0 1 1-2-2h2V9l3 1',
 help:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9a3 3 0 1 1 5 2.2c-1 .8-2 1-2 2.8M12 17h.01',
 tracks:'M3 5h18v5H3zM3 14h18v5H3zM7 7.5h2M7 16.5h6',
 upload:'M12 16V3m-5 5 5-5 5 5M4 14v5a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5',
 download:'M12 3v13m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4',
 playCircle:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M10 8l6 4-6 4z',
 play:'M7 4l12 8-12 8z',pause:'M8 5v14M16 5v14',
 swap:'M4 7h16l-4-4m4 14H4l4 4',plus:'M5 12h14M12 5v14',
 down:'M6 9l6 6 6-6',mix:'M5 3v10m0 4v4M3 13h4v4H3zM12 3v4m0 4v10M10 7h4v4h-4zM19 3v10m0 4v4m-2-8h4v4h-4z',
 reset:'M3 11a9 9 0 1 1 2 7M3 4v7h7',
 shield:'M12 2l8 3v6q0 7-8 11-8-4-8-11V5zM8.5 12l2.5 2.5 4.5-5',
 split:'M3 12h3c6 0 4-7 10-7h5m-3-3 3 3-3 3M6 12c6 0 4 7 10 7h5m-3-3 3 3-3 3',
 spark:'M10 3c1 7 2 8 8 9-6 1-7 2-8 9-1-7-2-8-8-9 6-1 7-2 8-9z M19 2v6m-3-3h6m-3 12v5m-2.5-2.5h5',
 x:'M6 6l12 12M6 18 18 6',archive:'M3 4h18v5H3zM5 9v11h14V9M10 13h4',stop:'M6 6h12v12H6z'
};
function icon(name){return '<i aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="'+(name==='pause'?4:1.8)+'"><path d="'+icons[name]+'"/></svg></i>'}
all('[data-icon]').forEach(i=>i.outerHTML=icon(i.dataset.icon));
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const clock=n=>Number.isFinite(n)?Math.floor(n/60)+':'+String(Math.floor(n%60)).padStart(2,'0'):'0:00';
const date=n=>new Date(n*1000).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'});
const a=$('audio');
let data={voices:[],projects:[]}, project=null, input=null, version=null, songUrl='', tracks=[], samples=[];
let busy=false, job=null, timer, toastTimer, recorder, capture, recording=false;
const DEMO='晴窗 · 合成试音';
function toast(text,ms=3500){
  clearTimeout(toastTimer); $('toast').hidden=false;$('toast').textContent=text;
  toastTimer=setTimeout(()=>$('toast').hidden=true,ms);
}
function route(){
  const section=location.hash==='#voices/compare'?'voices':location.hash.slice(1);
  const page=['voices','library'].includes(section)?section:'studio';
  all('.page').forEach(p=>p.hidden=p.id!==page);
  all('nav a').forEach(el=>el.classList.toggle('active',el.hash==='#'+page));
  if(page!=='studio'){a.pause();$('beautyDialog').close();$('soulDialog').close()}
  if(page!=='voices') all('#voices audio').forEach(el=>el.pause());
  window.scrollTo(0,0);
}
window.addEventListener('hashchange',route);
route();
$('help').onclick=$('guide').onclick=()=>$('manual').showModal();
all('.close').forEach(btn=>btn.onclick=()=>btn.closest('dialog').close());
const controls=['blend','vocal_db','music_db','reverb','delay_ms','beauty_amount'];
function updateSlider(id){
  const el=$(id),v=Number(el.value);
  el.style.setProperty('--pct',100*(v-el.min)/(el.max-el.min)+'%');
  const signed=v>0?'+'+v:String(v);
  if(id!=='seek') document.querySelector('output[for="'+id+'"]').textContent=
    id.endsWith('_db')?signed+' dB':id==='delay_ms'?signed+' ms':v+'%';
}
controls.forEach(id=>{$(id).oninput=()=>updateSlider(id);updateSlider(id)});
function select(id,val){
  all('#'+id+' button').forEach(b=>{
    const picked=b.dataset.val===String(val);
    b.classList.toggle('sel',picked);
    b.setAttribute('aria-pressed',String(picked));
  });
  if(id==='beauty')renderBeauty();
  if(id==='performance')renderPerformance();
}
function value(id){return document.querySelector('#'+id+' .sel').dataset.val}
all('.segments button[data-val]').forEach(b=>b.onclick=()=>select(b.parentNode.id,b.dataset.val));
$('reset').onclick=()=>{
  for(const id of controls.slice(1)){$(id).value=$(id).defaultValue;updateSlider(id)}
  select('format','wav');select('beauty','natural');
  restoreRefine();
  if(isSoul())restorePerformance();
};
async function api(path,body){
  let res;
  try {res=await fetch('/api/'+path,body===undefined?{}:{method:'POST',headers:{'X-Studio':'local'},body})}
  catch {throw Error('无法连接工作室，请检查本机服务是否运行。')}
  if(!res.ok){const json=await res.json().catch(()=>({}));throw Error(typeof json.detail==='string'?json.detail:'操作失败，请检查文件或重新启动工作室。')}
  return res.json();
}
document.querySelector('.voiceChoice').onclick=e=>{
  if(e.target!==$('voice')&&!$('voice').disabled){if($('voice').showPicker) $('voice').showPicker();else $('voice').focus()}
};
function renderVoices(prefer){
  renderPerformer(prefer);
  $('voiceList').innerHTML=data.voices.filter(v=>!v.schema).map(v=>`<div class="item"><span class="avatar">${icon('wave')}</span>
    <div class="itemtext"><strong>${esc(v.name)}</strong><small>${v.demo?'内置示例':date(v.updated)} · ${clock(v.duration)} · ${v.epochs} 轮</small></div>
    <button class="secondary use" data-id="${v.id}">使用</button>${v.demo?'':archiveBtn(v.id)}</div>`).join('')||'<p class="note">训练好的音色会出现在这里。</p>';
  all('.use').forEach(b=>b.onclick=()=>{switchEngine('rvc',b.dataset.id);location.hash='studio'});
  all('#voiceList .archive').forEach(b=>b.onclick=()=>archive('voice',b.dataset.id));
}
function archiveBtn(id){return '<button class="icon archive" title="移到本地归档" aria-label="归档" data-id="'+id+'">'+icon('archive')+'</button>'}
async function archive(kind,key){
  if(!confirm('将这一项移入 data/archive 归档目录？文件仍会保留在本机。'))return;
  if(project?.id===key) clearSong();
  try {await api('archive/'+kind+'/'+key,null);await refresh();toast('已归档')}catch(e){toast(e.message)}
}
function renderProjects(){
  const rows=data.projects.filter(p=>p.name.toLowerCase().includes($('search').value.toLowerCase()));
  $('projects').innerHTML=rows.map(p=>`<div class="item"><div class="avatar"></div>
  <div class="itemtext"><strong>${esc(p.name)}</strong><small>${date(p.updated)} · ${clock(p.duration)} · ${p.versions.length?p.versions.length+' 个混音版本 · '+esc(p.versions[0].name+performanceLabel(p.versions[0])+refineLabel(p.versions[0])+beautyLabel(p.versions[0])):'已分轨'}</small></div>
  <button class="secondary open" data-id="${p.id}">打开</button>${archiveBtn(p.id)}</div>`).join('')||'<p class="note">暂无匹配的作品。</p>';
  all('.open').forEach(b=>b.onclick=()=>openProject(b.dataset.id));
  all('#projects .archive').forEach(b=>b.onclick=()=>archive('project',b.dataset.id));
}
$('search').oninput=renderProjects;
async function refresh(prefer){
  data=await api('state');
  const gpu=data.device.replace('NVIDIA GeForce ','').split(' Laptop')[0].split(',')[0];
  $('device').textContent='本机运行 · '+gpu;
  $('hardware').textContent='运行设备　'+data.device.replace(', ',' · ') + (data.device.includes(',')?' MiB':'')+'。仅监听本机地址，不使用外部 API。';
  renderVoices(prefer);renderProjects();
}
function setPlayer(){
  const has=!!(input||project);
  $('empty').hidden=has;$('loaded').hidden=!has;$('timing').hidden=!project;
  $('split').hidden=!!project;$('remix').hidden=!project;
  renderEngineActions();
  $('remix').innerHTML=icon('mix')+(version?'重新混音':'混合原分轨');
  renderBeauty();
  showRefineStats(version);
  if(!has)return;
  $('title').textContent=project?.name||input.name;
  $('version').hidden=!project?.versions.length;
  if(project){
    $('version').replaceChildren(...project.versions.map((v,i)=>new Option('版本 '+(project.versions.length-i)+' · '+v.name+performanceLabel(v)+refineLabel(v)+beautyLabel(v)+' · '+v.format.toUpperCase(),v.id)));
    if(version)$('version').value=version.id;
    $('version').title=version?.reference_name?'参考录音 · '+version.reference_name:$('version').selectedOptions[0]?.text||'';
    tracks=[];
    const add=(label,file)=>tracks.push({label,file,url:'/audio/'+project.id+'/'+file});
    if(version)add('成品',version.file);
    if(!project.imported)add('原曲','song.wav');
    add('原人声','vocals.wav'); add('伴奏','music.wav');
    if(version&&version.take!=='vocals')add('新歌声',version.take+'.wav');
    if(version?.refined)add('精修后',version.refined);
    if(version?.polished)add('美化后',version.polished);
    if(!version&&!project.imported)tracks.push(tracks.shift());
  }else tracks=[{label:'原曲',url:input.url}];
  $('trackTabs').innerHTML=tracks.map((t,i)=>'<button data-track="'+i+'">'+t.label+'</button>').join('');
  all('#trackTabs button').forEach(btn=>btn.onclick=()=>setTrack(Number(btn.dataset.track),true));
  setTrack(0,false);
}
function setTrack(i,keep){
  const t=tracks[i],pos=keep?a.currentTime:0,playing=keep&&!a.paused;
  all('#trackTabs button').forEach((b,k)=>b.classList.toggle('sel',i===k));
  a.pause();a.onloadedmetadata=()=>{
    if(Number.isFinite(a.duration))a.currentTime=Math.min(pos,a.duration);
    $('length').textContent=clock(a.duration);
    if(playing)play();
  };
  $('trackInfo').textContent=project?(t.label+' · '+t.file.split('.').pop().toUpperCase()+(t.label==='成品'?' · '+version.name+performanceLabel(version):''))
    :(input.demo?'原创合成试音 · 电子音色，无真人录音':'已在本机载入 · 生成时自动分离人声和伴奏');
  if(version?.refined){
    if(t.file===version.take+'.wav')$('trackInfo').textContent+=' · 精修前';
    if([version.refined,version.polished,version.file].includes(t.file))$('trackInfo').textContent+=refineLabel(version);
  }
  if(version?.polished){
    if(t.file===version.polished||t.file===version.file)$('trackInfo').textContent+=beautyLabel(version);
    if(t.file===(version.refined||version.take+'.wav'))$('trackInfo').textContent+=' · 美化前';
  }
  $('trackInfo').title=$('trackInfo').textContent;
  $('now').textContent=clock(pos);$('length').textContent='0:00';
  $('seek').value=0;updateSlider('seek');
  $('save').hidden=!project;
  if(project){
    $('save').href=t.url;
    $('save').download=project.name+' - '+t.label+(version?' v'+(project.versions.length-project.versions.indexOf(version)):'')+'.'+t.file.split('.').pop();
  }
  a.src=t.url;a.load();
}
async function play(){try{await a.play()}catch(e){if(e.name!=='AbortError')toast('浏览器不能直接试听此文件，可以尝试先分离人声再播放。')}}
$('play').onclick=()=>a.paused?play():a.pause();
a.onplay=a.onpause=()=>{$('play').innerHTML=icon(a.paused?'play':'pause');$('play').setAttribute('aria-label',a.paused?'播放':'暂停')};
a.ontimeupdate=()=>{$('now').textContent=clock(a.currentTime);$('seek').value=a.duration?a.currentTime/a.duration*1000:0;updateSlider('seek')};
$('seek').oninput=()=>{if(Number.isFinite(a.duration))a.currentTime=$('seek').value*a.duration/1000;updateSlider('seek')};
function clearSong(){
  $('beautyDialog').close();
  $('soulDialog').close();
  if(version){
    $('beauty_amount').value=$('beauty_amount').defaultValue;
    updateSlider('beauty_amount');
    select('beauty','natural');
    restoreRefine();
  }
  a.pause();a.removeAttribute('src');a.load();if(songUrl)URL.revokeObjectURL(songUrl);
  songUrl='';project=version=input=null;tracks=[];$('songFile').value='';$('delay_ms').value=0;updateSlider('delay_ms');setPlayer();
}
function openProject(pid,vid){
  clearSong();
  project=data.projects.find(p=>p.id===pid);
  if(!project)return toast('这个作品已不在作品库。');
  version=project.versions.find(v=>v.id===vid)||project.versions[0];
  if(version){
    controls.forEach(k=>{
      if(k==='blend'&&version.engine==='soulx')return;
      $(k).value=k==='blend'?100*(version[k]??.45):(version[k]??$(k).defaultValue);
      updateSlider(k);
    });
    select('beauty',version.beauty||'off');
    restoreRefine(classicTake()?version.refine:null);
    select('format',version.format);select('octave',version.octave??0);
    restorePerformer(version);
  }
  setPlayer();location.hash='studio';
}
$('version').onchange=()=>openProject(project.id,$('version').value);
$('example').onclick=()=>{clearSong();input={name:DEMO,url:'/audio/demo/song.wav',demo:true};setPlayer()};
$('change').onclick=clearSong;
$('fresh').onclick=()=>{clearSong();location.hash='studio'};
$('pick').onclick=()=>$('songFile').click();
function loadFile(f){
  if(!f)return;
  clearSong();songUrl=URL.createObjectURL(f);
  input={name:f.name.replace(/\.[^.]+$/,''),file:f,url:songUrl};setPlayer();
}
$('songFile').onchange=e=>loadFile(e.target.files[0]);
function drop(el,fn){
  el.ondragover=e=>{e.preventDefault();el.classList.add('drag')};
  el.ondragleave=()=>el.classList.remove('drag');
  el.ondrop=e=>{e.preventDefault();el.classList.remove('drag');fn([...e.dataTransfer.files])};
}
drop($('drop'),files=>loadFile(files[0]));
$('trackImport').onclick=()=>$('tracks').showModal();
$('useTracks').onclick=()=>{
  const files=[$('dry').files[0],$('backing').files[0]];
  if(files.some(f=>!f)){const field=files[0]?$('backing'):$('dry');field.required=true;field.reportValidity();return}
  $('tracks').close();start('split',files);
};

function drawSamples(){
  const n=samples.length;
  $('recordHelp').hidden=!samples.some(s=>s.recorded);
  trainingHelp();guideProgress();
  $('count').textContent=n?n+' 段 · '+clock(samples.reduce((tot,f)=>tot+(f.seconds||0),0)):'';
  $('files').innerHTML=samples.map((s,i)=>`<div class="file"><span title="${esc(s.file.name)}">${esc(s.file.name)}</span><select aria-label="待保存第 ${i+1} 段分类" class="kindSelect" data-pending="${i}">${guideOptions(s.step)}</select><audio preload="none" controls src="${s.url}"></audio><button aria-label="移除此段" class="icon" data-i="${i}">${icon('x')}</button></div>`).join('');
  all('[data-pending]').forEach(el=>el.onchange=()=>{samples[+el.dataset.pending].step=el.value;guideProgress()});
  all('.file button').forEach(b=>{
    const sample=samples[+b.dataset.i];
    if(sample.recorded){
      const save=document.createElement('a');
      save.className='icon';save.title='保存这段录音';save.setAttribute('aria-label',save.title);
      save.href=sample.url;save.download=sample.file.name;save.innerHTML=icon('download');b.before(save);
    }
    b.onclick=()=>{URL.revokeObjectURL(samples.splice(+b.dataset.i,1)[0].url);resetReview();drawSamples()};
  });
}
function addSamples(files,duration,step=captureKind()){
  if(busy)return toast('请等任务结束后再添加录音。');
  if(samples.length+files.length>150)return toast('一次最多添加 150 段录音。');
  if(files.length)resetReview();
  for(const file of files){
    const url=URL.createObjectURL(file),s={file,url,step,seconds:duration||0,recorded:!!duration};samples.push(s);
    if(!duration){
      const audio=new Audio();audio.preload='metadata';
      audio.onloadedmetadata=()=>{
        if(Number.isFinite(audio.duration))s.seconds=audio.duration;
        guideProgress();
        $('count').textContent=samples.length?samples.length+' 段 · '+clock(samples.reduce((x,it)=>x+it.seconds,0)):'';
      };audio.src=url;
    }
  }
  drawSamples();
}
$('samples').onchange=e=>{addSamples([...e.target.files]);e.target.value=''};
$('add').onclick=()=>$('samples').click();
drop($('sampleDrop'),addSamples);
$('record').onclick=async()=>{
  if(recording){if(recorder.state==='recording')recorder.stop();return}
  if(samples.length>=150)return toast('已达到 150 段上限，请先整理录音。');
  if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder)return toast('当前浏览器无法录音。请使用 Edge 或 Chrome 打开工作室，或直接导入录音。',5500);
  const btn=$('record'),step=captureKind(),title=takeName();btn.disabled=true;
  micState(true);
  let context,interval;
  try{
    capture=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:false,noiseSuppression:false,autoGainControl:false}});
    recorder=new MediaRecorder(capture,{audioBitsPerSecond:192000});
    const pieces=[],begin=Date.now(),help=$('sampleHelp').textContent;
    context=new AudioContext();
    const analyser=context.createAnalyser();analyser.fftSize=2048;
    const buffer=new Float32Array(analyser.fftSize);context.createMediaStreamSource(capture).connect(analyser);
    interval=setInterval(()=>{
      const length=(Date.now()-begin)/1000;
      analyser.getFloatTimeDomainData(buffer);
      const peak=buffer.reduce((x,n)=>Math.max(x,Math.abs(n)),0);
      const bar=document.querySelector('#meter b');bar.style.width=Math.min(100,Math.sqrt(peak)*100)+'%';
      bar.style.background=peak>.97?'#eb315e':'#16b885';
      $('sampleHelp').textContent='录音中 '+clock(length)+'　'+(peak>.97?'声音过大，请稍微远离麦克风':peak<.004?'请检查话筒或开始唱歌':'结束后可试听，也可以继续添加录音');
      if(length>=3600&&recorder.state==='recording')recorder.stop();
    },120);
    recorder.ondataavailable=e=>{if(e.data.size)pieces.push(e.data)};
    recorder.onstop=()=>{
      clearInterval(interval);const elapsed=(Date.now()-begin)/1000;
      capture.getTracks().forEach(t=>t.stop());context.close();recording=false;
      btn.classList.remove('live');btn.innerHTML=icon('mic')+'开始录音';$('sampleHelp').textContent=help;$('meter').hidden=true;
      const type=recorder.mimeType||'audio/webm',ext=type.includes('mp4')?'m4a':type.includes('ogg')?'ogg':'webm';
      micState(false);
      if(pieces.length)addSamples([new File(pieces,title+' '+(samples.length+1)+'.'+ext,{type})],elapsed,step);
      else toast('没有录到声音，请检查麦克风。');
    };
    recorder.start(1000);recording=true;btn.classList.add('live');btn.innerHTML=icon('stop')+'结束录音';$('meter').hidden=false;
  }catch(e){
    clearInterval(interval);
    capture?.getTracks().forEach(t=>t.stop());context?.close();
    micState(false);
    toast('无法使用麦克风，请检查浏览器的录音权限和系统输入设备。也可以直接导入录音。',5500);
  }finally{btn.disabled=false}
};
window.addEventListener('beforeunload',e=>{
  if(recording||guideRecording||samples.some(s=>s.recorded)){e.preventDefault();e.returnValue=true}
});
function setBusy(b){
  busy=b;
  renderBeauty();
  all('.submit,#add,#record,.file button,.kindSelect,#name,#epochs,#method,#bankSelect,#newBank,#archiveBank,.changeBank').forEach(btn=>btn.disabled=b);
  renderEngineActions();
}
function showJob(j){
  job=j;$('progress').hidden=false;
  $('progress').classList.toggle('error',j.state==='error');
  $('message').textContent=(j.state==='running'?j.percent+'%　':'')+j.message;
  document.querySelector('.bar b').style.width=j.percent+'%';
  $('cancel').textContent=j.state==='running'?'取消任务':'关闭';
  $('cancel').disabled=!j.id;
}
async function start(mode,parts=null){
  if(busy)return;
  if(recording||guideRecording)return toast('请先结束录音。');
  const settings={mode,octave:+value('octave'),format:value('format'),voice:$('voice').value,beauty:value('beauty')};
  for(const id of controls)settings[id]=Number($(id).value);
  settings.blend/=100;
  const form=new FormData();
  if(mode==='train'||mode==='ingest'){
    settings.guide_steps=samples.map(s=>s.step||'free');
    settings.profile=bank?.id||'';
    settings.base=bank?.current||'';
    settings.training=$('method').value;
    settings.name=$('name').value.trim();settings.epochs=+$('epochs').value;
    if(!bank&&!settings.name){$('name').focus();return toast('请先给声音库起个名字。')}
    if(!samples.length&&(!bank||mode==='ingest'))return toast('请先添加录音或直接开始录音。');
    if(!samples.length&&bank.trainable<15)return toast('可训练的录音不足 15 秒，请补录或启用更多片段。');
    const types=[...(bank?.samples||[]).filter(r=>r.enabled).map(r=>r.guide_step),...samples.map(s=>s.step)];
    if(mode==='train'&&types.length&&types.every(k=>k==='speech')&&
       !confirm('目前只选了说话录音。为翻唱训练，建议先点「保存并分析」，再录几段清唱。仍然要只用说话录音训练吗？'))return;
    if(mode==='train'&&bank?.current&&settings.training==='resume'&&!samples.length&&!bank.new_count&&
       !confirm('没有新录音，继续使用现有素材训练可能让效果变差。仍要继续吗？'))return;
    all('#voices audio').forEach(el=>el.pause());
    samples.forEach(s=>form.append('files',s.file));
  }else if(parts){
    settings.source='tracks';parts.forEach(part=>form.append('files',part));
  }else{
    if(!project&&!input){$('songFile').click();return}
    if(mode==='cover'||mode==='soul_preview'){
      if(mode==='soul_preview'&&!isSoul())return toast('请先选择 SoulX 演绎。');
      if(isSoul()&&soulProblem())return toast(soulProblem());
      if(!settings.voice){location.hash='voices';return toast('先训练一个音色，或保存录音后用 SoulX 演绎。')}
      Object.assign(settings,engineSettings());
      if(mode==='soul_preview')settings.position=a.currentTime||0;
    }
    if(mode==='mix')Object.assign(settings,takeSettings(version));
    if((mode==='cover'&&!isSoul())||(mode==='mix'&&classicTake()))settings.refine=refineSettings();
    if(project){settings.project=project.id;settings.take=version?.take||'vocals'}
    else if(input.demo)settings.source='demo';
    else form.append('files',input.file);
  }
  a.pause();
  form.append('settings',JSON.stringify(settings));
  setBusy(true);showJob({state:'running',percent:0,message:'正在将音频读入工作室…'});
  try{
    showJob(await api('start',form));poll();
  }catch(e){setBusy(false);$('progress').hidden=true;toast(e.message,6500)}
}
async function poll(){
  clearTimeout(timer);
  try{
    const next=await api('job');
    if(!next){setBusy(false);$('progress').hidden=true;return}
    showJob(next);
    if(next.state==='running'){timer=setTimeout(poll,900);return}
    await refresh(next.mode==='soul_preview'?undefined:next.voice);
    if(next.profile){
      if(!savedBanks().some(v=>v.id===next.profile)){
        setBusy(false);$('progress').hidden=true;
        return toast('找不到这项任务对应的声音库，请检查它是否已归档。');
      }
      await loadBank(next.profile);
    }
    setBusy(false);
    if(next.profile){
      if(next.state!=='error'){
        $('progress').hidden=true;
        await afterImport(next);
        return;
      }
      // A completed import survives a cancelled or failed training step.
      if(bank?.last_import.job_id===next.id)clearSavedSamples();
    }
    if(next.state==='error'){
      if(next.project&&next.mode!=='soul_preview')openProject(next.project);
      return;
    }
    $('progress').hidden=true;
    if(next.mode==='soul_preview'){
      if(!next.preview)return toast('未收到小样，请重新试听。');
      showSoulPreview(next);
    }else if(next.voice){
      samples.filter(s=>!s.recorded).forEach(s=>URL.revokeObjectURL(s.url));samples=samples.filter(s=>s.recorded);drawSamples();$('name').value='';
      location.hash='studio';toast('新音色已选好，可以开始翻唱了。');
    }else{
      openProject(next.project,next.version);
      toast(next.mode==='split'?'两条音轨已就绪，可以分别试听和下载。':'成品已保存，点击播放试听，或切换音轨对比。');
    }
  }catch(e){$('message').textContent='正在重新连接本机服务…';timer=setTimeout(poll,2500)}
}
$('cancel').onclick=async()=>{
  if(!busy){$('progress').hidden=true;return}
  if(!job?.id||!confirm(job.mode==='train'?'取消当前任务？未完成的训练进度会丢失。':'取消当前任务？'))return;
  try{await api('cancel/'+job.id,null)}catch(e){toast(e.message)}
};
$('ingest').onclick=()=>start('ingest');$('train').onclick=()=>start('train');$('split').onclick=()=>start('split');$('cover').onclick=()=>start('cover');$('remix').onclick=()=>start('mix');
$('exit').onclick=async()=>{
  if(recording||busy)return alert('请先结束录音或等待当前任务完成。');
  if(!confirm('关闭本机服务？下次双击「启动拾音.cmd」即可重新打开。'))return;
  try{
    await api('exit',null);a.pause();$('manual').close();$('soulDialog').close();
    $('exit').disabled=true;setBusy(true);
    $('device').textContent='已停止';document.querySelector('.device b').style.background='#acabb5';
    toast('工作室已停止。双击「启动拾音.cmd」可重新启动。',10000);
  }catch(e){alert(e.message)}
};
