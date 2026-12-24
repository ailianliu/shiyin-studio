'use strict';
// The voice bank is independent from the song's currently selected performer.
let bank=null, example=null, loadingBank=0;
const savedBanks=()=>data.voices.filter(v=>v.schema===2);
const listenUrl=(kind,id)=>'/recordings/'+bank.id+'/'+kind+'/'+id;
const asScore=x=>Number.isFinite(x)?x.toFixed(3):'暂无';
const stamp=sec=>sec>0&&sec<1?'不足 1 秒':clock(sec);
const storedKey='studio.profile';
function remember(id){
  try{localStorage.setItem(storedKey,id)}catch{}
}
function lastBank(){
  try{return localStorage.getItem(storedKey)}catch{return null}
}
function bankPicker(){
  const options=savedBanks().map(v=>new Option(v.name+(v.number?' · 当前 V'+v.number:' · 未训练'),v.id));
  $('bankHead').hidden=!options.length;
  $('bankSelect').replaceChildren(...options,new Option('新建个人声音库',''));
  $('bankSelect').value=bank?.id||'';
  $('archiveBank').hidden=!bank;
}
async function loadBank(id){
  const ticket=++loadingBank;
  const info=id?await api('voices/'+id):null;
  if(ticket!==loadingBank)return;
  bank=info;
  remember(bank?.id||'');
  renderBank();
}
function renderBank(){
  bankPicker();
  $('naming').hidden=!!bank;
  $('voiceHeading').textContent=bank?'追加录音':'新建个人声音库';
  $('methodWrap').hidden=!bank?.current;
  $('useBank').hidden=!bank?.current;
  $('useBank').textContent=bank?.number?'用 V'+bank.number+' 翻唱':'';
  $('name').value='';
  $('method').value=bank?.versions.find(v=>v.id===bank.current)?.distorted?'fresh':'resume';
  $('epochs').value=bank?.current?'15':'60';
  trainingHelp();
  stats();
  listAudio();
  showPanel('audio');
  resetCoach();
}
function trainingHelp(){
  const n=Number($('epochs').value),active=bank?.number,has=!!samples.length;
  const resume=active&&$('method').value==='resume';
  const unsafe=bank?.versions.find(v=>v.id===bank.current)?.distorted;
  $('method').options[0].disabled=!!unsafe;
  $('trainLabel').textContent=resume?(has?'保存并续训':'继续训练'):(has||!bank?'保存并训练':active?'重新训练':'开始训练');
  $('trainingTip').textContent=unsafe?'当前版本输出失真。请切到正常版本，或用已保存的素材从基础模型重新训练。':resume?
    '从 V'+active+' 起再练 '+n+' 轮，使用所有启用的新旧录音。完成后另存为 V'+(bank.version_count+1)+'。'+
      (bank.excluded_trained?'停用的录音仍可能影响旧模型。想排除其影响，请改选从基础模型重新训练。':''):
    active?'用所有已启用的录音从基础模型新练 '+n+' 轮，不继承旧版参数。已有版本不会被覆盖。':
    (bank&&bank.trainable<15?'还需至少 '+Math.ceil(15-bank.trainable)+' 秒可训练录音。':bank?'已保存的素材无需重复添加。':'可先保存几段，积累到 15 秒以上再训练。')+'正式使用建议准备 10–20 分钟清晰独唱。';
}
$('method').onchange=$('epochs').onchange=trainingHelp;
function stats(){
  const report=bank?.report,active=bank?.current;
  $('bankState').textContent=!bank?'尚未收录':active?'当前 V'+bank.number+' · 累计 '+bank.epochs+' 轮':'待训练';
  const figures=[[bank?.enabled||0,'启用录音'],[clock(bank?.usable||0),'筛选后时长'],[clock(bank?.voiced||0),'有效发声']];
  $('stats').innerHTML=figures.map(([n,title])=>`<div><strong>${n}</strong><small>${title}</small></div>`).join('');
  $('bandTitle').textContent=report?.source==='singing'?'清唱音域分布':report?.source==='free'?'自由录音音域分布':'音域分布';
  const bands=report?.bands||['低音区','中音区','高音区'].map(label=>({label,range:'—',seconds:0}));
  const voiced=bands.reduce((total,band)=>total+band.seconds,0);
  $('range').textContent=voiced?report.low_note+' – '+report.high_note+' · 估计':bank?.voiced?'等待清唱':'等待录音';
  $('bands').innerHTML=bands.map(b=>`<div class="band"><span>${esc(b.label)}</span><div class="bandColumn"><div><b style="width:${Math.min(100,100*b.seconds/(voiced||1))}%"></b></div><small>${esc(b.range)}</small></div><strong>${stamp(b.seconds)}</strong></div>`).join('');
  const tips=report?.tips||['先用舒服的音高唱一段主歌和副歌。保存后，这里会根据你的实际录音提示还可以补哪些音。'];
  $('tips').innerHTML='<strong>'+icon('spark')+'补录建议</strong>'+tips.map(t=>'<p>'+esc(t)+'</p>').join('')+
    (bank?.trainable>3600?'<p>本库超过一小时，本次训练会从各段均匀抽取约 60 分钟。</p>':'');
}
function listAudio(){
  const el=$('bankAudio');
  $('showAudio').textContent='录音库'+(bank?'  '+bank.count:'');
  $('showVersions').textContent='版本与对比'+(bank?'  '+bank.version_count:'');
  if(!bank){
    el.innerHTML='<div class="bankEmpty">'+icon('mic')+'<span>收录后可试听原录音和筛选结果，选择哪些片段参与训练。</span></div>';
    return;
  }
  const r=bank.last_import, files=bank.samples.slice().reverse();
  const warnings=r.skipped||[];
  const skipped=warnings.length?`<details open class="skips"><summary>本次跳过 ${warnings.length} 段</summary>${warnings.map(item=>`<p><strong>${esc(item.name)}</strong>　${esc(item.reason)}</p>`).join('')}</details>`:'';
  el.innerHTML=`<div class="bankSummary"><span>本次新增 ${r.added||0} 段 · ${clock(r.seconds||0)}</span><span>已启用 ${bank.enabled} / ${bank.count} 段 · ${bank.trainable<15?'可训练素材不足 15 秒':bank.new_count+' 段未参与当前版训练'}</span></div>${skipped}
   <div class="savedRows">${files.map(s=>{
     const status=!s.enabled?'已停用':s.for_training<.75?'仅作参考':s.trained?'当前版已用':'待训练';
     return `<div class="savedRow"><div class="sampleMeta"><div class="sampleTitle"><strong title="${esc(s.name)}">${esc(s.name)}</strong><small>${status}</small></div>
      <div class="sampleFacts"><select class="kindSelect" data-label="${s.id}" aria-label="${esc(s.name)} 的分类" ${busy?'disabled':''}>${guideOptions(s.guide_step)}</select>
      <small>${date(s.created)}　原长 ${stamp(s.duration)} · 筛选后 ${stamp(s.usable)}${s.reserved?' · 留作参考 '+stamp(s.reserved):''}</small></div>
      ${s.issues.length?'<p>'+s.issues.map(esc).join('')+'</p>':''}</div>
      <div class="sampleTools">
      <button class="link listenSample" data-kind="source" data-id="${s.id}">原录音</button>
      <button class="link listenSample" data-kind="clean" data-id="${s.id}">筛选后</button>
      <a class="icon" href="${listenUrl('source',s.id)}" download="${esc(s.name.replace(/\.[^.]+$/,''))}.wav" title="保存原录音副本" aria-label="保存原录音副本">${icon('download')}</a>
      <button class="secondary changeBank" data-row="${s.id}" data-enabled="${s.enabled}" ${busy?'disabled':''}>${s.enabled?'停用':'启用'}</button></div>
      <div class="rowAudio" hidden><small></small><audio controls preload="none"></audio></div></div>`
   }).join('')}</div>
   <p class="bankFoot">停用会保留录音，后续训练将跳过该段。要消除过去训练的影响，可停用后从基础模型重新训练。</p>`;
  all('.listenSample').forEach(btn=>btn.onclick=()=>{
    const box=btn.closest('.savedRow').querySelector('.rowAudio');
    const player=box.querySelector('audio');
    const url=listenUrl(btn.dataset.kind,btn.dataset.id);
    all('#voices audio').forEach(other=>other.pause());
    box.hidden=false;box.querySelector('small').textContent=btn.textContent;
    if(player.getAttribute('src')!==url)player.src=url;
    player.play().catch(()=>toast('请点击音频控件播放。'));
  });
  all('[data-row]').forEach(b=>b.onclick=()=>updateBank(b.dataset.enabled==='true'?'disable':'enable',b.dataset.row));
  all('[data-label]').forEach(el=>el.onchange=()=>updateBank('label',el.dataset.label+'/'+el.value,el));
}
async function updateBank(action,item,field){
  const previous=field&&bank?.samples.find(r=>r.id===field.dataset.label)?.guide_step||'free';
  if(busy||!bank||recording||guideRecording){
    if(field)field.value=previous;
    return toast('请先结束录音或等待当前任务完成。');
  }
  if(field)field.disabled=true;
  const versionChange=action==='activate';
  if(versionChange&&samples.length)return toast('请先处理待保存录音，再切换训练版本。');
  try{
    const result=await api('voices/'+bank.id+'/'+action+'/'+item,null);
    if(bank?.id!==result.id)return;
    bank=result;
    await refresh(versionChange?bank.id:null);
    if(versionChange){
      renderBank();showPanel('versions');
      toast('已切换到 V'+bank.number+'，翻唱和续训都会使用这一版。');
    }else{
      const pos=document.querySelector('.savedRows')?.scrollTop||0;
      if(action!=='label')resetReview();
      stats();listAudio();trainingHelp();guideProgress();
      document.querySelector('.savedRows').scrollTop=pos;
    }
  }catch(e){
    if(field){field.value=previous;field.disabled=busy}
    toast(e.message);
  }
}
function showPanel(kind){
  all('.archivePanel audio').forEach(el=>el.pause());
  const audio=kind==='audio';
  $('bankAudio').hidden=!audio;$('bankVersions').hidden=audio;
  $('showAudio').classList.toggle('sel',audio);
  $('showVersions').classList.toggle('sel',!audio&&kind!=='example');
  $('compareExample').innerHTML=icon('playCircle')+(kind==='example'?'返回我的版本':'试听对比示例');
  $('compareExample').dataset.active=String(kind==='example');
  if(!audio)renderVersions(kind==='example');
}
function referenceName(info){
  const ids=info.reference.source_ids||Object.keys(info.reference.cuts||{});
  const clip=info.samples.find(s=>s.id===ids[0]);
  if(!clip)return '我的原录音';
  const title=clip.name.replace(/\.[^.]+$/,'').replace(/\s+\d+$/,'');
  return ids.length>1?'我的录音 · '+ids.length+' 段':'《'+title+'》';
}
function renderVersions(demo){
  const wrap=$('bankVersions'),info=demo?example:bank;
  if(!info?.versions.length){
    wrap.innerHTML='<div class="bankEmpty">'+icon('wave')+'<span>训练完成后，可用同一句录音对比原声和各版模型生成的声音。</span></div>';
    return;
  }
  const versions=info.versions,available=versions.filter(v=>demo?v.preview:v.resynthesis),now=info.current;
  const options=available.map(v=>`<option value="${v.id}">V${v.number} · 累计 ${v.total_epochs} 轮${v.distorted?' · 失真':''}</option>`).join('');
  const note=info.reference.held_out?'用首次训练时单独留出的录音，按原调重新生成。':'参考录音与训练素材有重叠，听感可能偏乐观。';
  const title=demo?'《晴窗》合成音节 · 只读示例':referenceName(info)+' · 同段试听 · '+stamp(info.reference.seconds);
  const showScore=demo||info.reference.held_out;
  const cover=!demo&&!versions.find(v=>v.id===now)?.distorted&&data.projects.flatMap(p=>p.versions.map(v=>({p,v}))).find(({p,v})=>
    p.name!==DEMO&&v.mode==='cover'&&classicTake(v)&&v.voice===info.id&&v.name===info.name+' · V'+info.number);
  wrap.innerHTML=`<div class="compareIntro"><strong>${esc(title)}</strong><small>${demo?'示例使用无歌词的合成旋律，与个人音色无关。':esc(note)}</small></div>
    ${versions.some(v=>v.distorted)?`<p class="distortedWarn">${versions.filter(v=>v.distorted).map(v=>'V'+v.number).join('、')} 检测到严重失真。已保留旧版供对照，请用正常版本翻唱。</p>`:''}
    ${available.length?`<div class="compareBox">
     <div class="abSelect" ${available.length===1?'hidden':''}><label>A <select class="text" id="testA" aria-label="选择试听版本 A">${options}</select></label>
      ${available.length>1?`<label>B <select class="text" id="testB" aria-label="选择试听版本 B">${options}</select></label>`:''}
     </div>
     <div class="switchPlayer"><div class="segments" id="testSwitch"><button data-listen="ref">${demo?'示例原声':'我的原声'}</button><button data-listen="A">听 A</button>${available.length>1?'<button data-listen="B">听 B</button>':''}</div><audio controls preload="metadata" id="testAudio"></audio></div>
     <div id="delta" role="status"></div></div>`:'<p class="note">本版缺少同段试听，仍可在工作台用这个音色翻唱。</p>'}
     ${demo?'':`<p class="note scoreHelp">同段试听沿用你的旋律和咬字，方便听清音色和失真。要判断换唱效果，可在工作台切换「原人声」和「新歌声」。</p>
     ${cover?`<button class="link coverShortcut" id="openVocal">${icon('playCircle')}听实际翻唱《${esc(cover.p.name)}》的单独人声</button>`:''}`}
     ${showScore?'<details class="scoreHelp"><summary>跨旋律参考分怎么算？</summary><p>为了让历次分数可比，每版都另用《晴窗》的 12 秒合成旋律测试，与固定原声比较音色特征。分数在 −1 到 1 之间，与上方同段试听分开计算。它不能换算为像你的百分比，也不能衡量咬字或自然度。</p></details>':''}
     <div class="historyList">${versions.map(v=>`<div class="historyLine">
       <div><strong>V${v.number}</strong> ${v.id===now?'<span class="currentTag">当前</span>':''}${v.distorted?'<span class="badTag">失真</span>':''}<small>${demo?'合成清唱':date(v.created)}</small></div>
       <div><strong>${v.parent?'从 V'+v.parent+' 续训':'从基础模型训练'} · ${v.epochs} 轮</strong>
       <small>${v.sampled?'抽样 ':''}${clock(v.duration)} 素材 · 累计 ${v.total_epochs} 轮</small></div>
       <div class="score"><strong>${showScore?asScore(v.score):'—'}</strong><small>${showScore?'跨旋律参考分':'参考有重叠'}</small></div>
       ${demo?'':v.id===now?'<button class="secondary toStudio">用来翻唱</button>':`<button class="secondary changeBank" data-activate="${v.id}" ${busy?'disabled':''}>设为当前</button>`}
     </div>`).join('')}</div>`;
  all('[data-activate]').forEach(b=>b.onclick=()=>updateBank('activate',b.dataset.activate));
  all('.toStudio').forEach(b=>b.onclick=useBank);
  if(cover)$('openVocal').onclick=()=>{
    if(input&&!input.demo&&!confirm('工作台有未处理的歌曲，切换到已保存的翻唱吗？'))return;
    openProject(cover.p.id,cover.v.id);
    const dry=tracks.findIndex(t=>t.file===cover.v.take+'.wav');
    if(dry>=0)setTrack(dry,false);
  };
  if(!available.length)return;
  const audio=$('testAudio'),s1=$('testA'),s2=$('testB');
  const selected=available.find(v=>v.id===now&&!v.distorted)||available.find(v=>!v.distorted)||available[0];
  s1.value=selected.id;
  if(s2)s2.value=(available.find(v=>v.number===selected.parent&&!v.distorted)||available.find(v=>v.id!==selected.id&&!v.distorted)||available.find(v=>v.id!==selected.id)).id;
  let playing='';
  const byID=id=>available.find(v=>v.id===id);
  function listen(slot,auto=true){
    const preserve=playing&&(!demo||(playing!=='ref'&&slot!=='ref'));
    const pos=preserve?audio.currentTime:0;
    const ref=slot==='ref',v=ref?null:byID((slot==='A'?s1:s2).value);
    const url=demo?'/static/example/'+(ref?'reference':'v'+v.number)+'.wav':listenUrl(ref?'reference':'preview',ref?info.id:v.id);
    const first=byID(s1.value),second=s2?byID(s2.value):null;
    all('#testSwitch button').forEach(b=>{
      const k=b.dataset.listen;
      if(k!=='ref')b.textContent='V'+(k==='A'?first:second).number+' 生成';
      b.classList.toggle('sel',k===slot);b.setAttribute('aria-pressed',String(k===slot));
    });
    const diff=second&&showScore&&Number.isFinite(first.score)&&Number.isFinite(second.score)?first.score-second.score:null;
    $('delta').textContent=(ref?(demo?'示例原声':'我的原声'):'V'+v.number+' 模型生成')+
      (demo?'':'　·　点击上方按钮，可在同一位置切换试听')+
      (diff===null?'':'　｜　跨旋律参考分 A − B '+(diff>0?'+':'')+diff.toFixed(3));
    if(audio.getAttribute('src')!==url){
      audio.src=url;
      if(pos>0&&pos<(demo?12:info.reference.seconds)-.05)audio.currentTime=pos;
    }
    playing=slot;
    if(auto){
      all('#voices audio').forEach(el=>{if(el!==audio)el.pause()});
      audio.play().catch(e=>{if(e.name!=='AbortError')toast('请点击播放器试听。')});
    }
  }
  all('[data-listen]').forEach(b=>b.onclick=()=>listen(b.dataset.listen));
  for(const [s,other,slot] of [[s1,s2,'A'],[s2,s1,'B']]){
    if(s)s.onchange=()=>{
      if(other&&other.value===s.value)other.value=available.find(v=>v.id!==s.value).id;
      listen(slot,!audio.paused);
    };
  }
  listen('A',false);
}
function useBank(){
  if(!bank?.current)return;
  renderPerformer(bank.id);location.hash='studio';
}
$('voiceLink').parentElement.onclick=()=>{
  const selected=savedBanks().find(v=>v.id===$('voice').value);
  if(selected&&selected.id!==bank?.id)changeSelection(selected.id);
};
$('useBank').onclick=useBank;
$('showAudio').onclick=()=>showPanel('audio');
$('showVersions').onclick=()=>showPanel('versions');
$('compareExample').onclick=async()=>{
  if($('compareExample').dataset.active==='true')return showPanel('versions');
  try{
    if(!example)example=await (await fetch('/static/example/compare.json')).json();
    showPanel('example');
    $('bankVersions').scrollIntoView({block:'nearest'});
  }catch{toast('可按 README 的可选步骤在本机生成对比示例。')}
};
function changeSelection(id){
  if(recording||guideRecording||busy||samples.length){
    $('bankSelect').value=bank?.id||'';
    return toast('请先保存本次录音或移除待保存的片段，再切换声音库。');
  }
  loadBank(id).catch(e=>{bankPicker();toast(e.message)});
}
$('bankSelect').onchange=e=>changeSelection(e.target.value);
$('newBank').onclick=()=>changeSelection('');
$('archiveBank').onclick=async()=>{
  if(busy||recording||guideRecording||!bank||samples.length)return toast('请先结束任务并处理尚未保存的录音。');
  if(!confirm('将「'+bank.name+'」的所有录音和音色版本移到本机归档？已导出的歌曲不受影响。'))return;
  try{
    all('#voices audio').forEach(el=>{el.pause();el.removeAttribute('src');el.load()});
    await api('archive/voice/'+bank.id,null);await refresh();await loadBank(savedBanks()[0]?.id||'');toast('已移入 data/archive/voice。');
  }catch(e){toast(e.message)}
};
function clearSavedSamples(){
  const rejected=new Set(bank.last_import.skipped?.map(row=>row.name));
  const ids=bank.last_import.sample_ids;
  samples=samples.filter((s,i)=>{
    if(Array.isArray(ids)?!ids[i]:rejected.has(s.file.name))return true;
    URL.revokeObjectURL(s.url);return false;
  });
  drawSamples();
}
async function afterImport(next){
  const saved=bank.last_import.job_id===next.id;
  const task=focusTask(),fromPlan=!!task&&samples.some(s=>s.task===task);
  if(saved)clearSavedSamples();
  location.hash='voices';
  if(next.trained){
    showPanel('versions');
    toast('已保存并选中 V'+next.trained+(next.evaluated?'，可试听或回工作台翻唱。':'。评估未完成，仍可正常翻唱。'),5000);
    $('bankVersions').scrollIntoView({block:'nearest'});
  }else{
    if(saved&&fromPlan){focusSaved(task);return}
    toast(next.added?'已收录 '+next.added+' 段，音域分析已更新。':'未新增素材，未启动训练。请查看录音库的跳过原因。',4800);
    if(!next.added)$('bankAudio').scrollIntoView({block:'nearest'});
  }
}
async function initBank(){
  resetCoach();
  await refresh();
  const saved=lastBank(),banks=savedBanks(),running=data.job?.state==='running';
  const target=running&&data.job.profile||saved;
  await loadBank(banks.find(v=>v.id===target)?.id||banks[0]?.id||'');
  openComparison();
  if(running){setBusy(true);showJob(data.job);poll()}
}
function openComparison(){
  if(location.hash==='#voices/plan'&&focusAvailable()){
    if(!focusEnabled()||!guideOpen)useFocus(true);
    $('coach').scrollIntoView({block:'start'});return;
  }
  if(location.hash!=='#voices/compare')return;
  showPanel('versions');
  $('bankVersions').closest('article').scrollIntoView({block:'start'});
}
window.addEventListener('hashchange',openComparison);
initBank().catch(e=>toast(e.message,15000));
