'use strict';

// The same bank may have an RVC model and standalone recordings. Keep the
// choices independent so a round trip through the other engine is reversible.
const chosenVoice={rvc:'',soulx:''}, chosenReference=new Map();
const isSoul=()=>value('engine')==='soulx';
const soulVoices=()=>data.soul?.voices||[];
const soulBank=id=>soulVoices().find(v=>v.id===id);
const eligibleSample=s=>s.seconds>=6;
const performanceStyles={
  original:['原唱法','保留原唱的音高起伏，伴奏不变。'],
  steady:['稳音','收稳音准，减轻不规则的抖动，伴奏不变。'],
  expressive:['抒情','收稳音准，在长音尾部加入轻颤，伴奏不变。']
};
function performanceLabel(v){
  if(v?.engine!=='soulx')return '';
  const style=performanceStyles[v.performance];
  return style?' · '+style[0]+(v.performance==='original'?'':' '+(v.performance_amount??65)+'%'):'';
}
function renderPerformance(){
  const style=value('performance');
  $('performanceLevel').hidden=style==='original';
  $('performanceTip').textContent=style!=='original'&&+$('performance_amount').value===0?
    '强度为零，调高后才能听到唱法变化。':performanceStyles[style][1];
}
function restorePerformance(v){
  $('performance_amount').value=v?.performance_amount??$('performance_amount').defaultValue;
  updateSlider('performance_amount');
  select('performance',performanceStyles[v?.performance]?v.performance:'expressive');
}
$('performance_amount').oninput=()=>{updateSlider('performance_amount');renderPerformance()};
restorePerformance();

function soulProblem(){
  if(!data.soul?.ready)return data.soul?.message||'本机的 SoulX 模型尚未就绪，仍可使用经典翻唱。';
  const item=soulBank($('voice').value);
  if(!item)return '请选择可用的声音库，或在「我的声音」里保存并启用一段清唱。';
  if(!item.samples.some(eligibleSample))return '没有足够长的参考录音。请在「我的声音」里保存一段至少 6 秒的连续清唱。';
  if($('reference').selectedOptions[0]?.disabled)return '之前的参考录音已不可用，请改选其他录音或自动选择。';
  return '';
}
function renderEngineActions(){
  const soul=isSoul(),problem=soul?soulProblem():'';
  renderRefine();
  $('soulNotice').hidden=!problem;
  $('soulNotice').textContent=problem;
  $('soulPreview').hidden=!soul||!(project||input);
  $('soulPreview').disabled=busy||!!problem;
  $('soulPreview').title=problem||'从当前进度试听约 12 秒，开头自动跳过前奏';
  $('cover').innerHTML=icon('spark')+(soul?'生成整首':'生成翻唱');
  $('cover').disabled=busy||!!problem;
  $('cover').title=problem;
  $('hint').textContent=classicTake()?'调整精修或美化后，点「重新混音」另存新版本':
    version?'只调美化或混音，点「重新混音」另存新版本':
    project?(soul?'美化对比使用原人声，演绎效果请听小样':'美化试听使用原人声，点「生成翻唱」替换音色'):
    soul?'选好歌曲后可试听约 12 秒，满意再生成整首':'音频与模型仅保存在本机';
}
function describeReference(){
  const el=$('reference'),item=soulBank($('voice').value);
  const sample=item?.samples.find(s=>s.id===el.value);
  el.title=sample?.name||el.selectedOptions[0]?.text||'';
  $('referenceTip').textContent=sample?.guide_step==='speech'?'选中了说话录音。参考清唱往往更自然。':
    '取 6–10 秒连续人声。优先选清晰、无伴奏的独唱。';
  $('referenceTip').hidden=!!soulProblem();
  renderEngineActions();
}
function describePerformer(preferredReference){
  const id=$('voice').value,engine=value('engine'),soul=isSoul();
  const v=soul?soulBank(id):data.voices.find(v=>v.id===id);
  chosenVoice[engine]=id;
  $('voice').title=v?.name||'';
  if(!soul){
    $('voiceDesc').textContent=!v?'请先录音或导入清唱':v.demo?'内置示例 · 训练后可换成自己的声音':
      (v.number?'当前 V'+v.number:'独立音色')+' · '+clock(v.duration)+' 素材 · 累计 '+v.epochs+' 轮';
    renderEngineActions();
    return;
  }
  $('voiceDesc').textContent=v?(v.demo?'合成示例 · ':'')+'直接参考录音，无需训练，不受训练版本影响。':
    '在「我的声音」保存清唱即可演绎，无需训练。';
  const el=$('reference'), clips=v?.samples||[];
  const selected=preferredReference??chosenReference.get(id)??'';
  el.replaceChildren(new Option('自动选择 · 优先清唱',''));
  for(const clip of clips){
    const kind=clipKinds[clip.guide_step]||'录音';
    const available=eligibleSample(clip);
    const option=new Option((available?'':'不足 6 秒 · ')+clip.name+' · '+kind+' · '+clock(clip.seconds),clip.id);
    option.disabled=!available;
    el.add(option);
  }
  if(selected&&v&&!clips.some(c=>c.id===selected)){
    const missing=new Option('已停用或移除，请重新选择',selected);
    missing.disabled=true;el.add(missing);
  }
  el.value=v?selected:'';
  if(v)chosenReference.set(id,el.value);
  el.disabled=!clips.length;
  describeReference();
}
function renderPerformer(prefer,reference){
  const el=$('voice'),soul=isSoul();
  $('voiceLink').textContent=soul?'管理参考录音':'训练我的声音';
  $('soulSettings').hidden=!soul;
  $('blendSetting').hidden=soul;
  const options=soul?soulVoices():data.voices.filter(v=>!v.schema||v.current);
  const id=prefer||chosenVoice[value('engine')];
  el.replaceChildren(...options.map(v=>new Option(v.name+(!soul&&v.number?' · V'+v.number:''),v.id)));
  if(!options.length)el.add(new Option(soul?'暂无可用录音':'暂无可用音色',''));
  else if(options.some(v=>v.id===id))el.value=id;
  else if(id&&soul){
    const missing=new Option('原声音库不可用，请重新选择','');
    missing.disabled=true;el.add(missing);el.value='';
  }else if(soul)el.value=(options.find(v=>!v.demo)||options[0]).id;
  el.disabled=!options.length;
  describePerformer(reference);
}
function switchEngine(engine,prefer,reference){
  const current=$('voice').value;
  select('engine',engine);
  const sameBank=engine==='soulx'?soulBank(current):data.voices.find(v=>v.id===current&&(!v.schema||v.current));
  const match=sameBank&&(!sameBank.demo||engine==='rvc')?current:'';
  renderPerformer(prefer||chosenVoice[engine]||match,reference);
}
function restorePerformer(v){
  if(v.engine==='soulx'){
    restorePerformance(v);
    switchEngine('soulx',v.voice,v.reference||'');
  }else switchEngine('rvc',v.voice);
}
function engineSettings(){
  return isSoul()?{engine:'soulx',reference:$('reference').value,performance:value('performance'),
    performance_amount:+$('performance_amount').value}:takeSettings();
}
function takeSettings(v){
  const soul=v?.engine==='soulx';
  const result={engine:soul?'soulx':'rvc',reference:soul?v.reference||'':'',
    performance:soul?v.performance||'expressive':'original',performance_amount:soul?v.performance_amount??65:0};
  // A remix uses the saved vocal, even if a different singer is selected now.
  if(v)Object.assign(result,{voice:v.voice||'',octave:v.octave??0,blend:v.blend??.45});
  return result;
}
all('#engine button').forEach(b=>b.onclick=()=>switchEngine(b.dataset.val));
$('voice').onchange=()=>describePerformer();
$('reference').onchange=()=>{
  chosenReference.set($('voice').value,$('reference').value);
  describeReference();
};
$('soulPreview').onclick=()=>start('soul_preview');

// Listen to the temporary vocal and mix at the same position. A new preview
// only starts after pressing Play, even when the source song was playing.
const soulDialog=$('soulDialog'),soulClip=$('soulClip');
function showSoulPreview(result){
  a.pause();
  $('soulClipInfo').textContent='从 '+clock(result.start)+' 开始，约 '+Math.round(result.seconds)+' 秒'+
    (result.reference_name?' · 参考录音「'+result.reference_name+'」':'');
  const base='/api/soul_preview/'+encodeURIComponent(result.id)+'/';
  function listen(dry,first=false){
    const name=dry?'vocal.wav':'mix.wav';
    if(!first&&soulClip.getAttribute('src')===base+name)return;
    const pos=first||soulClip.ended?0:soulClip.currentTime;
    const resume=!first&&!soulClip.paused;
    soulClip.pause();
    for(const [btn,on] of [[$('soulDry'),dry],[$('soulMix'),!dry]]){
      btn.classList.toggle('sel',on);
      btn.setAttribute('aria-pressed',String(on));
    }
    soulClip.onloadedmetadata=()=>{
      if(!soulDialog.open)return;
      if(pos>0)soulClip.currentTime=Math.min(pos,soulClip.duration);
      if(resume)soulClip.play().catch(()=>{});
    };
    soulClip.onerror=()=>{if(soulDialog.open)$('soulClipInfo').textContent='暂时无法读取小样，请关闭窗口后重新生成。'};
    soulClip.src=base+name;
  }
  $('soulDry').onclick=()=>listen(true);
  $('soulMix').onclick=()=>listen(false);
  soulDialog.showModal();listen(false,true);
}
soulDialog.onclose=()=>{
  if(soulDialog.open)return;
  soulClip.onloadedmetadata=soulClip.onerror=null;
  soulClip.pause();soulClip.removeAttribute('src');soulClip.load();
};
