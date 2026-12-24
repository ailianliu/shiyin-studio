'use strict';

const refinePresets={
  off:{tip:'不做修音，仍可单独设置人声美化。'},
  natural:{name:'自然轻修',tip:'轻调音准和力度，保留更多演唱起伏。',
    tune:32,stability:35,vibrato:100,level:34,breath:18,tone:25,repair:true},
  studio:{name:'录音室',tip:'稳住长音，收敛刺耳声，尽量保留音色和颤音。',
    tune:58,stability:62,vibrato:96,level:58,breath:30,tone:48,repair:true},
  strong:{name:'加强',tip:'加强音准和力度控制。声音发紧时可退回「录音室」。',
    tune:78,stability:78,vibrato:88,level:72,breath:45,tone:65,repair:true}
};
const refineLevels=['tune','stability','vibrato','level','breath','tone'];
const personalSliders=controls.filter(id=>id!=='delay_ms');
let performerKey='',historyTune=null,savingPersonal=false;
const performer=()=>data.voices.find(v=>v.id===$('voice').value);

function personalSettings(){
  const settings={beauty:value('beauty'),refine:refineSettings()};
  for(const id of personalSliders)settings[id]=+$(id).value;
  settings.blend/=100;
  return settings;
}
function sameSettings(a,b){
  return !!b&&[...personalSliders,'beauty'].every(k=>a[k]===b[k])&&
    (a.refine.range_tone??0)===(b.refine.range_tone??0)&&
    [...refineLevels,'preset','repair'].every(k=>a.refine[k]===b.refine[k]);
}
function applyPersonal(settings){
  const p=performer()?.personal;
  settings=settings||p?.custom||p?.recommended;
  for(const id of personalSliders){
    $(id).value=settings?(id==='blend'?Math.round(settings.blend*100):settings[id]):$(id).defaultValue;
    updateSlider(id);
  }
  select('beauty',settings?.beauty||'natural');
  restoreRefine(settings?.refine);
}
function syncPersonal(voice,historical){
  // Refreshing the library alone should never erase an unsaved edit.
  const key=voice?voice.id+'/'+(voice.current||''):'';
  if(historical)historyTune=personalSettings();
  else if(key!==performerKey){
    historyTune=null;
    applyPersonal();
  }
  performerKey=key;
  renderPersonal();
}
function sameSinger(v){
  if(!version)return true;
  return classicTake()&&v.id===version.voice&&(version.voice_version?
    v.current===version.voice_version:version.name===v.name+' · V'+v.number);
}
function renderPersonal(){
  const v=performer(),p=v?.personal;
  $('personalBox').hidden=!p?.recommended;
  if(!p?.recommended)return;
  const settings=personalSettings(),mine=sameSettings(settings,p.custom);
  const recommended=sameSettings(settings,p.recommended),historical=version&&sameSettings(settings,historyTune);
  const compatible=sameSinger(v);
  $('personalState').textContent=mine?'我的默认':recommended?(p.custom?'本次推荐':'自动推荐'):
    historical?'此版参数':'手动微调';
  $('useRecommended').hidden=recommended;
  $('usePersonal').hidden=!p.custom||mine;
  $('savePersonal').hidden=!compatible||mine||recommended||historical;
  $('clearPersonal').hidden=!compatible||!p.custom||(!mine&&!recommended);
  all('#personalBox button').forEach(btn=>btn.disabled=busy||savingPersonal);
  let note=mine?'新歌会自动套用这版音色的自定义设置。':
    recommended?(p.note||'已按你的音色调整修音和混音，可继续微调。'):
    historical?'沿用作品保存的设置。可先套用推荐再试听。':
    '微调仅用于这次。点「记住微调」可用于以后的新歌。';
  if(!compatible)note='试听和重混沿用原干声。要使用所选音色和融合度，请点「生成翻唱」。';
  else if(version&&!historical&&settings.blend!==version.blend)
    note+=' 试听和重混沿用原干声，改融合度需点「生成翻唱」。';
  $('personalNote').textContent=note;
}
async function savePersonal(reset){
  const v=performer(),p=v?.personal;
  if(busy||savingPersonal||!p?.recommended||!sameSinger(v))return;
  const current=personalSettings(),take=version;
  if(reset&&!confirm('清除「'+v.name+' · V'+v.number+'」记住的微调，恢复自动推荐？已保存的作品不受影响。'))return;
  savingPersonal=true;renderPersonal();
  try{
    const body=JSON.stringify({version:v.current,settings:reset?null:current});
    const res=await api('voices/'+v.id+'/personal',body);
    const target=data.voices.find(row=>row.id===v.id&&row.current===v.current);
    if(target)target.personal=res.personal;
    if(reset&&target&&target===performer()&&version===take&&sameSettings(current,personalSettings()))applyPersonal();
    toast('「'+v.name+' · V'+v.number+'」'+(reset?'已恢复自动推荐。':'已记住微调，下次翻唱会自动套用。'));
  }catch(e){toast(e.message,6000)}
  finally{savingPersonal=false;renderPersonal()}
}
$('useRecommended').onclick=()=>applyPersonal(performer().personal.recommended);
$('usePersonal').onclick=()=>applyPersonal();
$('savePersonal').onclick=()=>savePersonal(false);
$('clearPersonal').onclick=()=>savePersonal(true);

// A remix or audition can only refine a saved RVC take. Early RVC versions have no engine field.
function classicTake(v=version){
  return !!v?.take&&v.take!=='vocals'&&(v.engine||'rvc')==='rvc';
}
function refineSettings(){
  const result={preset:value('refine'),repair:$('refine_repair').checked};
  for(const key of refineLevels)result[key]=+$('refine_'+key).value;
  // Earlier services reject unknown refinement options, even when set to zero.
  if(data.range_tone)result.range_tone=result.preset==='off'?0:+$('refine_range_tone').value;
  return result;
}
function fineTuned(settings){
  const preset=refinePresets[settings?.preset];
  return !!preset?.name&&[...refineLevels,'repair'].some(k=>settings[k]!=null&&settings[k]!==preset[k]);
}
function refineName(settings){
  const name=(refinePresets[settings?.preset]?.name||'AI 修音')+(fineTuned(settings)?'（微调）':'');
  return settings?.range_tone>0&&settings.preset!=='off'?'高低音润色 '+settings.range_tone+'% · '+name:name;
}
function refineLabel(v){
  return v?.refined?' · '+refineName(v.refine):'';
}
function showRefineStats(v){
  const report=v?.refined&&v.refine_report;
  const stats=[];
  if(report?.high_seconds>0)stats.push('柔化高音 '+report.high_seconds+' 秒');
  if(report?.low_seconds>0)stats.push('加厚低音 '+report.low_seconds+' 秒');
  if(report?.tuned_seconds>0)stats.push('校准音高 '+report.tuned_seconds+' 秒');
  if(report?.rerendered_count>0)stats.push('修复异常音符 '+report.rerendered_count+' 处');
  if(report?.level_peak_db>0)stats.push('力度最多调整 '+report.level_peak_db+' dB');
  if(report?.breath_seconds>0)stats.push('减弱疑似气声 '+report.breath_seconds+' 秒');
  if(report?.harsh_seconds>0)stats.push('减轻刺耳声 '+report.harsh_seconds+' 秒');
  if(report?.mud_seconds>0)stats.push('减轻浑浊 '+report.mud_seconds+' 秒');
  if(report?.checked_seconds>0)stats.push((report.reference_checked?'参照本人录音复核音色 ':'音色复核 ')+report.checked_seconds+' 秒');
  if(report?.protected_seconds>0)stats.push('为保留音色，沿用修音前歌声 '+report.protected_seconds+' 秒');
  if(report?.skipped_count>0)stats.push(report.skipped_count+' 处跳音未确认，已保留');
  if(report&&!stats.length)stats.push('没有检测到需要处理的片段');
  const panel=$('refineStats');
  const marks=Array.isArray(v?.melody_repairs)?v.melody_repairs.filter(t=>Number.isFinite(t)&&t>=0):[];
  panel.replaceChildren();
  panel.hidden=!stats.length&&!marks.length;
  panel.textContent=stats.length?(isDuet(v)?'男声修音':'本版修音')+' · '+stats.join(' · '):'';
  if(marks.length){
    const points=document.createElement('div');
    points.className='repairMarks';
    points.append('换声时修正跳音 '+marks.length+' 处，点击回听');
    for(const t of marks){
      const btn=document.createElement('button');
      btn.type='button';
      btn.textContent=clock(t)+'.'+String(Math.round(t*100)%100).padStart(2,'0');
      btn.title='从这处跳音前 2 秒播放当前音轨';
      btn.setAttribute('aria-label','回听 '+btn.textContent+' 附近的跳音修复');
      btn.onclick=()=>{
        if(!Number.isFinite(a.duration))return toast('音轨还在载入，请稍后再试。');
        a.currentTime=Math.min(a.duration,Math.max(0,t-2));
        play();
      };
      points.appendChild(btn);
    }
    panel.appendChild(points);
  }
}
function expandRefine(open){
  $('refineToggle').setAttribute('aria-expanded',String(open));
  $('refineAdvanced').hidden=!open;
}
function renderRefine(){
  const eligible=classicTake(),preset=value('refine'),off=preset==='off';
  const settings=refineSettings();
  $('refineTip').textContent=refinePresets[preset].tip;
  $('refineToggle').hidden=off;
  if(off)expandRefine(false);
  $('rangeToneRow').hidden=off;
  $('rangeTone').checked=settings.range_tone>0;
  $('rangeTone').disabled=off||!data.range_tone;
  $('rangeToneLevel').hidden=off||!data.range_tone;
  $('rangeToneTip').textContent=data.range_tone?'高音更柔和，低音更饱满。':
    '要启用润色，请先保存录音，在「使用帮助」关闭本机服务，再重启拾音。';
  $('refineReset').disabled=!fineTuned(settings)&&!settings.range_tone;
  $('refineCompare').hidden=!eligible;
  $('refineCompare').disabled=busy||off;
  $('refineCompare').title=busy?'请等当前任务完成后再试听':off?'请先选择修音档位':'从当前进度听约 12 秒，开头自动跳过前奏';
  let scope='';
  if(eligible){
    if(busy)scope='当前任务完成后可对比试听。';
    else if(!off)scope=isDuet()?'拖到有男声的一句，点「修音前后」对比约 12 秒。':'拖到想听的一句，点「修音前后」对比约 12 秒。';
    else if(version.refined)scope='点「重新混音」可另存未修音版，当前版本会保留。';
  }else if(version)scope='当前版本仅支持美化和混音。点「生成翻唱」后可用修音。';
  else if(project)scope='修音只用于「生成翻唱」，不影响原分轨混音。';
  else if(!off)scope='生成翻唱后，可带伴奏对比同一句的修音效果。';
  $('refineScope').hidden=!scope;
  $('refineScope').textContent=scope;
  renderPersonal();
}
function restoreRefine(settings='studio',collapse=true){
  const saved=typeof settings==='string'?null:settings;
  const choice=saved?saved.preset:settings;
  const preset=refinePresets[choice]?.name?choice:'off';
  const defaults=refinePresets[preset==='off'?'studio':preset];
  select('refine',preset);
  for(const key of refineLevels){
    const id='refine_'+key;
    // Older versions did not have tone processing.
    $(id).value=saved?.[key]??(saved&&key==='tone'?0:defaults[key]);
    updateSlider(id);
  }
  $('refine_range_tone').value=preset==='off'?0:saved?.range_tone??0;
  updateSlider('refine_range_tone');
  $('refine_repair').checked=saved?.repair??defaults.repair;
  if(collapse)expandRefine(false);
  renderRefine();
}
all('#refine button').forEach(btn=>btn.onclick=()=>{
  if(value('refine')!==btn.dataset.val)restoreRefine(btn.dataset.val,false);
});
for(const key of [...refineLevels,'range_tone']){
  const id='refine_'+key;
  $(id).oninput=()=>{updateSlider(id);renderRefine()};
}
$('rangeTone').onchange=()=>{
  $('refine_range_tone').value=$('rangeTone').checked?75:0;
  $('refine_range_tone').oninput();
};
$('refine_repair').onchange=renderRefine;
$('refineReset').onclick=()=>restoreRefine(value('refine'),false);
$('refineToggle').onclick=()=>expandRefine($('refineAdvanced').hidden);
$('refineCompare').onclick=()=>auditionPair('mix');
restoreRefine();
