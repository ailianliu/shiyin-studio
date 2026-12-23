'use strict';

const refinePresets={
  auto:{name:'AI 自动',tip:'对照原唱逐音修正，保留滑音和颤音。',
    tune:45,stability:40,vibrato:98,level:35,breath:22,repair:true},
  off:{tip:'关闭音准和力度调整，仍可单独美化人声。'},
  natural:{name:'轻修',tip:'轻调音准和力度，尽量保留原来的起伏。',
    tune:20,stability:25,vibrato:100,level:25,breath:15,repair:true},
  studio:{name:'录音室',tip:'稳住长音，平衡轻重，保留自然颤音。',
    tune:35,stability:40,vibrato:90,level:45,breath:30,repair:true},
  strong:{name:'加强',tip:'修音更明显，可能会损失一些自然感。',
    tune:65,stability:70,vibrato:80,level:60,breath:45,repair:true}
};
const refineLevels=['tune','stability','vibrato','level','breath'];
// Remix and both auditions follow the saved take, even after switching engines.
function classicTake(v=version){
  return !!v?.take&&v.take!=='vocals'&&v.engine!=='soulx';
}
function refineSettings(){
  const result={preset:value('refine'),repair:$('refine_repair').checked};
  for(const key of refineLevels)result[key]=+$('refine_'+key).value;
  return result;
}
function fineTuned(settings){
  const preset=refinePresets[settings?.preset];
  return !!preset?.name&&[...refineLevels,'repair'].some(k=>settings[k]!=null&&settings[k]!==preset[k]);
}
function refineName(settings){
  return (refinePresets[settings?.preset]?.name||'精修')+(fineTuned(settings)?'（微调）':'');
}
function refineLabel(v){
  return v?.refined?' · '+refineName(v.refine):'';
}
function showRefineStats(v){
  const report=v?.refined&&v.refine_report;
  const stats=[];
  if(report?.detected_notes>0)stats.push('识别 '+report.detected_notes+' 个稳定音段');
  if(report?.detected_notes>0&&!report.tuned_seconds&&!report.rerendered_count)stats.push('音高保留原样');
  if(report?.tuned_seconds>0)stats.push('修音 '+report.tuned_seconds+' 秒');
  if(report?.rerendered_count>0)stats.push('局部换声修复 '+report.rerendered_count+' 处');
  if(report?.level_peak_db>0)stats.push('力度最多调整 '+report.level_peak_db+' dB');
  if(report?.breath_seconds>0)stats.push('减弱疑似气声 '+report.breath_seconds+' 秒');
  if(report?.skipped_count>0)stats.push(report.skipped_count+' 处跳音未确认，已保留');
  if(report&&!stats.length)stats.push('没有检测到需要处理的片段');
  $('refineStats').hidden=!stats.length;
  $('refineStats').textContent='本版精修 · '+stats.join(' · ');
}
function expandRefine(open){
  $('refineToggle').setAttribute('aria-expanded',String(open));
  $('refineAdvanced').hidden=!open;
}
function renderRefine(){
  const eligible=classicTake(),preset=value('refine'),off=preset==='off';

  $('refineTip').textContent=refinePresets[preset].tip;
  $('refineToggle').hidden=off;
  if(off)expandRefine(false);
  $('refineReset').disabled=!fineTuned(refineSettings());
  $('refineCompare').hidden=!eligible;
  $('refineCompare').disabled=busy||off;
  $('refineCompare').title=busy?'请等当前任务完成后再试听':off?'请先选择精修档位':'从当前进度听约 12 秒，开头自动跳过前奏';
  const scope=
    off?'':!eligible?'生成翻唱后可对比后期前后的同一句。':
    busy?'当前任务完成后可对比试听。':'';
  $('refineScope').hidden=!scope;
  $('refineScope').textContent=scope;
}
function restoreRefine(settings={preset:'auto'},collapse=true){
  const preset=refinePresets[settings?.preset]?.name?settings.preset:'off';
  const defaults=refinePresets[preset==='off'?'studio':preset];
  select('refine',preset);
  for(const key of refineLevels){
    const id='refine_'+key;
    $(id).value=settings?.[key]??defaults[key];
    updateSlider(id);
  }
  $('refine_repair').checked=settings?.repair??defaults.repair;
  if(collapse)expandRefine(false);
  renderRefine();
}
all('#refine button').forEach(btn=>btn.onclick=()=>{
  if(value('refine')!==btn.dataset.val)restoreRefine({preset:btn.dataset.val},false);
});
for(const key of refineLevels){
  const id='refine_'+key;
  $(id).oninput=()=>{updateSlider(id);renderRefine()};
}
$('refine_repair').onchange=renderRefine;
$('refineReset').onclick=()=>restoreRefine({preset:value('refine')},false);
$('refineToggle').onclick=()=>expandRefine($('refineAdvanced').hidden);
$('refineCompare').onclick=()=>auditionPair(true);
restoreRefine();
