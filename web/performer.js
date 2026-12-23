'use strict';
let currentVoice='';
function performanceLabel(){return ''}
function takeSettings(v){
  return v?{engine:'rvc',voice:v.voice||'',octave:v.octave??0,blend:v.blend??.45}:{engine:'rvc'};
}
function renderEngineActions(){
  renderRefine();
  $('cover').disabled=busy;
  $('hint').textContent=classicTake()?'调整后点「重新混音」，原始干声和之前的版本都会保留':
    project?'分轨已就绪，选好音色后点「生成翻唱」':'音频与模型仅保存在本机';
}
function describePerformer(){
  const id=$('voice').value;
  currentVoice=id;
  const v=data.voices.find(v=>v.id===id);
  $('voice').title=v?.name||'';
  $('voiceDesc').textContent=!v?'可在「我的声音」训练或导入音色':v.demo?'内置示例 · 训练后可换成自己的声音':
    (v.number?'当前 V'+v.number:v.imported?'导入音色':'独立音色')+
    (v.duration?' · '+clock(v.duration)+' 素材':'')+' · 累计 '+v.epochs+' 轮';
  renderEngineActions();
}
function renderPerformer(prefer){
  const el=$('voice'),id=prefer||currentVoice;
  const voices=data.voices.filter(v=>!v.schema||v.current);
  el.replaceChildren(...voices.map(v=>new Option(v.name+(v.number?' · V'+v.number:''),v.id)));
  if(!voices.length)el.add(new Option('暂无可用音色',''));
  else if(voices.some(v=>v.id===id))el.value=id;
  el.disabled=!voices.length;
  describePerformer();
}
function switchEngine(_,id){renderPerformer(id)}
function restorePerformer(v){renderPerformer(v.voice)}
$('voice').onchange=describePerformer;
const importDialog=$('importDialog');
$('importVoice').onclick=()=>{
  if(busy||recording||guideRecording)return toast('请先结束录音或等待当前任务完成。');
  $('importForm').reset();
  $('importNote').textContent='音色含有个人声音特征，请只导入本人或已获授权的模型。';
  importDialog.showModal();
};
$('importFile').onchange=()=>{
  const file=$('importFile').files[0];
  if(file)$('importName').value=file.name.replace(/\.safetensors$/i,'').replace(/^拾音-/,'').slice(0,36);
};
$('importForm').onsubmit=async e=>{
  e.preventDefault();
  const file=$('importFile').files[0],name=$('importName').value.trim();
  if(!file||!name||!/\.safetensors$/i.test(file.name)||file.size>180*1024*1024){
    $('importNote').textContent='请选择拾音音色文件（.safetensors，最多 180 MB）并填写名称。';return;
  }
  $('importSubmit').disabled=true;
  $('importNote').textContent='正在本机核对音色格式和参数…';
  try{
    const res=await fetch('/api/timbre',{method:'POST',headers:{'X-Studio':'local','X-Voice-Name':encodeURIComponent(name),'Content-Type':'application/octet-stream'},body:file});
    const result=await res.json();
    if(!res.ok)throw Error(result.detail||'无法导入，请检查文件。');
    await refresh(result.voice);
    importDialog.close();
    location.hash='studio';
    toast('已导入「'+name+'」，可以直接翻唱。');
  }catch(err){$('importNote').textContent=err.message}
  finally{$('importSubmit').disabled=false}
};
