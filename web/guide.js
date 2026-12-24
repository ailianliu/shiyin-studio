'use strict';
// These durations are flexible practice goals. Training has its own minimums.
const guideStages=[
  {key:'speech',title:'自然说话',goal:60,short:'可选 · 1–2 分钟',tip:'像跟家人聊天一样念'},
  {key:'melody',title:'舒适清唱',goal:360,short:'建议 6 分钟',tip:'先唱自己最熟的调'},
  {key:'variety',title:'变化清唱',goal:240,short:'建议 4 分钟',tip:'换几种自然的唱法'},
  {key:'review',title:'试听检查',short:'训练前核对'},
];
const clipKinds={free:'自由录音',speech:'自然说话',melody:'舒适清唱',variety:'变化清唱'};
const readings=[
  {title:'周末的早市',tip:'先试读第一段，听听有没有喷麦、底噪或回声。满意后读完这篇，停顿和语气都照平时来。',text:`今天早上，窗外的雨刚停。我推开窗，一阵凉风吹进来，楼下有人喊了一声：“热豆浆，油条，刚出锅的包子！”这下，我可睡不着了。

我拿上钥匙，穿过小区旁边那条窄巷子。菜市场刚开门，摊位上摆着一筐筐青菜，叶子上的水珠还在打转。卖水果的大姐问我：“今天的橘子特别甜，要不要尝一个？”

我剥了一瓣放进嘴里，先是酸，接着一股清甜的味道就出来了。我说：“给我称两斤吧。对了，那边的梨，脆不脆？”

回来的路上，太阳终于露脸了。桥边有个小朋友，正蹲着看水里的鱼。他忽然站起来，朝我招招手：“快看，金色的那条，又游回来了！”

等我走到家门口，才想起来，哎，说好了要买早点的，怎么光顾着挑水果了？看来，我还得再跑一趟。`},
  {title:'一盘旧磁带',tip:'换一段带问句和对话的样稿。轻松说，保留平常的口音，不用刻意模仿其他人的声音。',text:`收拾书架的时候，我在抽屉深处翻出一盘旧磁带。透明的塑料盒上贴着一张白纸，蓝色圆珠笔写着几个字，夏天，星期六，晚上八点。

这是谁录的呢？我找了半天，总算从柜子里搬出那台银灰色的收录机。按下去，咔嗒一声，先是一阵沙沙响，然后，居然传出了我自己的笑声。

那一年，几个朋友挤在客厅里，有人弹吉他，有人打拍子。唱到一半，窗外响起了自行车铃，我们全乱了套。谁也没停，就这么笑着把歌唱完了。

我把这段录音放给老朋友听。他听了几秒，突然问我：“你还记得下一句怎么唱吗？”我说：“当然记得！等一下，你先起个头。”

奇怪，那天下午穿了什么衣服，吃了什么菜，早忘光了。可旋律一响，我们两个，还是在同一个地方换了气。`}
];
// Original practice texts. Users can also paste their own words locally.
const songbook={
  river:{title:'河边的风 · 送别旋律',tip:'用熟悉的《送别》旋律，选一个舒适的起音。第一段轻一些，第二段把尾音唱稳。',text:`小河弯，白帆远，云影落窗前。
竹篱边上风铃响，燕子绕屋檐。

石桥东，水车边，谁把小船牵？
一路轻歌一路笑，回首又春天。`},
  market:{title:'小街早晨 · 自由旋律',tip:'选自己能轻松唱的旋律。第一遍唱得连贯，第二遍把每个字唱清楚。',text:`第一缕阳光落在小街上，
开门的声音叫醒了花香。
青石板上走过一双双脚，
一辆单车，叮铃叮铃响。

卖花的人问我往哪里走，
我说去河边看小船靠岸。
请替我留一束淡黄的花，
等我回来，带给我妈妈。`},
  boat:{title:'划船歌 · 两只老虎旋律',tip:'这段是新写的练习词。照《两只老虎》的旋律唱，熟悉的曲调换一批字，试试快慢变化。',text:`清晨起雾，清晨起雾，
小船摇，小船摇。
穿过弯弯河道，钻进青青芦苇，
过石桥，过石桥。

风吹麦浪，风吹麦浪，
满山黄，满山黄。
谁在村头吹笛，谁在桥边拍手，
好时光，好时光。

星星亮了，星星亮了，
月儿圆，月儿圆。
远处渔灯点点，近处波光闪闪，
靠岸边，靠岸边。`},
  own:{title:'自选歌曲 · 粘贴歌词',tip:'选你经常哼的几句主歌和副歌。只贴自己需要的歌词，录音时这里会切换成提词器。',text:''}
};
const cueLists={
  speech:readings,
  melody:['river','boat','market','own'].map(k=>songbook[k]),
  variety:['boat','market','river','own'].map(k=>songbook[k])
};
const cueIndex={speech:0,melody:0,variety:0};
let stage='speech', guideOpen=true, guideBank, cueFrame=0, guideRecording=false;
function selectedCue(){return cueLists[stage]?.[cueIndex[stage]]}
function captureKind(){return guideOpen&&stage!=='review'?stage:'free'}
function takeName(){
  if(focusActive())return focusSongs[focusIndex].title;
  const key=captureKind(), cue=selectedCue();
  if(key==='free')return '录音';
  return cue===songbook.own?clipKinds[key]:cue.title.split(' · ')[0];
}
function guideOptions(value){
  return Object.entries(clipKinds).map(([k,name])=>`<option value="${k}" ${(value||'free')===k?'selected':''}>${name}</option>`).join('');
}
function guideData(info,queue){
  const saved={speech:0,melody:0,variety:0,free:0},pending={...saved};
  for(const row of info?.samples||[])if(row.enabled)saved[row.guide_step||'free']+=row.usable;
  for(const s of queue)pending[s.step||'free']+=s.seconds||0;
  return {saved,pending,sung:saved.melody+saved.variety};
}
function guideProgress(){
  if(focusEnabled()&&guideOpen){focusUpdate();return}
  const {saved,pending,sung}=guideData(bank,samples);
  const checked=all('#listenChecks input:checked').length;
  $('guideTotal').textContent='已收录清唱 '+clock(sung)+' / 10:00';
  for(const [i,g] of guideStages.entries()){
    const tab=$('guideSteps').children[i];
    const seconds=saved[g.key]||0,goal=g.goal;
    const done=goal?seconds>=goal:checked===3;
    tab.classList.toggle('reached',done);
    tab.querySelector('b').textContent=done?'✓':i+1;
    tab.querySelector('small').textContent=goal?(seconds>0?clock(seconds)+' / '+clock(goal):g.short):checked+' / 3 项';
    tab.querySelector('.stepBar span').style.width=Math.min(100,goal?seconds/goal*100:checked/3*100)+'%';
  }
  const waiting=samples.length;
  $('guidePending').textContent=waiting?'待保存 '+waiting+' 段 · 约 '+clock(Object.values(pending).reduce((s,x)=>s+x,0))+'。保存并分析后更新进度。':
    saved.free?'另有 '+clock(saved.free)+' 自由录音，可在录音库里分类。':'按启用录音的筛选后时长计。各步均可跳过，建议分次录。';
  $('goSave').textContent=waiting?'试听与保存 ↓':'查看训练设置 ↓';
  const amount=bank?.trainable||0;
  $('reviewStatus').textContent=waiting?'还有 '+waiting+' 段录音待保存':amount<15?'再积累至少 '+Math.ceil(15-amount)+' 秒可训练录音':'已有 '+clock(amount)+' 可训练录音';
  $('reviewAdvice').textContent=waiting?'先试听本次录音，点「保存并分析」查看筛选结果。':saved.free&&sung<600?'自由录音也会参加训练。到录音库标记清唱，向导就能计算进度。':
    sung<600?'可再录约 '+Math.ceil((600-sung)/60)+' 分钟清唱，尽量换些歌词和唱法。10 分钟是练习建议，可按实际效果调整。':'清唱已达到建议时长。挑几段听听，把有杂音或混入伴奏的录音停用，再开始训练。';
  $('reviewListen').textContent=waiting?'去试听待保存录音 ↓':bank?'去录音库试听 ↓':'去录一段清唱 →';
  if(stage==='review')return;
  const remain=guideStages.find(x=>x.key===stage).goal-saved[stage];
  const pitchTip=bank?.report?.tips?.find(t=>t.startsWith('补录')||t.startsWith('多唱'));
  $('liveAdvice').textContent=remain<=0?'这一项已达到建议时长。可以继续下一步。':stage==='speech'?'说话可跳过。准备翻唱时，把更多时间留给清唱。':
    stage==='variety'&&pitchTip?pitchTip:
    stage==='melody'?'选 3–5 首，每段录 30–60 秒。唱完可换一首，分几次凑足 6 分钟。':'换首节奏不同的歌，试试较低的主歌、稍高的副歌和轻声长音。唱得舒服就好。';
}

function stopCue(){
  cancelAnimationFrame(cueFrame);cueFrame=0;
  $('cueAuto').textContent='自动滚动';
  $('cueAuto').setAttribute('aria-pressed','false');
}
function autoCue(){
  if(cueFrame)return stopCue();
  const el=$('cueWords'),end=el.scrollHeight-el.clientHeight;
  if(end<2)return toast('当前文字已全部显示，无需滚动。');
  if(el.scrollTop>=end-1)el.scrollTop=0;
  $('cueAuto').textContent='暂停滚动';
  $('cueAuto').setAttribute('aria-pressed','true');
  let height=el.scrollHeight, y=el.scrollTop;
  const duration=Math.max(15,el.textContent.replace(/\s/g,'').length/(stage==='speech'?3.5:1.7));
  const lead=y>0?0:Math.min(9,duration*el.clientHeight/height*.36);
  let prev=performance.now(),elapsed=-lead;
  const tick=now=>{
    if(now>prev){
      const step=Math.min(100,now-prev)*Number($('cueSpeed').value)/1000;
      elapsed+=step;
      if(elapsed>=0)y+=step*height/duration;
      el.scrollTop=y;prev=now;
    }
    if(y>=end||!el.clientHeight)return stopCue();
    cueFrame=requestAnimationFrame(tick);
  };
  cueFrame=requestAnimationFrame(tick);
}
function showCue(){
  stopCue();
  const cue=selectedCue();
  if(!cue)return;
  const editing=cue===songbook.own&&!guideRecording;
  $('cueWords').hidden=editing;
  $('cueOwn').hidden=!editing;
  $('cueAuto').disabled=$('cueSpeed').disabled=editing;
  $('cueWords').textContent=cue===songbook.own?$('cueOwn').value.trim()||'自由清唱，按你喜欢的调开始。':cue.text;
  $('cueWords').classList.toggle('singing',stage!=='speech');
  $('cueWords').scrollTop=0;
  $('stepAdvice').textContent=guideStages.find(x=>x.key===stage).tip;
  $('tuneAdvice').textContent=cue.tip;
}
function resetReview(){
  all('#listenChecks input').forEach(c=>c.checked=false);
}
function coachLock(){
  const locked=recording||guideRecording;
  all('#guideSteps button,#guideToggle,#stepNext,#guideText,#goSave').forEach(el=>el.disabled=locked||busy);
  lockFocus();
}
function syncMic(){
  const guided=captureKind()!=='free';
  $('backToCue').hidden=!guided;
  const slot=$(guided?'guidedMic':'freeMic'),drop=$('sampleDrop');
  if(drop.parentElement!==slot)slot.appendChild(drop);
  const holder=$(focusActive()?'focusTakes':'pendingPlace');
  if($('files').parentElement!==holder)holder.appendChild($('files'));
  if(!recording)$('sampleHelp').textContent=guided?'当前分类为「'+clipKinds[stage]+'」。关掉外放，离麦克风一掌远，开头和结尾各留半秒。':'可拖入多段录音，推荐 10–20 分钟无伴奏独唱';
}
function setStage(next){
  if(recording||guideRecording)return;
  stopCue();stage=next;
  focusLayout();
  const i=guideStages.findIndex(x=>x.key===stage);
  all('#guideSteps button').forEach((el,n)=>el.setAttribute('aria-pressed',String(i===n)));
  $('cuePane').hidden=stage==='review';
  $('reviewPane').hidden=stage!=='review';
  if(focusActive())showFocusSong();
  else if(stage!=='review'){
    $('guideText').replaceChildren(...cueLists[stage].map((c,n)=>new Option(
      (c===songbook.own?'':stage==='speech'?'样稿 · ':'歌词 · ')+c.title,n)));
    $('guideText').selectedIndex=cueIndex[stage];
    $('stepNext').textContent='下一步 · '+guideStages[i+1].title+' →';
    showCue();
  }
  syncMic();guideProgress();coachLock();
}
function setCoach(open){
  if(recording||guideRecording)return;
  guideOpen=open;$('guideBody').hidden=!open;
  $('guideToggle').setAttribute('aria-expanded',String(open));
  $('guideToggle').textContent=open?'收起向导':'展开向导';
  if(open)setStage(stage);
  else{stopCue();closeLyricsPage();syncMic();guideProgress()}
}
function resetCoach(){
  const id=bank?.id||'';
  if(id!==guideBank||focusVersion!==(bank?.current||'')){
    const creating=guideBank===''&&id&&samples.length;
    guideBank=id;
    resetFocus();
    if(focusEnabled()){
      resetReview();guideOpen=true;setCoach(true);return;
    }
    if(!creating){
      resetReview();
      const {saved}=guideData(bank,[]);
      stage=!bank?'speech':saved.melody<360?'melody':saved.variety<240?'variety':'review';
      setCoach(!bank?.current);
    }
  }
  guideProgress();
}
function micState(state){
  guideRecording=state;
  coachLock();
  if(state){
    all('#voices audio').forEach(el=>el.pause());
    if(focusActive()){
      if(lyricMode==='edit')showFocusText('mine');
      $('guidedMic').scrollIntoView({block:'nearest'});
    }else if(guideOpen&&stage!=='review'){
      if(selectedCue()===songbook.own)showCue();
      else if(!cueFrame)$('cueWords').scrollTop=0;
      $('guidedMic').scrollIntoView({block:'nearest'});
    }
  }else{
    stopCue();
    if(guideOpen&&!focusActive()&&selectedCue()===songbook.own)showCue();
    syncMic();
  }
}
function toTraining(){
  $('trainPanel').scrollIntoView({block:'start'});
  if(!bank&&!$('name').value.trim())$('name').focus({preventScroll:true});
}
function initCoach(){
  $('guideSteps').innerHTML=guideStages.map((g,i)=>`<button type="button" data-stage="${g.key}" aria-pressed="false"><b>${i+1}</b><span>${g.title}<small>${g.short}</small></span><span class="stepBar"><span></span></span></button>`).join('');
  all('#guideSteps button').forEach(b=>b.onclick=()=>setStage(b.dataset.stage));
  $('guideToggle').onclick=()=>setCoach(!guideOpen);
  $('stepNext').onclick=()=>setStage(guideStages[guideStages.findIndex(g=>g.key===stage)+1].key);
  $('guideText').onchange=e=>{cueIndex[stage]=e.target.selectedIndex;showCue()};
  $('largeCue').onclick=()=>{
    stopCue();
    $('largeCue').setAttribute('aria-pressed',String(document.querySelector('.promptPaper').classList.toggle('big')));
  };
  $('cueAuto').onclick=autoCue;
  for(const evt of ['wheel','touchstart','pointerdown','keydown'])$('cueWords').addEventListener(evt,stopCue,{passive:true});
  $('goSave').onclick=toTraining;
  $('goTrain').onclick=()=>{
    if(focusEnabled()){
      $('method').value='resume';$('epochs').value='15';trainingHelp();
    }
    toTraining();
  };
  $('backToCue').onclick=()=>$('coach').scrollIntoView({block:'start'});
  $('reviewListen').onclick=()=>{
    if(samples.length)return toTraining();
    if(!bank)return setStage('melody');
    showPanel('audio');$('bankAudio').scrollIntoView({block:'start'});
  };
  all('#listenChecks input').forEach(c=>c.onchange=guideProgress);
  window.addEventListener('hashchange',()=>{if(location.hash!=='#voices')stopCue()});
}
initCoach();
