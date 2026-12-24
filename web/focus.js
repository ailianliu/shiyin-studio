'use strict';
// Short, original exercises for offline practice. Music pages are never
// fetched until the singer requests one. No lyrics travel with recordings.
const focusSongs=[
  {id:'friends',title:'朋友',artist:'周华健',track:'1016793008',seconds:60,kind:'melody',
   part:'中低音热身 · 第一段主歌',plan:'分两段各唱 30 秒。先用平常说话的音量唱开头，再往后唱几句。不要模仿原唱的沙哑声。',
   words:'门口那棵老榕树，又多了一圈年轮\n小店还卖热豆浆，桌上放着旧报纸\n推开门，你笑着招手\n坐下慢慢聊，茶还热着'},
  {id:'deskmate',title:'同桌的你',artist:'老狼 · 风行版',track:'1292642010',seconds:60,kind:'melody',
   part:'自然咬字 · 开头两段',plan:'每段约 30 秒，像讲故事。第二段稍微唱亮些，留住自己的口音和换气习惯。',
   words:'那条绕过操场的小路\n雨一停就闻见青草香\n我把没寄出的明信片\n夹在一本旧书的中央'},
  {id:'kiss',title:'吻别',artist:'张学友',track:'1011807001',seconds:100,kind:'variety',
   part:'中高音 · 过渡到副歌',plan:'先唱进副歌前的几句和第一遍副歌，再录另一段。每段约 50 秒。起调稍低，唱到最高的一句也能放松。',
   words:'电车驶过老街的拐角\n湿漉漉的灯光在闪耀\n让这阵风把窗帘吹高\n让我听见，远处的海潮'},
  {id:'heroes',title:'真心英雄',artist:'周华健、李宗盛等',track:'1016937027',seconds:100,kind:'variety',
   part:'中高音 · 把合唱改成独唱',plan:'副歌和前面的过渡各录约 50 秒。第一段轻松唱，第二段稍有力度。只录你一个人的声音。',
   words:'从山脚到山顶，一路天色渐明\n听见身边的人，笑着喊我的名\n把手伸向风里，迎接崭新的早晨\n慢慢走，也能看见远方'},
  {id:'childhood',title:'童年',artist:'张艾嘉演唱版 · 罗大佑词曲',track:'1017612003',seconds:100,kind:'variety',
   part:'中高音 · 快字和长尾音',plan:'前两节各录约 50 秒。字多的地方唱清楚，每节最后一个字自然拉长。一句气不够就停下来换气。',
   words:'风筝飞过屋檐，影子跳上了窗台\n小猫踩着碎步，跟在纸飞机后面\n口袋里的弹珠叮叮当当响\n夏天的午后，时间好长'},
  {id:'ocean',title:'海阔天空',artist:'Beyond · 粤语',track:'1213494001',seconds:90,kind:'variety',
   part:'力度变化 · 主歌接副歌',plan:'各录 45 秒。先平稳叙述，再把声音唱开。唱高时觉得紧就降调。粤语不熟可直接唱练习词。',
   words:'站在清晨的码头，听见汽笛长鸣\n浪花打湿了衣袖，太阳照亮了眼睛\n把积在胸口的话，唱给远处的人听\n一声一声，越过山岭'},
  {id:'sailor',title:'水手',artist:'郑智化 · 2022 版',track:'6612135001',seconds:90,kind:'variety',
   part:'力度变化 · 有重音的副歌',plan:'主歌和副歌各唱 45 秒。把重音落在关键词上，其他字轻一点。保持麦克风距离，别用喊声。',
   words:'粗糙的掌心，握住一根长长的绳\n清脆的铃声，叫醒一座小小的城\n一步踩稳，一步向前\n抬起头来，天已放晴'},
  {id:'moon',title:'月亮代表我的心',artist:'邓丽君',url:'https://www.joox.com/my-zh_cn/single/dgbRXXIi2%2B3JzvbbyfGbdA%3D%3D',seconds:60,kind:'variety',
   part:'轻声 · 开头和延长音',plan:'每段 30 秒。先用轻柔但有声音的唱法，第二段让尾音慢慢收住。避免整段都用耳语。',
   words:'夜色安静，院子里花香很轻\n窗前一盏灯，陪我读完你的信\n让思念缓缓落下\n停在手心，暖到天明'},
  {id:'soft',title:'心太软',artist:'任贤齐',track:'1017365001',seconds:60,kind:'variety',
   part:'抒情 · 一轻一重的两句',plan:'开头的副歌和后面一段主歌，各录 30 秒。用平常的声线唱出轻重，尾音保留一点自然气息。',
   words:'收起雨伞，站在熟悉的车站\n等一班慢车，送我回到小巷\n有些话说得太慢\n有些事，想起来依然很暖'},
  {id:'vowels',title:'长音与换声',artist:'元音练习',seconds:120,kind:'variety',
   part:'长音与换声 · 三段各约 40 秒',plan:'想补假声，可按下方三段练习，长音每次唱 2–4 秒，正常换气。换声不舒服就用真声轻唱或跳过。',
   words:'① 轻假声长音（可选）\n用「呜——」「咿——」各唱几次，选轻松、清晰的音，不用冲高。\n\n② 真声 → 假声 → 真声\n用一个「呜——」从舒服的真声慢慢滑高，轻轻转成假声，再滑回来。可以停下来换气。\n\n③ 把换声带进歌词\n选一句熟悉的短句。先用舒服的真声唱一遍，再试着把句尾换成假声，最后唱一句自然回到真声的。'}
];
const focusTotal=focusSongs.reduce((n,x)=>n+x.seconds,0);
let focusVersion='',focusOn=false,focusIndex=0,lyricMode='practice';
function focusAvailable(){
  return !!bank?.current&&!bank.versions.some(v=>v.id===bank.current&&v.distorted);
}
function focusEnabled(){return focusOn&&focusAvailable()}
function focusActive(){return focusEnabled()&&guideOpen&&stage!=='review'}
function taskKey(song){return 'focus1-'+focusVersion+'-'+song.id}
function focusTask(){return focusActive()?taskKey(focusSongs[focusIndex]):''}
function focusLabel(s){
  const song=s.task&&focusSongs.find(x=>taskKey(x)===s.task);
  return song&&!s.file.name.startsWith(song.title)?song.title+' · ':'';
}
function focusRows(song){
  return (bank?.samples||[]).filter(s=>s.enabled&&s.guide_task===taskKey(song)&&
    (s.guide_step==='melody'||s.guide_step==='variety'));
}
// Allow for silences trimmed at import. A singer can always move on earlier.
function reached(i,seconds){return seconds>=focusSongs[i].seconds*.8}
function focusProgress(){
  const saved=focusSongs.map(song=>focusRows(song).reduce((n,s)=>n+s.usable,0));
  return {saved,total:saved.reduce((a,b)=>a+b,0),done:saved.filter((n,i)=>reached(i,n)).length};
}
function focusKey(){return 'studio.focus1.'+bank.id+'.'+focusVersion}
function focusRead(key){try{return localStorage.getItem(key)}catch{return null}}
function focusWrite(key,text){
  try{localStorage.setItem(key,text);return true}catch{return false}
}
function resetFocus(){
  closeLyricsPage();
  focusVersion=bank?.current||'';
  focusOn=focusAvailable();
  $('coachModes').hidden=!focusOn;
  if(!focusOn){focusLayout();return}
  const id=focusRead(focusKey()),p=focusProgress();
  const first=p.saved.findIndex((n,i)=>!reached(i,n));
  const previous=focusSongs.findIndex(song=>song.id===id);
  focusIndex=previous>=0?previous:Math.max(0,first);
  stage=first<0?'review':focusSongs[focusIndex].kind;
}
function useFocus(enable){
  if(busy||recording||guideRecording)return;
  focusOn=enable&&focusAvailable();
  if(focusOn){
    stage=focusSongs[focusIndex].kind;
  }else{
    const {saved}=guideData(bank,[]);
    stage=saved.melody<360?'melody':saved.variety<240?'variety':'review';
  }
  setCoach(true);
}
function focusLayout(){
  closeLyricsPage();
  const plan=focusEnabled(),active=focusActive();
  $('guideSteps').hidden=plan;
  $('focusPlan').hidden=!plan;
  $('focusMode').classList.toggle('sel',plan);
  $('basicMode').classList.toggle('sel',!plan);
  $('focusMode').setAttribute('aria-pressed',String(plan));
  $('basicMode').setAttribute('aria-pressed',String(!plan));
  for(const id of ['focusTitle','focusNav','focusTakes','focusSaved','lyricNote'])$(id).hidden=!active;
  $('focusSummary').hidden=!plan;
  $('stepNext').hidden=$('guideText').hidden=$('guidePending').parentElement.hidden=active;
  $('lyricEditor').hidden=true;
  $('largeCue').parentElement.hidden=false;
  $('goTrain').textContent=plan?'查看续训设置 · 15 轮 ↓':'查看训练设置 ↓';
  $('reviewListen').textContent=samples.length?'试听待保存录音 ↓':'去录音库试听 ↓';
}
function focusSelect(index){
  if(busy||recording||guideRecording||!focusEnabled()||index<0||index>focusSongs.length)return;
  all('#voices audio').forEach(el=>el.pause());
  if(index===focusSongs.length){setStage('review');return}
  focusIndex=index;
  focusWrite(focusKey(),focusSongs[index].id);
  setStage(focusSongs[index].kind);
}
function showFocusSong(){
  const x=focusSongs[focusIndex];
  $('focusName').textContent=(focusIndex+1)+' / '+focusSongs.length+'　'+x.title;
  $('focusGoal').textContent=x.artist+' · 约 '+clock(x.seconds);
  $('stepAdvice').textContent=x.part;
  $('tuneAdvice').textContent=x.plan;
  $('cueOwn').hidden=true;
  $('originalLyrics').hidden=!(x.track||x.url);
  $('originalLyrics').textContent=x.track?'查看原词 · 联网':'打开原词 ↗';
  $('practiceWords').textContent=x.id==='vowels'?'元音练习':'练习词';
  showFocusText(myWords()?'mine':x.track&&$('followLyrics').checked?'original':'practice');
  showSavedFocus();
}
function showSavedFocus(){
  const x=focusSongs[focusIndex];
  const box=$('focusSaved');
  box.replaceChildren();
  const rows=focusRows(x);
  if(rows.length){
    const audio=document.createElement('audio');
    audio.controls=true;audio.preload='none';
    audio.src=listenUrl('clean',rows.at(-1).id);
    audio.setAttribute('aria-label','最近保存的'+x.title);
    box.append('最近保存的片段',audio);
  }
}
function lockFocus(){
  const lock=busy||guideRecording||recording;
  all('#coachModes button,#focusPlan button,#focusTitle button,#focusNav button,#lyricEditor button,#focusTakes button,#focusTakes select').forEach(btn=>btn.disabled=lock);
  $('focusPrev').disabled=lock||focusIndex===0;
  if(!busy)$('add').disabled=!!(recording||guideRecording);
}
function focusUpdate(){
  const p=focusProgress(),next=bank.version_count+1;
  $('guideTotal').textContent='本轮 '+p.done+' / 10 项 · 已收录 '+clock(p.total);
  $('focusHeading').textContent='V'+bank.number+' → V'+next+'　补录约 '+Math.round(focusTotal/60)+' 分钟';
  $('focusHint').textContent='这轮不用再念稿。先热身，再多唱几句稍高的副歌。戴耳机，离麦克风一掌远。每段 30–60 秒，调低一点也可以。';
  const pitch=bank.focus_pitch;
  $('focusPitch').hidden=!pitch?.voiced;
  if(pitch?.voiced)$('focusPitch').textContent='本轮有效发声 '+clock(pitch.voiced)+'，其中 G3 及以上 '+clock(pitch.upper)+'。按自己舒服的调唱，不必追求高音。';
  const targets=Array.from($('focusSongs').children);
  targets.forEach((btn,i)=>{
    const done=reached(i,p.saved[i]),pending=samples.some(s=>s.task===taskKey(focusSongs[i]));
    btn.classList.toggle('reached',done);
    btn.setAttribute('aria-pressed',String(focusActive()&&focusIndex===i));
    btn.querySelector('b').textContent=done?'✓':i+1;
    btn.querySelector('small').textContent=pending?'待保存':clock(p.saved[i])+' / '+clock(focusSongs[i].seconds);
  });
  if(stage==='review'){
    const missed=focusSongs.filter((s,i)=>!reached(i,p.saved[i])).map(s=>s.title);
    $('reviewStatus').textContent='本轮 '+p.done+' / 10 项 · 已收录 '+clock(p.total);
    $('reviewAdvice').textContent=samples.length?'先保存或移除待保存录音。':
      '从 V'+bank.number+' 继续 15 轮，完成后保存为 V'+next+'。在「版本与对比」回听同一句，再试听翻唱的「新歌声」。不满意可切回 V'+bank.number+'。';
    $('focusSummary').textContent=missed.length?'可继续补录 '+missed.join('、')+'。点上方曲名回到对应步骤。':'本轮已达建议量，训练前再检查一遍录音。';
    $('reviewListen').textContent=samples.length?'试听待保存录音 ↓':'去录音库试听 ↓';
    return;
  }
  const x=focusSongs[focusIndex],seconds=p.saved[focusIndex],left=Math.max(0,x.seconds-seconds);
  const waiting=samples.filter(s=>s.task===focusTask()).length;
  $('liveAdvice').textContent='已收录 '+clock(seconds)+' / '+clock(x.seconds)+'。'+
    (reached(focusIndex,seconds)?'已达到建议量，可继续下一项。':'还可录约 '+Math.ceil(left)+' 秒，分几段保存即可。');
  $('focusSave').hidden=!samples.length;
  $('focusSave').textContent='保存并分析 · '+samples.length+' 段';
  $('focusNext').textContent=focusIndex===9?'检查与续训 →':focusIndex===8?'长音练习 →':'下一首 →';
  $('focusStatus').textContent=samples.length?
    '本首待保存 '+waiting+' 段。回听满意再保存，按钮会提交所有待保存录音。':
    '按筛选后时长计，达到建议的 80% 自动进入下一项。可跳过。';
  lockFocus();
}
function focusSaved(task){
  const pending=samples.length;
  const p=focusProgress(),idx=focusIndex;
  if(!pending&&focusTask()===task&&reached(idx,p.saved[idx])){
    const n=focusSongs.findIndex((x,i)=>i>idx&&!reached(i,p.saved[i]));
    focusSelect(n<0?focusSongs.length:n);
  }else{
    showSavedFocus();focusUpdate();
  }
  const skip=bank.last_import.skipped?.[0];
  toast(skip?'有录音未入库，已保留供回听。'+skip.reason:'已保存「'+focusSongs[idx].title+'」· 本首累计 '+clock(p.saved[idx]),5000);
  $('focusPlan').scrollIntoView({block:'start'});
}

// Only user-supplied lyrics are kept, one local entry per bank and song.
const sessionLyrics=new Map();
function lyricKey(){return 'studio.words.'+bank.id+'.'+focusSongs[focusIndex].id}
function myWords(){return sessionLyrics.get(lyricKey())??focusRead(lyricKey())??''}
function focusText(raw){
  return raw.replace(/^\uFEFF/,'').replace(/\r\n?/g,'\n')
    .replace(/^\s*\[(?:ar|ti|al|by|au|re|ve|length|offset|tool|kana):[^\]]*\][ \t]*$/gim,'')
    .replace(/\[\d{1,3}:\d{1,2}(?:[.:]\d+)?\]|<\d{1,3}:\d{1,2}(?:[.:]\d+)?>/g,'')
    .replace(/\n{3,}/g,'\n\n').trim();
}
function closeLyricsPage(){
  $('lyricPage').replaceChildren();
  $('lyricPage').hidden=true;
}
function originalLink(url,text){
  const link=document.createElement('a');
  link.href=url;link.rel='noopener noreferrer';link.target='_blank';link.textContent=text;
  return link;
}
function showFocusText(mode){
  stopCue();closeLyricsPage();
  const song=focusSongs[focusIndex],mine=myWords(),note=$('lyricNote');
  if(mode==='mine'&&!mine)mode='practice';
  lyricMode=mode;
  const editing=mode==='edit',online=mode==='original';
  $('pageFollow').hidden=!online&&!$('followLyrics').checked;
  $('lyricEditor').hidden=!editing;
  $('cueWords').hidden=editing||online;
  $('largeCue').parentElement.hidden=editing||online;
  $('cueAuto').disabled=$('cueSpeed').disabled=false;
  $('myLyrics').textContent=mine?(mode==='mine'?'编辑歌词':'我的歌词'):'粘贴歌词';
  $('originalLyrics').setAttribute('aria-pressed',String(online));
  $('practiceWords').setAttribute('aria-pressed',String(mode==='practice'));
  $('myLyrics').setAttribute('aria-pressed',String(mode==='mine'||editing));
  if(editing){
    note.textContent='每首单独保存。保存空白可清除这一首的本地歌词。';
    $('focusOwn').value=mine;
    $('focusOwn').focus();
    return;
  }
  if(online){
    const url='https://music-tw.line.me/track/'+song.track;
    note.replaceChildren('在页面下方点「全曲歌詞」。打不开时可',originalLink(url,'另开歌词页 ↗'));
    const frame=document.createElement('iframe');
    frame.title=song.title+' · LINE MUSIC 歌词页';
    frame.referrerPolicy='no-referrer';
    frame.setAttribute('sandbox','allow-scripts allow-same-origin');
    frame.setAttribute('allow',"microphone 'none'; camera 'none'; autoplay 'none'; geolocation 'none'");
    frame.setAttribute('credentialless','');
    frame.src=url+'#:~:text='+encodeURIComponent('歌詞');
    $('lyricPage').appendChild(frame);
    $('lyricPage').hidden=false;
    return;
  }
  note.textContent=mode==='mine'?'我的歌词 · 仅限本机提词':song.id==='vowels'?'照着下面三组唱，不需要伴奏':
    '下方是原创练习词。按喜欢的旋律唱，或点「'+(song.track?'查看原词':'打开原词')+'」看歌曲原词。';
  $('cueWords').classList.add('singing');
  $('cueWords').textContent=mode==='mine'?mine:song.words;
  $('cueWords').scrollTop=0;
}
function commitLyrics(){
  const text=focusText($('focusOwn').value);
  if(!text&&myWords()&&!confirm('清除这一首保存在本机的歌词？'))return;
  sessionLyrics.set(lyricKey(),text);
  const saved=focusWrite(lyricKey(),text);
  showFocusText(text?'mine':'practice');
  if(!saved)toast('当前浏览器无法保存歌词，关闭页面前请自行备份。',6000);
}
async function loadLyrics(file){
  if(!file||!focusActive())return;
  const key=lyricKey();
  if(!/\.(?:lrc|txt)$/i.test(file.name)||file.size>256*1024)return toast('请选小于 256 KB 的 LRC 或 TXT 文件。');
  try{
    const buf=await file.arrayBuffer();
    let raw;
    try{raw=new TextDecoder('utf-8',{fatal:true}).decode(buf)}
    catch{raw=new TextDecoder('gb18030',{fatal:true}).decode(buf)}
    const content=focusText(raw);
    if(!focusActive()||key!==lyricKey()||recording||guideRecording||busy)return;
    if(!content||content.length>15000||content.includes('\0'))throw Error();
    showFocusText('edit');
    $('focusOwn').value=content;
    $('lyricNote').textContent='已整理歌词。检查后点「保存并提词」。';
  }catch{toast('请检查歌词文件，或手动粘贴不超过 15000 字的文本。')}
}
function initFocus(){
  const buttons=focusSongs.map((x,i)=>{
    const button=document.createElement('button');
    button.type='button';
    button.innerHTML='<b></b><span>'+x.title+'<small></small></span>';
    button.onclick=()=>focusSelect(i);
    return button;
  });
  $('focusSongs').replaceChildren(...buttons);
  $('focusMode').onclick=()=>useFocus(true);
  $('basicMode').onclick=()=>useFocus(false);
  $('focusReview').onclick=()=>focusSelect(focusSongs.length);
  $('focusPrev').onclick=()=>focusSelect(focusIndex-1);
  $('focusNext').onclick=()=>focusSelect(focusIndex+1);
  $('focusSave').onclick=()=>start('ingest');
  $('originalLyrics').onclick=()=>{
    const song=focusSongs[focusIndex];
    if(song.url){window.open(song.url,'_blank','noopener,noreferrer');return}
    if(song.track)showFocusText('original');
  };
  $('practiceWords').onclick=()=>showFocusText('practice');
  $('myLyrics').onclick=()=>showFocusText(myWords()&&lyricMode!=='mine'?'mine':'edit');
  $('saveLyrics').onclick=commitLyrics;
  $('cancelLyrics').onclick=()=>showFocusText('mine');
  $('importLyrics').onclick=()=>$('lyricsFile').click();
  $('lyricsFile').onchange=e=>{loadLyrics(e.target.files[0]);e.target.value=''};
  window.addEventListener('hashchange',()=>{
    if(!['#voices','#voices/plan'].includes(location.hash)&&lyricMode==='original'&&focusActive())showFocusText('mine');
  });
}
initFocus();
