// Run with Node 22+ from any directory. No browser, microphone or real voice bank.
'use strict';
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {test} = require('node:test');
const vm = require('node:vm');

const read = name => readFileSync(join(__dirname, '..', 'web', name), 'utf8');
const html = read('index.html');
const current = 'a'.repeat(32), previous = 'b'.repeat(32);
const task = (song, version=current) => 'focus1-' + version + '-' + song;
const take = (song, usable, version=current) => ({
  id:'d'.repeat(32), name:'相同文件名.wav', created:1, guide_step:'melody',
  guide_task:task(song,version), enabled:true, issues:[], duration:usable+2, usable
});
const bankInfo = () => ({
  id:'c'.repeat(32), name:'测试', schema:2, current, number:3, version_count:3, epochs:30,
  versions:[{id:current,number:3},{id:previous,number:2}], reference:{}, trainable:900,
  samples:[], last_import:{}, count:0, new_count:0, enabled:0
});

// The scripts need a small subset of the DOM. Source element IDs, slider defaults
// and initial selections from the actual HTML so missing controls fail the tests.
function fakeDocument() {
  const controls = new Map(), extra = new Map();
  function element(id='', attrs='') {
    const classes = new Set((attrs.match(/class="([^"]+)"/)?.[1] || '').split(' '));
    const val = attrs.match(/value="([^"]*)"/)?.[1] || '';
    return {
      id, value:val, defaultValue:val, textContent:'', children:[], options:[{}],
      hidden:/\bhidden\b/.test(attrs), checked:/\bchecked\b/.test(attrs), dataset:{},
      parentElement:{}, style:{setProperty(){}}, scrollTop:0,
      classList:{
        contains:key=>classes.has(key), add:key=>classes.add(key), remove:key=>classes.delete(key),
        toggle(key,on=!classes.has(key)){if(on)classes.add(key);else classes.delete(key);return on}
      },
      get selectedOptions(){return this.children.filter(item=>item.value===this.value)},
      set innerHTML(markup){
        this.markup = markup;
        this.children = Array.from(markup.matchAll(/<button\b([^>]*)>/g), ([,props])=>{
          const button = element('',props);
          button.parentNode = this;
          for(const [,key,v] of props.matchAll(/data-(\w+)="([^"]*)"/g))button.dataset[key] = v;
          return button;
        });
      },
      get innerHTML(){return this.markup || ''},
      replaceChildren(...nodes){this.children=nodes;this.value=nodes[0]?.value || ''},
      add(child){this.children.push(child)}, append(...children){this.children.push(...children)},
      appendChild(child){child.parentElement=this;this.children.push(child);return child},
      setAttribute(k,v){this[k]=String(v)}, getAttribute(k){return this[k]??null},
      querySelector:find, addEventListener(){}, scrollIntoView(){}, focus(){},
      removeAttribute(k){delete this[k]}, showModal(){this.open=true}, close(){this.open=false},
      pause(){this.paused=true}, load(){}, before(){},
      click(){if(!this.disabled)return this.onclick?.({target:this})}
    };
  }
  for(const [attrs,id] of html.matchAll(/<\w+\b[^>]*?\sid="([^"]+)"[^>]*>/g)){
    controls.set(id,element(id,attrs));
  }
  for(const [,id,content] of html.matchAll(/<div class="segments" id="(\w+)"[^>]*>([\s\S]*?)<\/div>/g)){
    controls.get(id).innerHTML = content;
  }
  function findAll(selector){
    if(selector.includes(','))return selector.split(',').flatMap(s=>findAll(s.trim()));
    if(selector==='.segments button[data-val]')return [...controls.values()]
      .filter(el=>el.classList.contains('segments')).flatMap(el=>el.children.filter(b=>b.dataset.val));
    if(selector==='.file button')return controls.get('files').children;
    if(controls.has(selector.slice(1))&&selector.startsWith('#'))return [controls.get(selector.slice(1))];
    const group = selector.match(/^#(\w+) (button|\.sel)$/);
    if(!group)return [];
    const children = controls.get(group[1]).children;
    return group[2]==='button'?children:children.filter(x=>x.classList.contains('sel'));
  }
  function find(selector){
    if(!extra.has(selector))extra.set(selector,element());
    return findAll(selector)[0] || extra.get(selector);
  }
  return {getElementById:id=>controls.get(id),createElement:()=>element(),
          querySelector:find,querySelectorAll:findAll};
}

async function setup(info=bankInfo(), storage=new Map(), state={}) {
  const requests = [];
  const document = fakeDocument();
  const noop = ()=>{};
  const context = vm.createContext({
    document, location:{hash:'#voices'}, navigator:{}, console, URL, Blob, File, FormData, AbortController,
    Option:class { constructor(text,value){Object.assign(this,{text,value})} },
    Audio:class {}, TextDecoder, Date, performance, confirm:()=>true,
    setTimeout:noop, clearTimeout:noop, setInterval:noop, clearInterval:noop,
    requestAnimationFrame:noop, cancelAnimationFrame:noop,
    window:{addEventListener:noop,scrollTo:noop},
    localStorage:{getItem:k=>storage.get(k)??null,setItem:(k,v)=>storage.set(k,String(v)),
                  removeItem:k=>storage.delete(k)},
    fetch:async (path,opts)=>{
      requests.push({path,opts});
      if(path==='/api/state')return {ok:true,json:()=>({voices:info?[info]:[],projects:[],device:'CPU',...state})};
      if(path==='/api/voices/'+info?.id)return {ok:true,json:()=>structuredClone(info)};
      // Stop after the submitted form. A test supplies the completed job explicitly.
      return {ok:false,json:()=>({detail:'test response'})};
    }
  });
  const run = code=>vm.runInContext(code,context);
  for(const [,name] of html.matchAll(/<script defer src="\/static\/(\w+\.js)"/g)){
    vm.runInContext(read(name),context,{filename:name});
  }
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(document.getElementById('toast').textContent,'','startup error');
  assert.equal(run('bank?.id'),info?.id);
  return {run,requests,control:document.getElementById};
}

const submitted = requests=>requests.filter(r=>r.path==='/api/start').map(r=>JSON.parse(r.opts.body.get('settings')));
const duetSetup = (projects=[])=>setup(bankInfo(),new Map(),{duet:{ready:true},projects});

test('older services omit the high/low tone setting and show how to enable it',async()=>{
  const {control,run,requests}=await setup();
  assert.equal(control('rangeTone').disabled,true);
  assert.match(control('rangeToneTip').textContent,/保存录音.*重启拾音/);
  assert.equal(control('rangeToneLevel').hidden,true);
  run("loadFile(new File(['audio'],'test.wav'));restoreRefine({preset:'studio',range_tone:75})");
  await control('cover').click();
  assert.ok(!('range_tone' in submitted(requests)[0].refine));
});

test('high/low tone follows the checkbox, advanced slider, personal defaults and off switch',async()=>{
  const info=bankInfo();
  const rec={blend:.65,reverb:10,vocal_db:1,music_db:0,beauty:'clear',beauty_amount:35,
    refine:{preset:'studio',tune:54,stability:59,vibrato:99,level:55,breath:27,tone:54,repair:true}};
  info.personal={recommended:rec};
  const {control,run,requests}=await setup(info,new Map(),{range_tone:true});
  const toggle=control('rangeTone'),slider=control('refine_range_tone');
  assert.equal(control('personalState').textContent,'自动推荐');
  assert.equal(toggle.checked,false);
  assert.equal(toggle.disabled,false);
  toggle.checked=true;toggle.onchange();
  assert.equal(+slider.value,75);
  assert.ok(!control('savePersonal').hidden);
  run("loadFile(new File(['audio'],'test.wav'))");
  await control('cover').click();
  assert.deepEqual(submitted(requests)[0].refine,{...rec.refine,range_tone:75});
  slider.value='45';slider.oninput();
  await control('savePersonal').click();
  const saved=JSON.parse(requests.find(r=>r.path.endsWith('/personal')).opts.body);
  assert.equal(saved.settings.refine.range_tone,45);
  control('useRecommended').click();
  assert.equal(toggle.checked,false);
  assert.equal(control('personalState').textContent,'自动推荐');
  run('performer().personal.custom='+JSON.stringify(saved.settings)+';applyPersonal()');
  assert.equal(+slider.value,45);
  assert.equal(toggle.checked,true);
  assert.equal(control('personalState').textContent,'我的默认');
  slider.value='0';slider.oninput();
  assert.equal(toggle.checked,false);
  slider.value='60';slider.oninput();
  assert.equal(toggle.checked,true);
  control('refine').children[0].click();
  assert.equal(control('rangeToneRow').hidden,true);
  assert.equal(run('refineSettings().range_tone'),0);
  control('refine').children[2].click();
  assert.equal(toggle.checked,false);
  toggle.checked=true;toggle.onchange();
  assert.equal(control('refineReset').disabled,false);
  control('refineReset').click();
  assert.equal(run('refineSettings().range_tone'),0);
});

test('melody repair replay seeks on the current track and resets on version change',async()=>{
  const {run,control}=await setup();
  run("showRefineStats({melody_repairs:[.32,67.03]})");
  const panel=control('refineStats'),audio=control('audio');
  assert.equal(panel.hidden,false);
  const buttons=panel.children[0].children.filter(c=>c.type==='button');
  assert.equal(buttons.length,2);
  assert.equal(buttons[1].textContent,'1:07.03');
  audio.duration=92;
  let plays=0;
  audio.play=async()=>{plays++};
  buttons[1].click();
  assert.equal(audio.currentTime,65.03);
  buttons[0].click();
  assert.equal(audio.currentTime,0);
  assert.equal(plays,2);
  run('showRefineStats({})');
  assert.equal(panel.children.length,0);
  assert.equal(panel.hidden,true);
});

test('high/low tone is restored per mix and passed to audition and remix',async()=>{
  const old={id:previous,take:previous,name:'旧版',voice:bankInfo().id,format:'wav',file:'mix-old.wav',
    refined:'refined.wav',refine:{preset:'studio'}};
  const edit={...old,id:current,file:'mix-new.wav',refine:{preset:'studio',range_tone:68},
    refine_report:{high_seconds:18.2,low_seconds:22.6}};
  const projects=[{id:current,name:'测试',versions:[edit,old]}];
  const {run,control,requests}=await setup(bankInfo(),new Map(),{range_tone:true,projects});
  run("openProject('"+current+"')");
  assert.equal(control('rangeTone').checked,true);
  assert.match(control('version').title,/高低音润色 68%/);
  assert.match(control('refineStats').textContent,/高音 18.2 秒.*低音 22.6 秒/);
  await control('refineCompare').click();
  const preview=JSON.parse(requests.find(r=>r.path==='/api/audition').opts.body);
  assert.equal(preview.refine.range_tone,68);
  await control('remix').click();
  assert.equal(submitted(requests)[0].refine.range_tone,68);
  control('version').value=previous;
  control('version').onchange();
  assert.equal(control('rangeTone').checked,false);
  assert.equal(+control('refine_range_tone').value,0);
  assert.doesNotMatch(control('version').title,/高低音润色/);
});

test('old services and vocal-octave covers never submit whole-song pitch settings',async()=>{
  for(const key_shift of [undefined,true]){
    const {run,control,requests}=await setup(bankInfo(),new Map(),{key_shift});
    const [off,auto,manual]=control('keyMode').children;
    assert.equal(auto.disabled,!key_shift);
    assert.equal(manual.disabled,!key_shift);
    assert.equal(off['aria-pressed'],'true');
    assert.equal(control('octaveRow').hidden,false);
    run("loadFile(new File(['audio'],'a.wav'))");
    for(const button of control('octave').children){
      button.click();
      await control('cover').click();
      const settings=submitted(requests).at(-1);
      assert.equal(settings.octave,+button.dataset.val);
      assert.ok(!('key_mode' in settings||'semitones' in settings));
    }
  }
});

test('whole-song pitch replaces vocal octave, survives splitting and resets for a different song',async()=>{
  const projects=[{id:current,name:'测试',versions:[]}];
  const {run,control,requests}=await setup(bankInfo(),new Map(),{key_shift:true,projects});
  const [off,auto,manual]=control('keyMode').children;
  control('octave').children[0].click();
  auto.click();
  run("loadFile(new File(['audio'],'a.wav'))");
  assert.equal(control('octaveRow').hidden,true);
  assert.match(control('keyTip').textContent,/音域.*伴奏.*速度不变/);
  await control('split').click();
  run("openProject('"+current+"',undefined,true)");
  await control('cover').click();
  manual.click();
  const slider=control('semitones');
  assert.equal(control('keyAdjust').hidden,false);
  slider.value='3';slider.oninput();
  assert.equal(control('keyValue').textContent,'升 3 个半音');
  await control('cover').click();
  const [split,automatic,adjusted]=submitted(requests);
  assert.ok(!('key_mode' in split||'semitones' in split));
  assert.deepEqual([automatic.key_mode,automatic.semitones,automatic.octave],['auto',0,0]);
  assert.deepEqual([adjusted.key_mode,adjusted.semitones,adjusted.octave],['manual',3,0]);
  control('change').click();
  assert.equal(off['aria-pressed'],'true');
  assert.equal(+slider.value,0);
  assert.equal(run("value('octave')"),'0');
});

test('automatic duet result is editable and both shifted stems use the saved take on remix',async()=>{
  const base={voice:bankInfo().id,format:'wav',refine:{preset:'studio'},key_mode:'auto'};
  const edit={...base,id:'d'.repeat(32),take:current,duet:'male',file:'mix.wav',semitones:-7};
  const zero={...base,id:previous,take:previous,file:'old.wav',semitones:0};
  const projects=[{id:current,name:'测试',versions:[edit,zero]}];
  const {run,control,requests}=await setup(bankInfo(),new Map(),{key_shift:true,duet:{ready:true},projects});
  run("openProject('"+current+"')");
  assert.match(control('version').title,/自动选调 · 降 7 个半音/);
  assert.match(control('projects').innerHTML,/自动选调 · 降 7 个半音/);
  assert.match(control('keyTip').textContent,/降 7 个半音.*女声和伴奏/);
  const trackFile=label=>run("tracks.find(t=>t.label==='"+label+"')?.file");
  assert.equal(trackFile('原伴奏'),'music.wav');
  assert.equal(trackFile('原女声'),'female-'+current+'.wav');
  assert.equal(trackFile('变调伴奏'),'music-'+current+'.wav');
  assert.equal(trackFile('变调女声'),'partner-'+current+'.wav');
  control('keyMode').children[2].click();
  const slider=control('semitones');
  assert.equal(+slider.value,-7);
  slider.value='-6';slider.oninput();
  assert.match(control('hint').textContent,/生成翻唱.*重混/);
  await control('refineCompare').click();
  assert.match(control('auditionMode').children[0].textContent,/变调女声和伴奏/);
  const preview=JSON.parse(requests.find(r=>r.path==='/api/audition').opts.body);
  await control('remix').click();
  await control('cover').click();
  const [mix,cover]=submitted(requests);
  for(const settings of [mix,preview]){
    assert.equal(settings.take,current);
    assert.ok(!('key_mode' in settings||'semitones' in settings));
  }
  assert.equal(cover.semitones,-6);
  assert.equal(cover.duet,'male');
  control('version').value=previous;
  control('version').onchange();
  assert.match(control('version').title,/自动选调 · 原调/);
  assert.equal(trackFile('原伴奏'),'music.wav');
  assert.equal(trackFile('变调伴奏'),undefined);
  assert.equal(trackFile('变调女声'),undefined);
});

test('only a successful local cover changes the new-song preference for that voice',async()=>{
  const info=bankInfo(),storage=new Map(),key='studio.autoKey.'+info.id;
  const projects=[{id:current,name:'测试',versions:[]}];
  const state={key_shift:true,projects};
  const {run,control}=await setup(info,storage,state);
  run("loadFile(new File(['audio'],'a.wav'))");
  control('keyMode').children[1].click();
  await control('cover').click();
  assert.ok(!storage.has(key));
  run(`
    const originalFetch=fetch;
    const fakeJob={id:'key',mode:'cover',state:'done',project:'${current}'};
    fetch=async (path,opts)=>path==='/api/start'||path==='/api/job'?
      {ok:true,json:()=>fakeJob}:originalFetch(path,opts);
  `);
  await run('poll()');
  assert.ok(!storage.has(key));
  control('keyMode').children[1].click();
  await control('cover').click();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(storage.get(key),'1');
  const reload=await setup(info,storage,state);
  assert.equal(reload.run("value('keyMode')"),'auto');
  const different=await setup({...info,id:previous},storage,state);
  assert.equal(different.run("value('keyMode')"),'off');
  control('keyMode').children[2].click();
  await control('cover').click();
  await new Promise(resolve=>setImmediate(resolve));
  assert.ok(!storage.has(key));
});

test('male replacement stays disabled on an old service or without the model',async()=>{
  for(const [state,hint] of [[{},/关闭本机服务/],[{duet:{ready:false}},/setup_duet\.ps1/]]){
    const {run,control,requests}=await setup(bankInfo(),new Map(),state);
    assert.equal(control('duet').children[1].disabled,true);
    assert.match(control('duetTip').textContent,hint);
    run("loadFile(new File(['audio'],'test.wav'));select('duet','male')");
    assert.equal(control('cover').disabled,true);
    await run("start('cover')");
    assert.equal(submitted(requests).length,0);
    control('duet').children[0].click();
    await control('cover').click();
    assert.equal(submitted(requests)[0].duet,undefined);
  }
});

test('duet is per song, follows a split and only applies to new covers', async()=>{
  const {run,control,requests}=await duetSetup([{id:previous,name:'测试',imported:true,versions:[]}]);
  const [all,male]=control('duet').children;
  assert.equal(run("value('duet')"),'all');
  male.click();
  run("loadFile(new File(['audio'],'test.wav'))");
  assert.equal(male['aria-pressed'],'true');
  assert.match(control('duetTip').textContent,/原女声/);
  await control('cover').click();
  await control('split').click();
  await run("start('split',[new File(['a'],'vocals.wav'),new File(['b'],'music.wav')])");
  run("openProject('"+previous+"',undefined,true)");
  await control('remix').click();
  await control('cover').click();
  const [cover,split,tracks,mix,fromProject]=submitted(requests);
  assert.equal(cover.duet,'male');
  assert.equal(split.duet,undefined);
  assert.equal(tracks.duet,undefined);
  assert.equal(tracks.source,'tracks');
  assert.equal(mix.duet,undefined);
  assert.equal(fromProject.duet,'male');
  assert.equal(fromProject.project,previous);
  assert.equal(control('trackTabs').innerHTML.includes('原女声'),false);
  control('change').click();
  assert.equal(all['aria-pressed'],'true');
  assert.equal(control('duetTip').hidden,true);
});

test('duet remixes use the saved take for stem downloads, A/B and remix, independently of the new scope', async()=>{
  const base={name:'演唱者',voice:bankInfo().id,format:'wav',refine:{preset:'studio'}};
  const old={...base,id:previous,take:previous,file:'mix-'+previous+'.wav'};
  const duet={...base,id:'d'.repeat(32),take:current,duet:'male',file:'mix-remix.wav',refined:'refined.wav'};
  const {run,control,requests}=await duetSetup([{id:current,name:'对唱',versions:[duet,old]}]);
  run("openProject('"+current+"')");
  const [all,male]=control('duet').children;
  assert.equal(male['aria-pressed'],'true');
  assert.match(control('version').title,/只换男声/);
  assert.match(control('projects').innerHTML,/只换男声/);
  for(const [label,prefix] of [['原男声','male-'],['原女声','female-'],['新男声','']]){
    const index=run('tracks.findIndex(t=>t.label==="'+label+'")');
    control('audio').currentTime=8;
    control('trackTabs').children[index].click();
    const expected='/audio/'+current+'/'+prefix+current+'.wav';
    assert.equal(control('audio').src,expected);
    assert.equal(control('save').href,expected);
    assert.match(control('save').download,new RegExp(label));
    assert.equal(control('now').textContent,'0:08');
  }
  all.click();
  assert.match(control('hint').textContent,/生成翻唱/);
  await control('refineCompare').click();
  assert.match(control('auditionMode').children[0].textContent,/原女声/);
  assert.match(control('auditionMode').children[1].textContent,/新男声/);
  const preview=JSON.parse(requests.find(r=>r.path==='/api/audition').opts.body);
  assert.equal(preview.take,current);
  assert.equal(preview.compare,'mix');
  assert.equal(preview.both,true);
  await control('remix').click();
  await control('cover').click();
  const [mix,cover]=submitted(requests);
  assert.equal(mix.take,current);
  assert.equal(mix.duet,undefined);
  assert.equal(cover.duet,undefined);
  male.click();
  control('version').value=previous;
  control('version').onchange();
  assert.equal(all['aria-pressed'],'true');
  assert.doesNotMatch(control('trackTabs').innerHTML,/原女声|原男声/);
  assert.match(control('trackTabs').innerHTML,/新歌声/);
  assert.doesNotMatch(control('version').title,/只换男声/);
});

test('new libraries start with the introductory guide', async ()=>{
  const {run} = await setup(null);
  assert.equal(run('captureKind()'),'speech');
  assert.equal(run('focusActive()'),false);
  assert.equal(run('focusTask()'),'');
});

test('a distorted version does not offer the continuation plan', async ()=>{
  const info = bankInfo();
  info.versions[0].distorted=true;
  const {run} = await setup(info);
  assert.equal(run('focusActive()'),false);
  assert.equal(run('focusTask()'),'');
});

test('trained version opens a personal plan, counting only enabled, matching takes', async ()=>{
  const info = bankInfo();
  info.samples = [take('friends',7),take('friends',4),take('deskmate',6),
                  take('friends',45,previous),{...take('friends',45),enabled:false},
                  {...take('friends',45),guide_task:''}];
  const {run,control} = await setup(info);
  assert.equal(run('focusActive()'),true);
  assert.equal(run('focusTask()'),task('friends'));
  assert.equal(run('focusSongs.length'),10);
  assert.equal(run('new Set(focusSongs.map(s=>s.id)).size'),10);
  const seconds = run('focusSongs.reduce((sum,s)=>sum+s.seconds,0)');
  assert.ok(seconds>=600 && seconds<=900);
  assert.deepEqual(Array.from(run('focusProgress().saved')),[11,6,0,0,0,0,0,0,0,0]);
  assert.equal(run('focusProgress().total'),17);
  assert.equal(run('focusProgress().done'),0);
  assert.equal(control('method').value,'resume');
  assert.equal(control('epochs').value,'15');
  run('bank.current=bank.versions[1].id;bank.number=2;resetCoach()');
  assert.equal(run('focusProgress().total'),45);
});

test('optional register practice keeps the same plan and earlier progress', async ()=>{
  const info=bankInfo();
  info.samples=[take('friends',30),take('vowels',14)];
  const {run,control}=await setup(info);
  run('focusSelect(9)');
  assert.equal(run('focusTask()'),task('vowels'));
  assert.equal(run('stage'),'variety');
  assert.match(control('cueWords').textContent,/真声 → 假声 → 真声/);
  assert.equal(control('originalLyrics').hidden,true);
  assert.equal(run('focusProgress().saved[9]'),14);
  assert.equal(run('focusProgress().total'),44);
});

test('queued takes retain their original task and do not increase saved progress', async ()=>{
  const {run,requests} = await setup();
  run("addSamples([new File(['demo'],'first.wav')],32)");
  assert.equal(run('samples[0].task'),task('friends'));
  assert.equal(run('samples[0].step'),run('focusSongs[0].kind'));
  assert.equal(run('focusProgress().total'),0);
  await run('updateBank("activate",bank.versions[1].id)');
  assert.equal(requests.some(r=>r.path.includes('/activate/')),false);
  await run('start("ingest")');
  const form = requests.find(r=>r.path==='/api/start').opts.body;
  const settings = JSON.parse(form.get('settings'));
  assert.equal(settings.base,current);
  assert.deepEqual(settings.guide_tasks,[task('friends')]);
  assert.deepEqual(settings.guide_steps,[run('focusSongs[0].kind')]);
  assert.equal(form.get('files').name,'first.wav');
  assert.equal(run('samples.length'),1,'failed request lost the take');
  assert.equal(run('focusProgress().total'),0);
});

test('file selection binds to the song shown when the picker opened', async ()=>{
  const {run,control} = await setup();
  control('add').click();
  run('focusSelect(2)');
  const input = control('samples');
  input.files=[new File(['clip'],'test.wav')];
  input.onchange({target:input});
  assert.equal(run('samples[0].task'),task('friends'));
  assert.equal(run('samples[0].step'),run('focusSongs[0].kind'));
  assert.equal(run('focusTask()'),task('kiss'));
  await run("afterImport({id:'some-other-job',added:1})");
  assert.equal(run('samples.length'),1);
  assert.equal(run('focusProgress().total'),0);
});

test('a failed microphone request releases the guide and adds no attempt', async ()=>{
  const {run,control} = await setup();
  run(`
    window.MediaRecorder=class {};
    navigator.mediaDevices={getUserMedia:async()=>{throw Error('synthetic failure')}};
  `);
  await control('record').click();
  assert.equal(run('guideRecording||recording'),false);
  assert.equal(run('samples.length'),0);
  assert.equal(control('record').disabled,false);
  run('focusSelect(2)');
  assert.equal(run('focusTask()'),task('kiss'));
});

test('recording locks the song and removing a queued attempt allows another take', async ()=>{
  const {run,control} = await setup();
  run(`
    let now=0;
    globalThis.Date = class extends Date {static now(){return now}};
    navigator.mediaDevices={getUserMedia:async ()=>({getTracks:()=>[]})};
    globalThis.MediaRecorder=window.MediaRecorder=class {
      start(){this.state='recording'}
      stop(){
        this.state='inactive';
        this.ondataavailable({data:new Blob(['fake recording'])});
        this.onstop();
      }
    };
    globalThis.AudioContext=class {
      createAnalyser(){return {}}
      createMediaStreamSource(){return {connect(){}}}
      close(){}
    };
  `);
  await control('record').click();
  assert.equal(run('recording'),true);
  run('focusSelect(1);now=32000');
  assert.equal(run('focusIndex'),0);
  await control('record').click();
  assert.equal(run('samples[0].task'),task('friends'));
  assert.equal(run('samples[0].seconds'),32);
  control('files').children[0].click();
  assert.equal(run('samples.length'),0);
  assert.equal(run('focusProgress().total'),0);
});

test('a partial import keeps only the rejected recording even with identical names', async ()=>{
  const {run} = await setup();
  run(`
    addSamples([new File(['1'],'same.wav'),new File(['2'],'same.wav')],20);
    bank.last_import={job_id:'save',added:1,sample_ids:['accepted',''],
      skipped:[{name:'same.wav',index:1,reason:'duplicate'}]};
    bank.samples.push({id:'accepted',guide_task:samples[0].task,guide_step:samples[0].step,
                       enabled:true,usable:15});
  `);
  await run("afterImport({id:'save',added:1})");
  assert.equal(run('samples.length'),1);
  assert.equal(await run('samples[0].file.text()'),'2');
  assert.equal(run('focusProgress().total'),15);
  assert.equal(run('focusIndex'),0);
});

test('a partial goal stays put until 80%, then skips a completed song', async ()=>{
  const info = bankInfo();
  info.samples=[take('friends',47),take('deskmate',60)];
  const {run,control} = await setup(info);
  run('focusSaved(focusTask())');
  assert.equal(run('focusIndex'),0);
  run('bank.samples[0].usable=48;focusSaved(focusTask())');
  assert.equal(run('focusTask()'),task('kiss'));
  control('basicMode').click();
  assert.equal(run('focusTask()'),'');
  control('focusMode').click();
  assert.equal(run('focusTask()'),task('kiss'));
  control('guideToggle').click();
  assert.equal(run('captureKind()'),'free');
  assert.equal(run('focusTask()'),'');
  control('guideToggle').click();
  assert.equal(run('focusTask()'),task('kiss'));
});

test('saved goals advance to the next song, finishing at review without starting training', async ()=>{
  const {run,control,requests} = await setup();
  const songs = run('focusSongs');
  for(const [index,song] of songs.entries()){
    assert.equal(run('focusIndex'),index);
    assert.equal(run('focusTask()'),task(song.id));
    run(`{
      const entry=focusSongs[focusIndex];
      addSamples([new File(['fake'],'take.wav')],entry.seconds+2);
      bank.samples.push({id:entry.id,guide_task:samples[0].task,guide_step:entry.kind,
                         name:entry.title,enabled:true,usable:entry.seconds});
      bank.last_import={job_id:'accepted',added:1,sample_ids:[entry.id],skipped:[]};
    }`);
    await run("afterImport({id:'accepted',added:1})");
    assert.equal(run('samples.length'),0);
    assert.equal(run('focusProgress().done'),index+1);
  }
  assert.equal(run('stage'),'review');
  assert.equal(control('reviewPane').hidden,false);
  control('epochs').value='60';
  control('method').value='fresh';
  control('goTrain').click();
  assert.equal(control('epochs').value,'15');
  assert.equal(control('method').value,'resume');
  assert.equal(requests.some(x=>x.path==='/api/start'),false);
});

test('local lyrics stay with their own song and survive reloading the guide', async ()=>{
  const storage = new Map();
  const {run,control} = await setup(bankInfo(),storage);
  const words = '第一行测试文字\n第二行测试文字';
  const raw = '[ar:测试]\r\n[00:01.50]第一行测试文字\r\n[00:02.50]第二行测试文字';
  assert.equal(run('focusText('+JSON.stringify(raw)+')'),words);
  control('myLyrics').click();
  control('focusOwn').value=raw;
  control('saveLyrics').click();
  assert.equal(control('cueWords').textContent,words);
  run('focusSelect(1)');
  assert.equal(run('focusTask()'),task('deskmate'));
  assert.notEqual(control('cueWords').textContent,words);
  run('focusSelect(0)');
  assert.equal(control('cueWords').textContent,words);
  const reload = await setup(bankInfo(),storage);
  assert.equal(reload.control('cueWords').textContent,words);
  const other = await setup({...bankInfo(),id:'f'.repeat(32)},storage);
  assert.notEqual(other.control('cueWords').textContent,words);
});

test('LRC import previews plain text before saving and ignores late reads after a song change', async ()=>{
  const {run,control} = await setup();
  await run(`loadLyrics(new File(['[ti:示例]\\n[00:02.10][00:04.10]<00:03.00>一行文字'],'test.LRC'))`);
  assert.equal(control('focusOwn').value,'一行文字');
  assert.equal(run('myWords()'),'');
  control('saveLyrics').click();
  assert.equal(run('myWords()'),'一行文字');
  const late = run("loadLyrics(new File(['迟到的文字'],'other.txt'))");
  run('focusSelect(1)');
  await late;
  assert.equal(control('lyricEditor').hidden,true);
  assert.equal(run('myWords()'),'');
});

test('opening external lyrics is opt-in and the frame is removed when leaving the song', async ()=>{
  const {run,control,requests} = await setup();
  const page = control('lyricPage');
  assert.equal(page.children.length,0);
  control('originalLyrics').click();
  assert.equal(page.hidden,false);
  assert.equal(page.children.length,1);
  const frame=page.children[0];
  assert.match(frame.src,/^https:\/\/music-tw\.line\.me\/track\/\d+/);
  assert.equal(frame.referrerPolicy,'no-referrer');
  assert.match(frame.allow,/microphone 'none'/);
  run('focusSelect(1)');
  assert.equal(page.children.length,0);
  assert.ok(requests.every(r=>r.path.startsWith('/api/')));
});

test('follow online lyrics only on request, giving precedence to local lyrics', async ()=>{
  const {run,control}=await setup();
  control('originalLyrics').click();
  control('followLyrics').checked=true;
  run('focusSelect(1)');
  assert.match(control('lyricPage').children[0].src,/1292642010/);
  control('myLyrics').click();
  control('focusOwn').value='个人练习稿';
  control('saveLyrics').click();
  run('focusSelect(2);focusSelect(1)');
  assert.equal(control('lyricPage').children.length,0);
  assert.equal(control('cueWords').textContent,'个人练习稿');
});
