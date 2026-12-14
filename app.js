import {Transport,readTrack} from './transport.js';
import {draw} from './plots.js';

const $=s=>document.querySelector(s), all=s=>Array.from(document.querySelectorAll(s));
const player=new Transport();
const worker=new Worker('worker.js');
const paths={
  play:'M6 3 21 12 6 21Z',pause:'M6 4h4v16H6zM14 4h4v16h-4z',
  rewind:'M5 5v14M19 5v14L8 12Z',
  loop:'M17 2l4 4-4 4M21 6H7a4 4 0 0 0-4 4v2m4 10-4-4 4-4M3 18h14a4 4 0 0 0 4-4v-2',
  volume:'M3 9h4l5-5v16l-5-5H3ZM16 8a6 6 0 0 1 0 8M19 5a10 10 0 0 1 0 14',
  mute:'M3 9h4l5-5v16l-5-5H3ZM16 9l6 6m0-6-6 6',
  keys:'M2 5h20v14H2zM6 9h.1m4 0h.1m4 0h.1m4 0h.1M6 12h.1m4 0h.1m4 0h.1m4 0h.1M8 15h8',
  help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2.2c-1.3.9-2 1.2-2 2.8M12 17h.01',
  conversation:'M2 9v6m4-9v12m4-15v18m4-14v10m4-12v14m4-10v6',
  hall:'M3 9v6m4-10v14m4-15q8 8 0 16m4-18q11 10 0 20',
  move:'M2 6h5q2 0 5 6t5 6h5m-4-4 4 4-4 4M2 18h4q2 0 3-2m6-10h7m-4-4 4 4-4 4',
  soft:'M3 11v2m4-5v8m4-11v14m4-9v4m4-3v2m3-1h.01'
};
const icon=(key,size=20)=>'<svg width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="'+(['play','pause','rewind'].includes(key)?'currentColor':'none')+'" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.65" aria-hidden="true"><path d="'+paths[key]+'"/></svg>';
const sceneData=[
 ['conversation','Double talk','John is the echo. Keep E. Tavano’s voice. Loop 7.2–12.45 s and follow her question about Bartley as John speaks over it.'],
 ['hall','Long reverb','Keep John’s voice and remove E. Tavano’s. The room rings for nearly a second. Listen between words for the end of her sentences.'],
 ['move','Path change','E. Tavano is at the mic. At 9.1 s John’s echo shifts from 58 to 206 ms. Loop the shift to hear each filter readjust.'],
 ['soft','Quiet voice','Loop Cold start. Hear E. Tavano say “The room was empty” on the near-end reference. Hybrid cuts into the opening words while trying to remove John.']
];
const labels={mic:'Mic input',nlms:'NLMS',mdf:'Frequency-domain',hybrid:'Hybrid',near:'Near-end reference',far:'Far-end reference'};
const notes={
 mic:'The microphone hears both readers, room reflections and low background noise. The delayed loudspeaker voice is the echo to remove.',
 nlms:'A short adaptive filter learns the echo sample by sample. Its 48 ms tail follows coarse delay alignment. File buffer 10 ms.',
 mdf:'A partitioned filter models a 160 ms tail after alignment. It slows adaptation when the voices overlap. File buffer 10 ms.',
 hybrid:'A trained GRU attenuates residual echo in 40 frequency bands. Listen for softened consonants. File buffer 10 ms plus 10 ms of overlap.',
 near:'The dry microphone-side reading is the target. Only the simulator and evaluator get this isolated voice.',
 far:'This is the original loudspeaker feed. The microphone picks up a delayed, reflected copy of it.'
};
let mode='listen',scene=0,request=0,loaded=false,spec=null,specID=0,selected=null,drag=null;
let raw,regions=[],shown=[],answers=[],revealed=false,heard=new Set(),audition=null,lastVolume=38;
const cache=new Map(),plots=new WeakMap();
const seconds=n=>'00:'+n.toFixed(2).padStart(5,'0');
const pressed=(el,v)=>el.setAttribute('aria-pressed',String(v));
const color=()=>mode==='blind'?'#55dfc2':['mic','far'].includes(player.key)?'#f4b466':'#55dfc2';
const say=s=>$('#status').textContent=s;
const showGuide=()=>$('#guide').showModal();
$('#keys').innerHTML=icon('keys',21)+'Shortcuts';
$('#help').innerHTML=icon('help',22);
$('#help').onclick=$('#keys').onclick=$('#credits').onclick=showGuide;
$('#loop').innerHTML=icon('loop',17)+'Loop';
$('#rewind').innerHTML=icon('rewind',21);
$('#scenes').innerHTML=sceneData.map(([id,title],i)=>'<button data-i="'+i+'">'+icon(id,25)+title+'<span>0'+(i+1)+'</span></button>').join('');
all('#scenes button').forEach((b,i)=>b.onclick=()=>loadScene(i));
all('#modes button').forEach(b=>b.onclick=()=>changeMode(b.dataset.mode));
function changeMode(m){
  if(mode===m)return;
  mode=m;
  all('#modes button').forEach(b=>pressed(b,b.dataset.mode===m));
  const lab=m==='lab',blind=m==='blind';
  $('#title').textContent=lab?'Build an echo':blind?'Trust your ears':'Listen for the echo';
  $('#subtitle').textContent=lab?'Change the room, process the clip, then compare the mic and the filter.':
    blind?'Two hidden filters. Listen to both and choose the more natural voice.':'Play a scene. Switch tracks mid-sentence to hear what each filter keeps.';
  $('#scenes').hidden=lab;$('#params').hidden=!lab;$('#vote').hidden=!blind;
  $('#engine').textContent=lab?'In browser':'Precomputed';
  loadScene(scene);
}
async function fetchScene(index){
  if(cache.has(index))return cache.get(index);
  const folder='audio/'+sceneData[index][0]+'/';
  const info=await (await fetch(folder+'source.json')).json();
  const tracks=Object.fromEntries(await Promise.all(Object.keys(labels).map(async k=>[k,await readTrack(folder+k+'.wav')])));
  if(!Object.values(tracks).every(v=>v.length===info.samples))throw Error('Track lengths differ');
  const result={tracks,regions:info.regions};
  cache.set(index,result);
  return result;
}
function loading(text){
  player.pause();audition=null;loaded=false;$('#play').disabled=true;
  $('#rewind').disabled=$('#loop').disabled=true;
  $('#process').disabled=true;
  all('#params input').forEach(b=>b.disabled=true);
  all('#tracks button,#regions button').forEach(b=>b.disabled=true);
  say(text);update();
}
async function loadScene(index){
  scene=index;
  const token=++request;
  loading('Loading scene…');
  all('#scenes button').forEach((b,i)=>pressed(b,i===index));
  try{
    const data=await fetchScene(mode==='lab'?0:index);
    if(token!==request)return;
    raw=data;
    if(mode==='lab'){compute();return}
    regions=data.regions;
    let tracks=data.tracks;
    if(mode==='blind'){
      const algorithms=['nlms','mdf','hybrid'];
      for(let i=2;i>0;i--){
        const j=crypto.getRandomValues(new Uint32Array(1))[0]%(i+1);
        [algorithms[i],algorithms[j]]=[algorithms[j],algorithms[i]];
      }
      answers=algorithms.slice(0,2);
      tracks={A:tracks[answers[0]],B:tracks[answers[1]]};
      heard.clear();revealed=false;voteUI();
    }
    setup(tracks);
  }catch(e){say('Scene unavailable. Start the local HTTP server and reload.');console.error(e)}
}
function setup(tracks){
  shown=Object.keys(tracks);player.load(tracks,shown[0]);
  selected=null;loaded=true;say('');
  $('#play').disabled=false;
  $('#rewind').disabled=$('#loop').disabled=false;
  all('#params input').forEach(b=>b.disabled=false);
  $('#total').textContent=seconds(player.duration);
  $('#timeline').setAttribute('aria-valuemax',player.duration);
  $('#trackCount').textContent=shown.length+' tracks';
  $('#tracks').innerHTML=shown.map((k,i)=>'<button data-key="'+k+'">'+(labels[k]||'Track '+k)+'<kbd>'+(i+1)+'</kbd></button>').join('');
  all('#tracks button').forEach((b,i)=>b.onclick=()=>select(shown[i]));
  $('#regions').replaceChildren();
  for(let i=0;i<regions.length;i++){
    const [a,label]=regions[i],b=regions[i+1]?.[0]??player.duration;
    const button=document.createElement('button');
    button.textContent=label;button.title='Loop '+a+' – '+b+' s';
    button.className=label.includes('Far')?'far':label.includes('Near')?'near':label==='Path shift'?'shift':'';
    button.style.width=(b-a)/player.duration*100+'%';
    button.onclick=()=>setLoop([a,b],true);
    $('#regions').append(button);
  }
  select(player.key);update();
}
function select(key){
  if(!loaded||!shown.includes(key))return;
  player.select(key);audition=player.playing?performance.now():null;
  document.documentElement.style.setProperty('--track',color());
  all('#tracks button').forEach(b=>pressed(b,b.dataset.key===key));
  $('#cueTitle').textContent=mode==='lab'?'Try this':'Listening cue';
  const blindCue=[
    'Follow E. Tavano’s question about Bartley in the double-talk section. Listen for softened words and any trace of John behind her.',
    'Listen for John’s voice. Which track leaves less of E. Tavano’s voice in the gaps between his words?',
    'The echo path shifts at 9.1 s. Listen to John’s echo after the shift, then check E. Tavano’s voice during the final overlap.',
    'Follow E. Tavano’s opening words, “The room was empty.” Compare how much of her voice survives under John’s louder reading.'
  ];
  $('#cue').textContent=mode==='lab'?'Set delay above 64 ms. The 1,024 taps can no longer reach the direct echo. Set the step to zero for an unchanged mic signal.':
    mode==='blind'?blindCue[scene]:sceneData[scene][2];
  $('#methodTitle').textContent=mode==='blind'?'Local preference':labels[key];
  $('#method').textContent=mode==='blind'?'The order is random. Your choice stays in this browser. This is a listening exercise, not a formal test.':
    mode==='lab'?'This worker mixes two dry voices with two delayed copies, then runs NLMS without delay alignment or double-talk protection. Use Process clip after editing.':notes[key];
  spec=plots.get(player.tracks[key]);
  const token=++specID;
  if(!spec)worker.postMessage({type:'spec',token,samples:player.tracks[key]});
  plot();
}
function plot(){draw(player.tracks[player.key],color(),spec)}
new ResizeObserver(plot).observe($('#timeline'));
worker.onmessage=({data:{type,token,result}})=>{
  if(type==='spec'&&token===specID){
    spec=result;plots.set(player.tracks[player.key],spec);plot();
  }else if(type==='process'&&token===request&&mode==='lab'){
    regions=[[0,'Far only'],[4.5,'Near only'],[7.2,'Double talk']];
    setup(result);$('#process').disabled=false;$('#process').textContent='Process clip';
  }
};
worker.onerror=()=>{say('Could not process the audio. Reload to retry.');$('#process').disabled=false;all('#params input').forEach(b=>b.disabled=false)};
function compute(){
  if(!raw||mode!=='lab')return;
  loading('Processing on this device…');
  $('#process').disabled=true;
  worker.postMessage({type:'process',token:++request,
    x:raw.tracks.far.slice(0,12*16000),near:raw.tracks.near.slice(0,12*16000),
    delay:+$('#delay').value,strength:+$('#strength').value,step:+$('#step').value});
}
$('#process').onclick=compute;
function values(){
  $('#delayValue').value=$('#delay').value+' ms';
  $('#strengthValue').value=$('#strength').value+'%';
  $('#stepValue').value=Number($('#step').value).toFixed(2);
}
for(const b of all('#params input'))b.oninput=()=>{values();$('#process').textContent='Apply changes'};
values();
function voteUI(){
  $('#voteA').disabled=$('#voteB').disabled=revealed||heard.size<2;
  $('#question').textContent=heard.size===2?'Which sounds more natural?':'Play both tracks to unlock your choice.';
}
function vote(i){
  if(revealed||heard.size<2)return;
  revealed=true;voteUI();
  $('#question').textContent='You chose '+labels[answers[i]]+'. A was '+labels[answers[0]]+'. B was '+labels[answers[1]]+'.';
  try{localStorage.setItem('echofree.lastChoice',labels[answers[i]])}catch{}
  all('#tracks button').forEach((b,j)=>b.textContent=(j?'B':'A')+' · '+labels[answers[j]]);
}
$('#voteA').onclick=()=>vote(0);$('#voteB').onclick=()=>vote(1);$('#shuffle').onclick=()=>loadScene(scene);
function volume(v){
  player.setVolume(v/100);$('#volume').value=v;$('#volText').textContent=v+'%';
  $('#mute').innerHTML=icon(v?'volume':'mute');$('#mute').setAttribute('aria-label',v?'Mute':'Unmute');
  if(v)lastVolume=v;
}
$('#volume').oninput=e=>volume(+e.target.value);
$('#mute').onclick=()=>volume(player.volume?0:lastVolume);
volume(38);
function setLoop(bounds,force=false){
  if(!loaded)return;
  selected=bounds;
  player.seek(bounds[0],bounds,force);
  update();
}
function toggleLoop(){
  if(!loaded)return;
  if(player.loop)player.seek(player.time(),null);
  else{
    const a=selected||[0,player.duration],p=player.time();
    player.seek(p>=a[0]&&p<a[1]?p:a[0],a);
  }
  update();
}
function seek(t){
  if(!loaded)return;
  const l=player.loop;
  player.seek(t,l&&(t<l[0]||t>=l[1])?null:l);update();
}
function toggle(){
  if(!loaded)return;
  if(player.playing)player.pause();else player.play();
  update();
}
$('#play').onclick=toggle;
$('#loop').onclick=toggleLoop;
$('#rewind').onclick=()=>seek(player.loop?.[0]||0);
const timeline=$('#timeline');
function locationAt(e){
  const box=timeline.getBoundingClientRect();
  return Math.max(0,Math.min(1,(e.clientX-box.left)/box.width))*player.duration;
}
timeline.onpointerdown=e=>{
  if(!loaded||e.button!==0)return;
  timeline.setPointerCapture(e.pointerId);
  drag={t:locationAt(e),x:e.clientX,loop:null};
};
timeline.onpointermove=e=>{
  if(!drag)return;
  const t=locationAt(e);
  drag.loop=Math.abs(e.clientX-drag.x)>5&&Math.abs(t-drag.t)>.15?[drag.t,t].sort((a,b)=>a-b):null;
  paintRange(drag.loop);
};
timeline.onpointerup=e=>{
  if(!drag)return;
  const {loop}=drag;drag=null;
  if(loop)setLoop(loop);else seek(locationAt(e));
};
timeline.onpointercancel=()=>{drag=null;update()};
function paintRange(loop){
  const range=$('#range');
  range.hidden=!loop;
  if(loop){
    range.style.left=loop[0]/player.duration*100+'%';
    range.style.width=(loop[1]-loop[0])/player.duration*100+'%';
  }
}
function update(){
  $('#play').innerHTML=icon(player.playing?'pause':'play',25);
  $('#play').setAttribute('aria-label',player.playing?'Pause':'Play');
  const loop=player.loop;
  pressed($('#loop'),!!loop);paintRange(loop);
  all('#regions button').forEach((b,i)=>pressed(b,!!loop&&loop[0]===regions[i][0]&&loop[1]===(regions[i+1]?.[0]??player.duration)));
  $('#tip').textContent=loop?'Loop · '+loop[0].toFixed(2)+' – '+loop[1].toFixed(2)+' s':'Click to seek · Drag to loop';
  audition=player.playing?performance.now():null;
  tick();
}
function tick(){
  const t=player.time();
  $('#counter').textContent=seconds(t);
  $('#head').style.left='max(1px, '+(t/(player.duration||1)*100)+'%)';
  timeline.setAttribute('aria-valuenow',t.toFixed(2));
}
function frame(){
  if(player.playing){
    tick();
    if(!player.loop&&player.time()>=player.duration){player.pause();update()}
    if(mode==='blind'&&!revealed&&player.volume>0&&player.ctx.state==='running'&&audition&&performance.now()-audition>450){
      heard.add(player.key);audition=null;voteUI();
    }
  }
  requestAnimationFrame(frame);
}
let tabFocus=false;
document.addEventListener('pointerdown',()=>{tabFocus=false});
document.addEventListener('keydown',e=>{
  if(e.key==='Tab')tabFocus=true;
  if($('#guide').open||e.target.matches('input')||e.altKey||e.metaKey||e.ctrlKey)return;
  const k=e.key.toLowerCase();
  if(k===' '&&tabFocus&&e.target.matches('button'))return;
  if(k===' ')toggle();
  else if(k==='l')toggleLoop();
  else if(k==='arrowleft'||k==='arrowright')seek(player.time()+(k==='arrowleft'?-1:1));
  else if(k==='home')seek(0);
  else if(/^[1-6]$/.test(k))select(shown[+k-1]);
  else return;
  e.preventDefault();
});
loadScene(0);frame();
