// All sources start at the exact same Web Audio clock instant.
const ramp=(param,value,now,fade=.014)=>{
  if(param.cancelAndHoldAtTime) param.cancelAndHoldAtTime(now);
  else {const old=param.value;param.cancelScheduledValues(now);param.setValueAtTime(old,now)}
  param.linearRampToValueAtTime(value,now+fade);
};
export class Transport{
  constructor(){
    this.ctx=null; this.volume=.38; this.pos=0; this.nodes=null; this.loop=null;
    this.duration=0;this.tracks={};this.key='mic';
  }
  get playing(){return !!this.nodes}
  ensure(){
    if(!this.ctx){
      this.ctx=new AudioContext();
      this.main=this.ctx.createGain();
      this.main.gain.value=this.volume;
      this.main.connect(this.ctx.destination);
    }
    if(this.ctx.state==='suspended') return this.ctx.resume();
  }
  setVolume(v){
    this.volume=v;
    if(this.main) ramp(this.main.gain,v,this.ctx.currentTime);
  }
  load(tracks,key){
    this.pause(); this.pos=0; this.loop=null;
    this.tracks=tracks; this.key=key; this.duration=tracks[key].length/16000;
  }
  time(){
    if(!this.playing) return this.pos;
    const pos=this.pos+Math.max(0,this.ctx.currentTime-this.start);
    if(this.loop){
      const [a,b]=this.loop;
      return a+(pos-a)%(b-a);
    }
    return Math.min(this.duration,pos);
  }
  select(key){
    this.key=key;
    if(this.playing){
      const t=this.ctx.currentTime;
      for(const [k,n] of Object.entries(this.nodes)) ramp(n.level.gain,+(k===key),t,.019);
    }
  }
  pause(){
    if(!this.playing)return;
    this.pos=this.time();
    const t=this.ctx.currentTime;
    for(const {source,level} of Object.values(this.nodes)){
      ramp(level.gain,0,t,.008);
      source.stop(t+.012);
    }
    this.nodes=null;
  }
  play(){
    if(this.playing||!this.duration)return;
    this.ensure();
    const [a,b]=this.loop||[0,this.duration];
    if(this.pos<a||this.pos>=b-.001)this.pos=a;
    const ctx=this.ctx;
    const nodes={};
    for(const [k,data] of Object.entries(this.tracks)){
      const buffer=ctx.createBuffer(1,data.length,16000);
      buffer.copyToChannel(data,0);
      if(this.loop){
        const x=buffer.getChannelData(0);
        for(let i=0;i<96;i++){
          x[Math.round(a*16000)+i]*=i/96;
          x[Math.round(b*16000)-1-i]*=i/96;
        }
      }
      const source=ctx.createBufferSource(),level=ctx.createGain();
      source.buffer=buffer;
      source.loop=!!this.loop;
      source.loopStart=a; source.loopEnd=b;
      level.gain.value=0;
      source.connect(level).connect(this.main);
      nodes[k]={source,level};
    }
    this.start=ctx.currentTime+.012;
    for(const [k,n] of Object.entries(nodes)){
      n.level.gain.setValueAtTime(0,this.start);
      n.level.gain.linearRampToValueAtTime(+(k===this.key),this.start+.008);
      n.source.start(this.start,this.pos);
    }
    this.nodes=nodes;
  }
  seek(t,loop=this.loop,force=false){
    const active=this.playing;
    this.pause();
    this.loop=loop;
    this.pos=Math.max(0,Math.min(this.duration,t));
    if(active||force) this.play();
  }
}

// Demo exports have a canonical mono PCM16 RIFF layout. Decoding manually
// preserves the original sample grid even on 44.1 or 48 kHz devices.
export async function readTrack(url){
  const res=await fetch(url);
  if(!res.ok) throw Error('Missing file '+url);
  const v=new DataView(await res.arrayBuffer());
  if(v.getUint32(0)!==0x52494646||v.getUint32(36)!==0x64617461||
    v.getUint16(20,true)!==1||v.getUint16(22,true)!==1||v.getUint32(24,true)!==16000||
    v.getUint16(34,true)!==16||v.getUint32(40,true)!==v.byteLength-44) throw Error('Unexpected WAV format');
  const samples=new Float32Array((v.byteLength-44)/2);
  for(let i=0;i<samples.length;i++)samples[i]=v.getInt16(44+2*i,true)/32768;
  return samples;
}
