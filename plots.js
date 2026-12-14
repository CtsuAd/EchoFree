const $=s=>document.querySelector(s);
function canvas(id){
  const c=$(id), ratio=Math.min(3,window.devicePixelRatio||1);
  const w=c.clientWidth,h=c.clientHeight;
  c.width=Math.round(w*ratio);c.height=Math.round(h*ratio);
  const g=c.getContext('2d');
  g.scale(ratio,ratio);
  return {g,w,h};
}
export function draw(samples,color,spec){
  if(!samples)return;
  const sec=samples.length/16000;
  const {g,w,h}=canvas('#wave');
  const r=canvas('#ruler');
  const spacing=w<460?4:2;
  r.g.font='11px Consolas, monospace';
  r.g.fillStyle='#aab6bc';
  for(let t=0;t<sec;t+=.25){
    const x=Math.round(t*w/sec);
    if(t%spacing===0 && x<w-24) r.g.fillText(t+'s',x+7,15);
    const len=t%spacing===0?11:t%1===0?7:4;
    r.g.fillRect(x,32-len,1,len);
    if(t%1===0){g.fillStyle='#263033';g.fillRect(x,0,1,h)}
  }
  for(let i=1;i<4;i++){
    g.fillStyle=i===2?'#485456':'#21292c';
    g.fillRect(0,h*i/4,w,1);
  }
  g.fillStyle=color;
  // The vertical scale and the dB limits stay fixed for every track.
  const width=g.canvas.width,k=w/width;
  for(let i=0;i<width;i++){
    let v=0,u=0;
    const n=Math.floor((i+1)*samples.length/width);
    for(let j=Math.floor(i*samples.length/width);j<n;j++){
      const a=samples[j]; v=Math.min(v,a);u=Math.max(u,a);
    }
    g.fillRect(i*k,h*(.5-.55*u),k+.12,Math.max(.7,h*.55*(u-v)));
  }
  const s=canvas('#spec');
  if(spec){
    const buf=document.createElement('canvas');
    buf.width=spec.width;buf.height=spec.height;
    buf.getContext('2d').putImageData(new ImageData(spec.rgba,buf.width,buf.height),0,0);
    s.g.drawImage(buf,0,0,s.w,s.h);
  }
  s.g.fillStyle='rgba(208,232,230,.12)';
  for(let i=1;i<sec;i++) s.g.fillRect(Math.round(i*s.w/sec),0,1,s.h);
}
