// This file has no DOM or network dependencies. Also loaded by the numerical test.
function cancel(x, mic, mu, taps=1024) {
  const history=new Float64Array(taps), w=new Float64Array(taps);
  const y=new Float32Array(x.length);
  for(let i=0;i<x.length;i++){
    history.copyWithin(1,0,taps-1);
    history[0]=x[i];
    let norm=.002, pred=0;
    for(let j=0;j<taps;j++){
      norm+=history[j]*history[j];
      pred+=history[j]*w[j];
    }
    const residual=mic[i]-pred;
    const gain=mu*residual/norm;
    y[i]=residual;
    for(let j=0;j<taps;j++) w[j]+=gain*history[j];
  }
  return y;
}

function experiment({x,near,delay,strength,step}){
  // Only the signal generator sees the room parameters.
  const n=x.length, mic=new Float32Array(n);
  for(let i=0;i<n;i++){
    const j=i-16*delay;
    mic[i]=near[i]+strength/100*((x[j]||0)-.28*(x[j-176]||0));
  }
  const nlms=cancel(x,mic,step);
  let peak=0;
  for(let i=0;i<n;i++) peak=Math.max(peak,Math.abs(mic[i]),Math.abs(nlms[i]),Math.abs(near[i]));
  const scale=Math.min(1,.9/peak);
  for(const a of [near,mic,nlms]) for(let i=0;i<n;i++) a[i]*=scale;
  return {mic,nlms,near};
}

// Fixed-scale Hann STFT. Each column is centered at the corresponding playback time.
function spectrum(data){
  const N=512, height=N/2, width=Math.ceil(data.length/256);
  const rgb=[[12,16,25],[22,35,57],[23,81,106],[36,162,150],[169,220,163],[251,198,116],[255,241,193]];
  const rgba=new Uint8ClampedArray(width*height*4);
  const re=new Float64Array(N), im=new Float64Array(N);
  const win=Float64Array.from(re,(_,i)=>.5-.5*Math.cos(2*Math.PI*i/N));
  const reverse=Array.from(re,(_,i)=>parseInt(i.toString(2).padStart(9,'0').split('').reverse().join(''),2));
  const cos=Array.from(re,(_,i)=>Math.cos(-2*Math.PI*i/N));
  const sin=Array.from(re,(_,i)=>Math.sin(-2*Math.PI*i/N));
  for(let col=0;col<width;col++){
    const base=Math.round(data.length*(col+.5)/width)-height;
    for(let i=0;i<N;i++) re[reverse[i]]=(data[base+i]||0)*win[i];
    im.fill(0);
    for(let h=1;h<N;h*=2){
      for(let k=0;k<N;k+=h*2) for(let j=0;j<h;j++){
        const a=k+j,b=a+h,t=j*N/(h*2),c=cos[t],s=sin[t];
        const r=c*re[b]-s*im[b],q=c*im[b]+s*re[b];
        re[b]=re[a]-r; im[b]=im[a]-q;
        re[a]+=r; im[a]+=q;
      }
    }
    for(let i=0;i<height;i++){
      const amp=Math.sqrt(re[i]*re[i]+im[i]*im[i])*(i?4:2)/N;
      const index=Math.max(0,Math.min(5.99999,(20*Math.log10(amp+1e-8)+85)/70*6));
      const a=Math.floor(index),frac=index-a,pos=4*((height-1-i)*width+col);
      for(let ch=0;ch<3;ch++) rgba[pos+ch]=rgb[a][ch]*(1-frac)+rgb[a+1][ch]*frac;
      rgba[pos+3]=255;
    }
  }
  return {rgba,width,height};
}

if(typeof self!=='undefined') self.onmessage=({data})=>{
  const {type,token}=data;
  const result=type==='process'?experiment(data):spectrum(data.samples);
  self.postMessage({type,token,result},type==='spec'?[result.rgba.buffer]:[]);
};
if(typeof module!=='undefined') module.exports={cancel,experiment,spectrum};
