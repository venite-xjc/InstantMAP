// The preview is an offline subset of Garden's calibrated COLMAP model.
// See scripts/sample_garden.py for the crop and the packed coordinate format.
export function sampleScene(canvas) {
  const ctx=canvas.getContext('2d'),button=document.getElementById('gardenFit');
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  let points,cameras,raf=0,angle=-.43,tilt=.38,zoom=1,drag,wide=false;
  async function load(){
    const response=await fetch('/garden.bin');
    if(!response.ok)throw Error('Garden unavailable');
    const buffer=await response.arrayBuffer();
    const [magic,n,m]=new Uint32Array(buffer,0,3);
    if(magic!==0x31445247||buffer.byteLength!==12+6*n+24*m)throw Error('Invalid Garden model');
    const xyz=new Uint32Array(buffer,12,n),rgb=new Uint16Array(buffer,12+4*n,n);
    const poses=new Int16Array(buffer,12+6*n,12*m);
    points=Array.from(xyz,(v,i)=>{
      const x=(v&1023)/200-2.5,y=((v>>10)&1023)/200-2.5,z=(v>>20)/200-2.5;
      const c=rgb[i],r=c>>11,g=(c>>5)&63,b=c&31;
      return {x,y,z,color:'rgb('+[r*255/31|0,g*255/63|0,b*255/31|0]+')',depth:0};
    });
    cameras=Array.from({length:m},(_,i)=>Array.from(poses.subarray(12*i,12*i+12),v=>v/4096));
    redraw();
  }
  function draw(){
    raf=0;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h||!ctx||!points)return;
    const ratio=Math.min(devicePixelRatio,2);
    canvas.width=w*ratio;canvas.height=h*ratio;ctx.scale(ratio,ratio);
    const dark=document.documentElement.dataset.theme==='dark';
    const c=Math.cos(angle),s=Math.sin(angle),a=Math.cos(tilt),b=Math.sin(tilt);
    const scale=zoom*(wide?Math.min(w/10.7,h/8.4):Math.min(w/4.35,h/3.75));
    const center=wide?1.02:-.25;
    function project(x,y,z){
      return [w*.5+scale*(c*x-s*z),h*.47+scale*((s*x+c*z)*b-(y-center)*a)];
    }
    // Draw from the back toward the viewer. Only the camera overlay changes colors.
    for(const p of points)p.depth=(s*p.x+c*p.z)*a+p.y*b;
    points.sort((p,q)=>p.depth-q.depth);
    const dot=clamp(scale*.021,1.35,5);
    for(const p of points){
      const [x,y]=project(p.x,p.y,p.z);
      ctx.globalAlpha=p.y < -1.25 ? .55 : .96;
      ctx.fillStyle=p.color;
      const size=p.y<-1.25?dot*.74:dot;
      ctx.fillRect(x-size/2,y-size/2,size,size);
    }
    if(!wide)return;
    ctx.strokeStyle=dark?'#63dbc6':'#087a74';
    ctx.globalAlpha=.58;ctx.lineWidth=1;
    ctx.beginPath();
    for(const pose of cameras)ctx.lineTo(...project(...pose));
    ctx.stroke();
    ctx.globalAlpha=.92;
    for(let i=0;i<cameras.length;i+=5){
      const pose=cameras[i],origin=project(...pose);
      const corner=(u,v)=>project(...[0,1,2].map(j=>pose[j]+.28*(pose[j+9]+u*.675*pose[j+3]+v*.436*pose[j+6])));
      const edge=[corner(1,1),corner(1,-1),corner(-1,-1),corner(-1,1)];
      ctx.beginPath();
      for(const p of edge)ctx.lineTo(...p);
      ctx.closePath();
      for(const p of edge){ctx.moveTo(...origin);ctx.lineTo(...p)}
      ctx.stroke();
    }
  }
  function redraw(){if(!raf&&!canvas.closest('[hidden]'))raf=requestAnimationFrame(draw)}
  function reset(){angle=-.43;tilt=.38;zoom=1;redraw()}
  button.onclick=()=>{wide=!wide;button.setAttribute('aria-pressed',String(wide));zoom=1;redraw()};
  new ResizeObserver(redraw).observe(canvas);
  canvas.addEventListener('pointerdown',e=>{
    if(!e.isPrimary||e.button!==0)return;
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,angle,tilt};
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove',e=>{
    if(drag?.id!==e.pointerId)return;
    angle=drag.angle+(e.clientX-drag.x)*5/canvas.clientWidth;
    tilt=clamp(drag.tilt+(e.clientY-drag.y)*2/canvas.clientHeight,-1.5,1.5);
    redraw();
  });
  canvas.addEventListener('lostpointercapture',()=>drag=null);
  canvas.addEventListener('wheel',e=>{
    if(e.ctrlKey)return;
    e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.0016),.55,4);redraw();
  },{passive:false});
  canvas.ondblclick=reset;
  canvas.addEventListener('keydown',e=>{
    if(e.key==='ArrowRight'||e.key==='ArrowLeft')angle+=e.key==='ArrowRight' ? .16 : -.16;
    else if(e.key.toLowerCase()==='r')reset();
    else return;
    e.preventDefault();redraw();
  });
  load().catch(()=>{canvas.closest('figure').hidden=true});
  return {redraw};
}
