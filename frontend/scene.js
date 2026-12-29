/**
 * Standalone SfM viewer. Raw positions and OpenCV world-to-camera matrices
 * stay in the author's units. The viewer only chooses its own orbit and scale.
 */
import { Gestures, imageBox, cursor, look, trackball } from './gscontrols.js';

const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo,x));
const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const length = a => Math.hypot(...a);
const sub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const scale = (a,k) => [a[0]*k, a[1]*k, a[2]*k];
const add = (a,b,k=1) => [a[0]+b[0]*k, a[1]+b[1]*k, a[2]+b[2]*k];
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const unit = a => scale(a, 1/Math.max(length(a),1e-12));
const sorted = a => a.sort((x,y) => x-y);
const q = (ordered, fraction) => ordered[Math.round((ordered.length-1)*fraction)];
// Only the viewport, depth cue and guides change. Point RGB stays in the
// original buffer so switching modes never rebuilds or re-uploads the cloud.
const palettes = {
  dark: {background:[16,21,25], path:[76,227,189], selected:[255,191,90], grid:[142,175,185]},
  light:{background:[232,237,241], path:[0,117,105], selected:[219,77,9], grid:[60,87,109]}
};
const FOV = Math.tan(22 * Math.PI/180);

function parse(buffer) {
  const header = new DataView(buffer);
  if (header.byteLength < 16 || header.getUint32(0,true) !== 0x31504d49) {
    throw new Error('Invalid InstantMAP geometry header');
  }
  const points = header.getUint32(4,true), frames = header.getUint32(8,true);
  const offset = 16+16*points;
  if (header.byteLength !== offset+frames*60) throw new Error('Incorrect geometry length');
  const cameras = [], frameIds = [];
  const seen = new Set();
  for (let i=0; i<frames; i++) {
    const start = offset+i*60;
    const id = header.getInt32(start,true), m = new Float32Array(buffer,start+4,14);
    if (seen.has(id) || id < 0 || !m.every(Number.isFinite) || m[12]<=0 || m[13]<=0) {
      throw new Error('Invalid camera record');
    }
    seen.add(id);
    const right = [m[0],m[1],m[2]], down = [m[4],m[5],m[6]], front = [m[8],m[9],m[10]];
    const center = add(add(scale(right,-m[3]),down,-m[7]),front,-m[11]);
    cameras.push({id, center, right, down, front, tanX:m[12], tanY:m[13]});
    frameIds.push(id);
  }
  return {
    slots:frameIds, cameras, points,
    vertices:new Float32Array(buffer,16,points*4),
    bytes:new Uint8Array(buffer,16,points*16)
  };
}

// Use quantiles to fit the main structure without letting one remote point
// dominate a scene. Camera centers participate independently of cloud density.
function estimate(scene) {
  const cameras = scene.cameras;
  const centers = cameras.map(c => c.center);
  let up = [0,0,0], front = [0,0,0];
  for (const c of cameras) {
    up = sub(up,c.down);
    front = add(front,c.front);
  }
  const fallback = cameras[0];
  if (length(up) < .3 * cameras.length && length(front) > .65 * cameras.length) {
    // A nadir flight with varying roll. Put the ground below the flight.
    up = unit(scale(front,-1));
    front = scale(fallback.down,-1);
  } else {
    up = length(up) > 1e-5 ? unit(up) : [0,-1,0];
    if (length(front) < .18 * cameras.length || !cameras.length) {
      front = fallback?.front || [0,0,1];
    }
  }
  if (length(cross(front,up)) < 1e-5) {
    front = Math.abs(up[2]) < .95 ? [0,0,1] : [1,0,0];
  }
  const right = unit(cross(front,up));
  front = unit(cross(up,right));

  const sample = [], stride = Math.max(1,Math.ceil(scene.points/5000));
  for (let i=0; i<scene.points; i+=stride) {
    const v = scene.vertices, p = [v[4*i],v[4*i+1],v[4*i+2]];
    if (p.every(Number.isFinite)) sample.push(p);
  }
  if (!centers.length && !sample.length) sample.push([0,0,0]);
  let target = [0,0,0], floor;
  for (const axis of [right,up,front]) {
    const cloud = sorted(sample.map(p => dot(p,axis)));
    const path = sorted(centers.map(p => dot(p,axis)));
    const lo = Math.min(cloud.length ? q(cloud,.025) : Infinity, path.length ? q(path,.004) : Infinity);
    const hi = Math.max(cloud.length ? q(cloud,.975) : -Infinity, path.length ? q(path,.996) : -Infinity);
    target = add(target,axis,(lo+hi)/2);
    if (axis === up) floor = lo;
  }
  const radius = Math.max(...[sample, centers].map((set,i) =>
    set.length ? q(sorted(set.map(p => length(sub(p,target)))),i ? .995 : .97) : 0
  )) || 1;
  const ground = add(target, up, floor-dot(up,target)-radius*.08);
  const lengths = sorted(centers.slice(1).map((p,i) => length(sub(p,centers[i]))));
  const maxGap = cameras.length <= 12 ? Infinity :
    clamp((q(lengths,.5)||0)*14, .24*radius, .58*radius);
  return {up,front,right,target,radius,ground,sample,centers,maxGap};
}

function fitDistance(scene, view, aspect) {
  const required = p => {
    const d = sub(p,scene.target);
    const padding = 1.12;
    return Math.max(Math.abs(dot(d,view.right))/aspect, Math.abs(dot(d,view.up))) *
      padding/FOV - dot(d,view.front);
  };
  return Math.max(scene.radius*1.15,
    scene.sample.length ? q(sorted(scene.sample.map(required)),.98) : 0,
    scene.centers.length ? q(sorted(scene.centers.map(required)),.997) : 0);
}

function screen(view, p) {
  const rel = sub(p,view.target);
  const z = dot(rel,view.front)+view.distance;
  if (z <= view.near || z > view.far) return null;
  const s = view.h/(2*FOV*z);
  return [view.w/2+dot(rel,view.right)*s,view.h/2-dot(rel,view.up)*s,z];
}

// All auxiliary geometry uses the same projection in WebGL and Canvas2D.
// The 28-byte floating point vertex can represent opacity gradients on lines.
function overlays(scene, world, view, options, selected) {
  const {grid:gridColor,path:pathColor,selected:focusColor}=view.palette;
  const grid = [], lines = [], markers = [], active = [], focus = [], hits = [];
  const vertex = (batch,p,c,a) => batch.push(...p,c[0]/255,c[1]/255,c[2]/255,a);
  function segment(batch,p,r,c,alpha,endAlpha=alpha) {
    vertex(batch,p,c,alpha);
    vertex(batch,r,c,endAlpha);
  }
  if (options.grid) {
    const edge = 16;
    for (const [a,b] of [[world.right,world.front],[world.front,world.right]]) {
      for (let i=1-edge; i<edge; i++) {
        const origin = add(world.ground,a,i*world.radius/4);
        const alpha = (i%4 ? .09 : .17) * (1-Math.abs(i)/edge);
        for (const sign of [-1,1]) {
          segment(grid,origin,add(origin,b,sign*world.radius*edge/4),gridColor,alpha,0);
        }
      }
    }
  }
  // Frustum density depends on the projected spacing, not a dataset name
  // or a fixed subsampling stride. Zooming in reveals additional cameras.
  const cells = new Map();
  const spacing = clamp(Math.min(view.w,view.h)/12,31,42);
  function place([x,y]) {
    const gx=Math.floor(x/spacing),gy=Math.floor(y/spacing);
    for (let j=gy-1; j<=gy+1; j++) {
      for (let i=gx-1; i<=gx+1; i++) {
        const near=cells.get(j*100000+i);
        if (near && near.some(([u,v]) => (x-u)**2+(y-v)**2 < spacing**2)) return false;
      }
    }
    const bucket = gy*100000+gx;
    if (!cells.has(bucket)) cells.set(bucket,[]);
    cells.get(bucket).push([x,y]);
    return true;
  }
  const current = scene.cameras.find(c=>c.id===selected);
  const focused = current && screen(view,current.center);
  if (focused) place(focused);
  const count = scene.cameras.length;
  const density = clamp(Math.sqrt(count*500/(view.w*view.h)),0,1);
  const diameter = 4-1.4*density;
  for (let i=0; i<count; i++) {
    const c = scene.cameras[i], point = screen(view,c.center);
    if (options.path && i) {
      const prev = scene.cameras[i-1];
      if (length(sub(c.center,prev.center)) <= world.maxGap) {
        segment(lines,prev.center,c.center,pathColor,(.43+.34*i/count)*(1-.37*density));
      }
    }
    if ((!options.path && !options.cameras) || !point) continue;
    const [x,y,z] = point;
    if (x < -60 || x > view.w+60 || y < -60 || y > view.h+60) continue;
    hits.push({frame:c.id,x,y,z});
    const hot = c.id===selected;
    const marked=options.marked?.has(c.id);
    if(marked){
      const u=2*FOV*z/view.h*7;
      const corners=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([dx,dy])=>
        add(add(c.center,view.right,u*dx),view.up,u*dy));
      for(let j=0;j<4;j++)segment(active,corners[j],corners[(j+1)%4],[246,68,87],1);
    }
    vertex(hot ? focus : markers,c.center,hot ? focusColor : pathColor,hot ? 1 : .9-.24*density);
    if(options.guidance?.has(c.id)){
      // A screen-sized diamond marks the registered point to return to.
      // The actual failed poses have no place in the map.
      const size=2*FOV*z/view.h*(hot?12:8);
      const corners=[add(c.center,view.up,size),add(c.center,view.right,size),
                     add(c.center,view.up,-size),add(c.center,view.right,-size)];
      for(let j=0;j<4;j++)segment(active,corners[j],corners[(j+1)%4],focusColor,.98);
    }
    if (!options.cameras) continue;
    // Show individual camera centers at every density. Sparsify only the
    // frustums in congested areas, without hiding the selected camera.
    if (!hot && !place(point)) continue;
    const unitsPerPixel=2*FOV*z/view.h;
    const width = hot ? clamp(world.radius*.053,unitsPerPixel*12,unitsPerPixel*28)
                      : clamp(world.radius*.027,unitsPerPixel*5,unitsPerPixel*10);
    const depth = width / Math.max(c.tanX,c.tanY);
    const aim = add(c.center,c.front,depth);
    const edge = (dx,dy) => add(add(aim,c.right,depth*c.tanX*dx),c.down,depth*c.tanY*dy);
    const corners = [edge(-1,-1),edge(1,-1),edge(1,1),edge(-1,1)];
    const line = (a,b) => segment(hot ? active : lines,a,b,hot ? focusColor : pathColor,hot ? 1 : .51-.19*density);
    for (let j=0; j<4; j++) {
      line(c.center,corners[j]);
      line(corners[j],corners[(j+1)%4]);
    }
    if (hot) {
      line(edge(-.35,-1),edge(0,-1.45));
      line(edge(0,-1.45),edge(.35,-1));
    }
  }
  return {grid,lines,markers,active,focus,hits,diameter};
}

const vertexShader = `
attribute vec3 position;
attribute vec4 rgba;
uniform vec3 target;
uniform mat3 orientation;
uniform vec4 projection;
uniform vec3 style;
uniform vec3 background;
varying mediump vec4 color;
void main(){
  vec3 v = orientation*(position-target);
  float depth = v.z + style.x;
  gl_Position = vec4(v.xy*projection.xy,depth*projection.z+projection.w,depth);
  gl_PointSize = style.y;
  color = rgba;
  if(style.z==1.0) {
    gl_PointSize *= clamp(sqrt(style.x/max(depth,0.001)),0.7,1.75);
    float fog = smoothstep(0.75,1.65,depth/style.x)*0.27;
    color = vec4(mix(rgba.rgb,background,fog),1.0);
  }
}`;

const fragmentShader = `
precision mediump float;
varying mediump vec4 color;
uniform bool dots;
void main(){
  vec4 c=color;
  if(dots) {
    float r=length(gl_PointCoord-0.5);
    if (r>0.5) discard;
    c.a*=1.0-smoothstep(0.30,0.50,r);
  }
  gl_FragColor=c;
}`;

class GPU {
  constructor(gl) {
    this.gl=gl;
    const program = gl.createProgram();
    for (const [kind, src] of [[gl.VERTEX_SHADER,vertexShader],[gl.FRAGMENT_SHADER,fragmentShader]]) {
      const shader=gl.createShader(kind);
      gl.shaderSource(shader,src);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(shader));
      }
      gl.attachShader(program,shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    this.program = program;
    this.points = gl.createBuffer();
    this.extras = gl.createBuffer();
    this.position = gl.getAttribLocation(program,'position');
    this.color = gl.getAttribLocation(program,'rgba');
    this.uniform = {};
    for (const name of ['target','orientation','projection','style','dots','background']) {
      this.uniform[name] = gl.getUniformLocation(program,name);
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    gl.enableVertexAttribArray(this.position);
    gl.enableVertexAttribArray(this.color);
  }

  load(scene) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER,this.points);
    gl.bufferData(gl.ARRAY_BUFFER,scene.bytes,gl.STATIC_DRAW);
  }

  draw(scene,view,overlay,size) {
    const gl = this.gl, u=this.uniform;
    gl.viewport(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight);
    gl.useProgram(this.program);
    if(this.palette!==view.palette){
      this.palette=view.palette;
      const rgb=this.palette.background.map(v=>v/255);
      gl.clearColor(...rgb,1);
      gl.uniform3fv(u.background,rgb);
    }
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const {right:r, up:t, front:f, near:n, far:z, distance:d, ratio} = view;
    gl.uniformMatrix3fv(u.orientation,false,[r[0],t[0],f[0],r[1],t[1],f[1],r[2],t[2],f[2]]);
    gl.uniform3fv(u.target,view.target);
    gl.uniform4f(u.projection, view.h/(view.w*FOV),1/FOV,(z+n)/(z-n),-2*z*n/(z-n));
    const extra = (batch,diameter=0) => {
      if (!batch.length) return;
      gl.bindBuffer(gl.ARRAY_BUFFER,this.extras);
      gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(batch),gl.STREAM_DRAW);
      gl.vertexAttribPointer(this.position,3,gl.FLOAT,false,28,0);
      gl.vertexAttribPointer(this.color,4,gl.FLOAT,false,28,12);
      gl.uniform3f(u.style,d,Math.max(1,diameter*ratio),0);
      gl.uniform1i(u.dots,diameter>0?1:0);
      gl.drawArrays(diameter>0?gl.POINTS:gl.LINES,0,batch.length/7);
    };
    gl.disable(gl.DEPTH_TEST);
    extra(overlay.grid);
    if (scene.points) {
      gl.enable(gl.DEPTH_TEST);
      gl.bindBuffer(gl.ARRAY_BUFFER,this.points);
      gl.vertexAttribPointer(this.position,3,gl.FLOAT,false,16,0);
      gl.vertexAttribPointer(this.color,4,gl.UNSIGNED_BYTE,true,16,12);
      gl.uniform3f(u.style,d,ratio*size,1);
      gl.uniform1i(u.dots,1);
      gl.drawArrays(gl.POINTS,0,scene.points);
      gl.disable(gl.DEPTH_TEST);
    }
    extra(overlay.lines);
    extra(overlay.markers,overlay.diameter);
    extra(overlay.active);
    extra(overlay.focus,10);
  }

  dispose() {
    const gl=this.gl;
    gl.deleteBuffer(this.points);
    gl.deleteBuffer(this.extras);
    gl.deleteProgram(this.program);
  }
}

/** CPU fallback for browsers with disabled hardware acceleration. */
class CanvasRenderer {
  constructor(ctx) { this.ctx=ctx; }
  load() {}
  draw(scene,view,overlay,size,moving) {
    const ctx=this.ctx, canvas=ctx.canvas, {width:w, height:h}=canvas;
    const {ratio, target, right, up, front, distance:d} = view;
    ctx.setTransform(ratio,0,0,ratio,0,0);
    const [bgR,bgG,bgB]=view.palette.background;
    ctx.fillStyle='rgb('+bgR+','+bgG+','+bgB+')';
    ctx.fillRect(0,0,view.w,view.h);
    function extras(data,diameter=0) {
      ctx.lineWidth=1;
      for (let i=0;i<data.length;i+=diameter ? 7 : 14) {
        let a=data.slice(i,i+3),b=data.slice(i+7,i+10);
        if (!diameter) {
          // Clip crossing segments before projection, notably the ground grid.
          const da=dot(sub(a,target),front)+d-view.near*1.01;
          const db=dot(sub(b,target),front)+d-view.near*1.01;
          if (da<0 && db<0) continue;
          if (da<0) a=add(b, sub(a,b), db/(db-da));
          if (db<0) b=add(a, sub(b,a), da/(da-db));
        }
        const p=screen(view,a);
        if (!p) continue;
        const color='rgba('+Math.round(255*data[i+3])+','+Math.round(255*data[i+4])+','+
          Math.round(255*data[i+5])+','+data[i+6]+')';
        ctx.beginPath();
        if (diameter) {
          ctx.fillStyle=color;
          ctx.arc(p[0],p[1],diameter/2,0,2*Math.PI);
          ctx.fill();
        } else {
          const end=screen(view,b);
          if (!end) continue;
          ctx.strokeStyle=color;
          ctx.moveTo(p[0],p[1]);
          ctx.lineTo(end[0],end[1]);
          ctx.stroke();
        }
      }
    }
    extras(overlay.grid);
    if (scene.points) {
      const pixels=ctx.getImageData(0,0,w,h), img=pixels.data;
      if (this.depth?.length!==w*h) this.depth=new Float32Array(w*h);
      const depth=this.depth;
      depth.fill(Infinity);
      const step=Math.max(1,Math.ceil(scene.points/(moving ? 65000 : 500000)));
      const focal=h/(2*FOV);
      const v=scene.vertices, b=scene.bytes;
      for (let i=0;i<scene.points;i+=step) {
        const x=v[4*i]-target[0],y=v[4*i+1]-target[1],z=v[4*i+2]-target[2];
        const dist=d+x*front[0]+y*front[1]+z*front[2];
        if (!(dist>view.near && dist<view.far)) continue;
        const u=Math.round(w/2+focal/dist*(x*right[0]+y*right[1]+z*right[2]));
        const v0=Math.round(h/2-focal/dist*(x*up[0]+y*up[1]+z*up[2]));
        const rad=Math.max(.55, size*.5*ratio*clamp(Math.sqrt(d/dist),.7,1.75));
        if (u < -rad || u > w+rad || v0 < -rad || v0 > h+rad) continue;
        const fog=clamp((dist/d-.75)*.3,0,.27);
        const r=bgR*fog+b[i*16+12]*(1-fog), g=bgG*fog+b[i*16+13]*(1-fog);
        const blue=bgB*fog+b[i*16+14]*(1-fog);
        for (let iy=Math.max(0,Math.ceil(v0-rad));iy<h && iy<=v0+rad;iy++) {
          for (let ix=Math.max(0,Math.ceil(u-rad));ix<w && ix<=u+rad;ix++) {
            const j=iy*w+ix;
            if (dist>=depth[j] || (ix-u)**2+(iy-v0)**2>rad*rad) continue;
            depth[j]=dist;
            img[j*4]=r;
            img[j*4+1]=g;
            img[j*4+2]=blue;
            img[j*4+3]=255;
          }
        }
      }
      ctx.putImageData(pixels,0,0);
    }
    extras(overlay.lines);
    extras(overlay.markers,overlay.diameter);
    extras(overlay.active);
    extras(overlay.focus,10);
  }
  dispose() { this.depth=null; }
}

export class SparseViewer {
  constructor(canvas, { onCamera,onPivot=()=>{},onOrbit,onView } = {}) {
    this.canvas=canvas;
    this.onView=onView;
    this.onCamera=onCamera;
    this.onPivot=onPivot;
    this.scene={points:0,cameras:[],slots:[],bytes:new Uint8Array()};
    this.selected=-1;
    this.options={size:2.4,cameras:true,path:true,grid:true,theme:'dark'};
    this.hits=[];
    this.listeners=new AbortController();
    const attrs={antialias:true,alpha:false,depth:true};
    const gl=canvas.getContext('webgl',attrs);
    if (gl) {
      this.renderer=new GPU(gl);
      canvas.addEventListener('webglcontextlost',e=>{
        e.preventDefault();
        this.lost=true;
      },{signal:this.listeners.signal});
      canvas.addEventListener('webglcontextrestored',()=>{
        this.lost=false;
        this.renderer=new GPU(gl);
        this.renderer.load(this.scene);
        this.schedule();
      },{signal:this.listeners.signal});
    } else {
      this.renderer=new CanvasRenderer(canvas.getContext('2d',{alpha:false,willReadFrequently:true}));
    }
    this.gesture=new Gestures(canvas,{
      onOrbit,
      look:(dx,dy)=>{
        const k=1.9/Math.max(1,canvas.clientWidth,canvas.clientHeight);
        this.fly(0,0,0,dx*k,-dy*k);
      },
      captureOrbit:()=>({axes:this.axes,target:this.target,distance:this.distance}),
      rotate:(start,to)=>{
        this.axes=trackball(start.axes,start.box,start.from,to);
        this.target=start.target;
        this.distance=start.distance;
        this.interact();
        return this.axes;
      },
      pan:(dx,dy)=>{
        const view=this.axes;
        const factor=this.distance*2*FOV/Math.max(1,canvas.clientHeight);
        this.target=add(add(this.target,view.right,-dx*factor),view.up,dy*factor);
        this.interact();
      },
      scale:(factor,e)=>this.zoomBy(factor,e),
      tap:e=>{
        const frame=this.pick(e);
        clearTimeout(this.tapTimer);
        if (frame!==null) {
          // A double click over a camera frustum should focus the cloud.
          this.tapTimer=setTimeout(()=>{
            if (!this.enabled || !this.frameIds.includes(frame)) return;
            this.select(frame);
            this.onCamera?.(frame);
          },280);
        }
      },
      hover:e=>this.pick(e)!==null,
      focus:e=>this.focus(e),
      end:()=>this.flush()
    });
    if (globalThis.ResizeObserver) {
      this.observer=new ResizeObserver(()=>this.resize());
      this.observer.observe(canvas);
    }
    this.reset();
  }

  get enabled() { return this.gesture.enabled; }
  set enabled(value) {
    if (!value) clearTimeout(this.tapTimer);
    this.gesture.enabled=value;
    if (value) this.resize();
  }
  get frameIds() { return this.scene.slots; }
  get pointCount() { return this.scene.points; }

  load(arrayBuffer, {preserve=false} = {}) {
    const buffer=ArrayBuffer.isView(arrayBuffer)
      ? arrayBuffer.buffer.slice(arrayBuffer.byteOffset,arrayBuffer.byteOffset+arrayBuffer.byteLength)
      : arrayBuffer;
    const scene=parse(buffer);
    const keepView=preserve && this.userView && (this.scene.points || this.frameIds.length);
    this.scene=scene;
    this.hits=[];
    if (!preserve || !this.frameIds.includes(this.selected)) this.selected=-1;
    if (!this.lost) this.renderer.load(scene);
    if (!keepView) this.reset();
    else this.schedule();
    return this;
  }

  setOptions({size,cameras,path,grid,theme}={}) {
    if (theme==='light'||theme==='dark') this.options.theme=theme;
    if (Number.isFinite(size)) this.options.size=clamp(size,.5,14);
    if (cameras!==undefined) this.options.cameras=!!cameras;
    if (path!==undefined) this.options.path=!!path;
    if (grid!==undefined) this.options.grid=!!grid;
    this.schedule();
  }

  select(frameId) {
    this.selected=frameId;
    this.schedule();
  }

  markCameras(frameIds) {
    this.options.marked=new Set(frameIds);
    this.schedule();
  }

  // Use projected centers, including cameras whose frustums were thinned.
  camerasInBox(x0,y0,x1,y1) {
    const left=Math.min(x0,x1),top=Math.min(y0,y1);
    const right=Math.max(x0,x1),bottom=Math.max(y0,y1);
    return this.hits.filter(p=>p.x>=left&&p.x<=right&&p.y>=top&&p.y<=bottom).map(p=>p.frame);
  }

  setGuidance(frameIds) {
    const prev=this.options.guidance;
    if(prev?.size===frameIds.length && frameIds.every(id=>prev.has(id)))return;
    this.options.guidance=new Set(frameIds);
    this.schedule();
  }

  pick(e) {
    const bounds=this.canvas.getBoundingClientRect();
    const x=e.clientX-bounds.left,y=e.clientY-bounds.top;
    let best=(e.pointerType==='touch'?19:10)**2, chosen=null;
    for (const hit of this.hits) {
      const dist=(hit.x-x)**2+(hit.y-y)**2;
      if (dist<best || (dist===best && chosen && hit.z<chosen.z)) {
        best=dist;
        chosen=hit;
      }
    }
    return chosen?.frame??null;
  }

  focus(e) {
    clearTimeout(this.tapTimer);
    const box=imageBox(this.canvas), {right,up,front}=this.axes;
    const x=e.clientX-box.left-box.width/2, y=box.height/2-e.clientY+box.top;
    const focal=box.height/(2*FOV);
    const eye=add(this.target,front,-this.distance), v=this.scene.vertices;
    // Match the preview projection. Among dots covering the same pixel
    // choose the frontmost. Allow a small snap radius for sparse regions.
    let hit=-1,best=e.pointerType==='touch'?18:10,depth=Infinity;
    for (let i=0; i<this.scene.points*4; i+=4) {
      const a=v[i]-eye[0],b=v[i+1]-eye[1],c=v[i+2]-eye[2];
      const z=a*front[0]+b*front[1]+c*front[2];
      if (!(z>this.distance*.001 && z<this.distance+this.world.radius*80)) continue;
      const u=(a*right[0]+b*right[1]+c*right[2])*focal/z;
      const w=(a*up[0]+b*up[1]+c*up[2])*focal/z;
      if (Math.abs(u)>box.width*.5 || Math.abs(w)>box.height*.5 ||
          Math.abs(u-x)>12+best || Math.abs(w-y)>12+best) continue;
      const r=.5*this.options.size*clamp(Math.sqrt(this.distance/z),.7,1.75);
      const err=Math.max(0,Math.hypot(u-x,w-y)-r);
      if (err<best || (err===best && z<depth)) {best=err;hit=i;depth=z}
    }
    if (hit<0) {this.onPivot('miss');return}
    this.gesture.endOrbit();
    this.target=[v[hit],v[hit+1],v[hit+2]];
    // The camera translates in the image plane without changing its axes.
    this.distance=depth;
    this.userView=this.focused=true;
    this.flush();
    this.onPivot('hit');
  }
  fly(x,y,z,yaw,pitch,roll=0) {
    this.gesture.endOrbit();
    const d=this.distance;
    const prev=this.axes;
    this.axes=look(prev,yaw,pitch,roll);
    const {front,right,up}=this.axes;
    // Free-look rotates the view about the eye, not around the orbit target.
    const eye=add(this.target,prev.front,-d);
    this.target=add(add(add(eye,front,d*(1+z)),right,x*d),up,y*d);
    this.interact();
  }

  zoomBy(factor,event) {
    if (!(factor>0) || !Number.isFinite(factor)) return;
    this.gesture.endOrbit();
    const before=this.distance;
    this.distance=clamp(this.distance/factor, this.world.radius*.008,this.world.radius*100);
    if (event && !this.focused) {
      const [x,y]=cursor(imageBox(this.canvas),event);
      const {right,up}=this.axes;
      const k=2*FOV*(before-this.distance);
      this.target=add(add(this.target,right,x*k*this.aspect),up,y*k);
    }
    this.interact();
    if (!event) this.flush();
  }

  flush() {
    this.moving=false;
    this.schedule();
  }

  interact() {
    this.userView=true;
    this.moving=true;
    this.schedule();
  }

  reset() {
    this.gesture.endOrbit();
    clearTimeout(this.tapTimer);
    this.userView=this.moving=this.focused=false;
    this.world=estimate(this.scene);
    this.axes=look(this.world,-.30,-.38);
    this.target=this.world.target.slice();
    this.resize();
  }

  resize() {
    const w=this.canvas.clientWidth, h=this.canvas.clientHeight;
    this.aspect=w && h ? w/h : 1;
    if (!this.userView) {
      this.distance=fitDistance(this.world,this.axes,this.aspect);
    }
    this.schedule();
  }

  schedule() {
    if (this.raf || this.disposed || this.lost || !this.enabled) return;
    this.raf=requestAnimationFrame(()=>{
      this.raf=0;
      if (!this.disposed && this.enabled && !this.lost) this.draw();
    });
  }

  draw() {
    const canvas=this.canvas, w=canvas.clientWidth,h=canvas.clientHeight;
    if (!w || !h) return;
    const maxPixels=this.renderer instanceof GPU ? 5500000 : 1700000;
    const ratio=Math.min(2,globalThis.devicePixelRatio||1,Math.sqrt(maxPixels/(w*h)));
    const pixelW=Math.max(1,Math.round(w*ratio)),pixelH=Math.max(1,Math.round(h*ratio));
    if (canvas.width!==pixelW || canvas.height!==pixelH) {
      canvas.width=pixelW;
      canvas.height=pixelH;
    }
    const {distance,target}=this, world=this.world;
    const view={
      ...this.axes,target,distance,w,h,ratio,palette:palettes[this.options.theme],
      near:distance*.001, far:distance+world.radius*80
    };
    const overlay=overlays(this.scene,world,view,this.options,this.selected);
    this.hits=overlay.hits;
    this.renderer.draw(this.scene,view,overlay,this.options.size,this.moving);
    this.onView?.(this.axes);
  }

  dispose() {
    this.disposed=true;
    clearTimeout(this.tapTimer);
    this.observer?.disconnect();
    this.listeners.abort();
    this.gesture.dispose();
    if (this.raf) cancelAnimationFrame(this.raf);
    this.renderer.dispose();
    this.hits=[];
    this.scene=this.world=null;
  }
}
