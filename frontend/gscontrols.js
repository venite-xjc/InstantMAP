/** Pointer interaction shared by the point cloud and the remote Gaussian renderer. */
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const blocked = e => e.target.closest?.('button,select,input,a,textarea,[contenteditable=true]');
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

// Use the area of the rendered picture for pointer math. A letterboxed
// landscape camera can occupy less than half of a tall preview.
export function imageBox(el) {
  const box=el.getBoundingClientRect();
  const width=box.width||1, height=box.height||1;
  if (!el.naturalWidth || !el.naturalHeight) return {left:box.left,top:box.top,width,height};
  const k=Math.min(width/el.naturalWidth,height/el.naturalHeight);
  const w=el.naturalWidth*k, h=el.naturalHeight*k;
  return {left:box.left+(width-w)/2,top:box.top+(height-h)/2,width:w,height:h};
}

// Normalized image coordinates. Positive y means up, the center is (0,0).
export function cursor(box, event) {
  if (!event) return [0,0];
  return [clamp((event.clientX-box.left)/box.width-.5,-.5,.5),
          clamp(.5-(event.clientY-box.top)/box.height,-.5,.5)];
}

export class Gestures {
  constructor(element, actions) {
    this.el = element;
    this.actions = actions;
    this.fingers = new Map();
    this.listeners = new AbortController();
    this.original = { cursor: element.style.cursor, touchAction: element.style.touchAction };
    const on = (type, fn) => element.addEventListener(type, fn, {
      passive: false, signal: this.listeners.signal
    });
    on('pointerdown', e => this.down(e));
    on('pointermove', e => this.move(e));
    for (const type of ['pointerup','pointercancel','lostpointercapture']) on(type, e => this.up(e));
    const opts = {signal:this.listeners.signal};
    window.addEventListener('blur', () => this.cancel(), opts);
    document.addEventListener('visibilitychange', () => this.cancel(), opts);
    on('wheel', e => {
      if (!this.enabled || blocked(e) || e.metaKey) return;
      e.preventDefault();
      const px = e.deltaY * [1, 16, element.clientHeight][e.deltaMode];
      if (!Number.isFinite(px) || px === 0) return;
      // Trackpad pinches arrive as small ctrl+wheel deltas.
      this.focus();
      actions.scale(Math.exp(-clamp(px * (e.ctrlKey ? .009 : .00155), -.36, .36)), e);
      clearTimeout(this.timer);
      this.timer = setTimeout(() => actions.end?.(), 125);
    });
    on('dblclick', e => {
      if (!this.enabled || blocked(e) || e.button>0 || this.moved) return;
      e.preventDefault();
      this.focus();
      actions.focus?.(e);
    });
    on('contextmenu', e => {
      if (this.enabled && !blocked(e)) e.preventDefault();
    });
    on('dragstart', e => {
      if (this.enabled && !blocked(e)) e.preventDefault();
    });
    this.enabled = true;
  }

  focus() {
    const viewport=this.el.closest?.('[data-navigation]');
    if (viewport && viewport.ownerDocument.activeElement!==viewport) viewport.focus({preventScroll:true});
  }

  get enabled() { return this._enabled; }
  set enabled(value) {
    this._enabled = !!value;
    if (value) {
      this.el.style.touchAction = 'none';
      this.el.style.cursor = 'grab';
    } else {
      this.cancel();
      Object.assign(this.el.style, this.original);
    }
  }

  // A single drag has one reference pose and one projection, even if a new
  // preview JPEG with slightly different dimensions arrives mid-drag.
  beginOrbit(from) {
    this.anchor = {from,box:imageBox(this.el),...this.actions.captureOrbit()};
  }

  orbit(to) {
    const axes = this.actions.rotate(this.anchor,to);
    this.orbiting = true;
    this.actions.onOrbit?.(axes,this.anchor.box,this.anchor.from,this.anchor.axes);
  }

  endOrbit() {
    this.anchor = null;
    if (!this.orbiting) return;
    this.orbiting = false;
    this.actions.onOrbit?.(null);
  }

  cancel() {
    this.endOrbit();
    if (!this.enabled) clearTimeout(this.timer);
    if (!this.fingers.size) return;
    for (const id of this.fingers.keys()) {
      if (this.el.hasPointerCapture?.(id)) this.el.releasePointerCapture(id);
    }
    this.fingers.clear();
    this.el.style.cursor = 'grab';
    if (this.enabled && this.moved) this.actions.end?.();
  }

  down(e) {
    if (!this.enabled || blocked(e) || this.fingers.size >= 2 || e.button > 2) return;
    clearTimeout(this.timer);
    this.focus();
    const point = { x: e.clientX, y: e.clientY };
    if (!this.fingers.size) {
      this.start = point;
      this.pan = e.button === 1 || e.button === 2 || e.shiftKey;
      this.look = e.altKey && !this.pan;
      this.moved = false;
      if (!this.pan && !this.look) this.beginOrbit(point);
    } else {
      this.endOrbit();
      this.moved = true;
    }
    this.fingers.set(e.pointerId, point);
    this.el.setPointerCapture?.(e.pointerId);
    this.el.style.cursor = 'grabbing';
    e.preventDefault();
  }

  move(e) {
    if (!this.enabled) return;
    const last = this.fingers.get(e.pointerId);
    if (!last) {
      if (!this.fingers.size && e.pointerType !== 'touch' && this.actions.hover) {
        this.el.style.cursor = this.actions.hover(e) ? 'pointer' : 'grab';
      }
      return;
    }
    const next = { x: e.clientX, y: e.clientY };
    if (!this.moved && distance(this.start, next) < 3) return;
    this.moved = true;
    this.fingers.set(e.pointerId, next);
    const dx = next.x - last.x, dy = next.y - last.y;
    if (this.fingers.size === 2) {
      const [a,b] = this.fingers.values();
      const pivot = a === next ? b : a;
      const before = distance(pivot, last), after = distance(pivot, next);
      if (before > 4 && after > 4) this.actions.scale(after / before,
        {clientX:(pivot.x+last.x)/2,clientY:(pivot.y+last.y)/2});
      this.actions.pan(dx / 2, dy / 2);
    } else if (this.pan || e.shiftKey) {
      this.endOrbit();
      this.actions.pan(dx,dy);
    } else if (this.look) {
      this.actions.look(dx,dy);
    } else {
      // Coming back from a pan or pinch starts a new orbit at the
      // current pose, without undoing that separate operation.
      if (!this.anchor) this.beginOrbit(last);
      this.orbit(next);
    }
  }

  up(e) {
    const last = this.fingers.get(e.pointerId);
    if (!this.fingers.delete(e.pointerId) || this.fingers.size) return;
    if (e.type==='pointerup' && this.orbiting && Number.isFinite(e.clientX) &&
        Number.isFinite(e.clientY) && (last.x!==e.clientX || last.y!==e.clientY)) {
      this.orbit({x:e.clientX,y:e.clientY});
    }
    this.endOrbit();
    this.el.style.cursor = 'grab';
    if (this.moved) this.actions.end?.();
    else if (e.type === 'pointerup' && !this.pan) this.actions.tap?.(e);
  }

  dispose() {
    this.listeners.abort();
    this.enabled = false;
  }
}

const navigationKeys = new Set([
  'KeyW','KeyA','KeyS','KeyD','KeyQ','KeyE','KeyI','KeyK','KeyJ','KeyL','KeyU','KeyO'
]);
const editable = el => el?.isContentEditable ||
  el?.closest?.('dialog,input,select,textarea,[role="textbox"],[role="slider"],[contenteditable="true"]');

/** Continuous motion, independent of key repeat rate and render latency. */
export class CameraKeys {
  constructor({current, ready, start, next, help, exit, rates=()=>({move:1,turn:1})}) {
    this.current=current;
    this.ready=ready;
    this.start=start;
    this.rates=rates;
    this.keys=new Set();
    this.events=new AbortController();
    const opts={signal:this.events.signal};
    document.addEventListener('keydown',e=>{
      if (e.defaultPrevented || e.isComposing || editable(e.target) ||
          document.querySelector('dialog[open]')) return;
      if (e.metaKey || e.ctrlKey || e.altKey) {
        this.stop();
        return;
      }
      if (e.code==='Escape') {this.stop();exit();return}
      if (e.key==='?') {e.preventDefault();this.stop();if (!e.repeat) help();return}
      if (!this.ready()) return;
      this.fast=e.shiftKey;
      if (['KeyR','BracketLeft','BracketRight'].includes(e.code)) {
        e.preventDefault();
        if (e.repeat) return;
        this.stop();this.start();
        if (e.code==='KeyR') this.current().reset();
        else next(e.code==='BracketLeft'?-1:1);
        return;
      }
      if (!navigationKeys.has(e.code)) return;
      e.preventDefault();
      if (e.repeat || this.keys.has(e.code)) return;
      this.keys.add(e.code);
      if (this.keys.size===1) {
        this.start();
        this.owner=this.current();
        this.previous=performance.now()-1000/60;
        this.tick();
      }
    },opts);
    document.addEventListener('keyup',e=>{
      this.fast=e.shiftKey;
      if (this.keys.delete(e.code) && !this.keys.size) this.stop();
    },opts);
    document.addEventListener('focusin',e=>{if (editable(e.target)) this.stop()},opts);
    window.addEventListener('blur',()=>this.stop(),opts);
    document.addEventListener('visibilitychange',()=>this.stop(),opts);
  }

  tick() {
    if (!this.keys.size || !this.ready() || this.current()!==this.owner ||
        editable(document.activeElement) || document.querySelector('dialog[open]')) {
      this.stop();
      return;
    }
    const now=performance.now();
    const seconds=clamp((now-this.previous)/1000,0,.06);
    this.previous=now;
    const axis=(plus,minus)=>Number(this.keys.has(plus))-Number(this.keys.has(minus));
    const x=axis('KeyD','KeyA'), y=axis('KeyE','KeyQ'), z=axis('KeyW','KeyS');
    const rates=this.rates();
    const speed=seconds*(this.fast ? 1.25 : .36)*rates.move/Math.max(1,Math.hypot(x,y,z));
    const turn=seconds*(this.fast ? 1.6 : .82)*rates.turn;
    this.owner.fly(x*speed,y*speed,z*speed,
      axis('KeyL','KeyJ')*turn,axis('KeyI','KeyK')*turn,axis('KeyO','KeyU')*turn);
    this.raf=requestAnimationFrame(()=>this.tick());
  }

  stop() {
    this.keys.clear();
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf=0;
    const owner=this.owner;
    this.owner=null;
    if (owner?.enabled) owner.flush();
  }
  dispose() { this.stop();this.events.abort(); }
}

const DEG=180/Math.PI;
const shifted=(v,a,d)=>v.map((x,i)=>x+a[i]*d);

const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit=v=>{const n=Math.hypot(...v);return v.map(x=>x/n)};
const mix=(a,b,c,s)=>a.map((x,i)=>c*x+s*b[i]);

// right, -up and front form a right-handed camera frame. Keeping the axes
// directly avoids an Euler pole during a continuous upside-down orbit.
function frame(front,right) {
  front=unit(front);
  const up=unit(cross(right,front));
  return {right:cross(front,up),up,front};
}

export function look({right,up,front},yaw,pitch,roll=0) {
  const forward=mix(front,right,Math.cos(yaw),Math.sin(yaw));
  const side=mix(right,front,Math.cos(yaw),-Math.sin(yaw));
  const top=mix(up,forward,Math.cos(pitch),-Math.sin(pitch));
  return frame(mix(forward,up,Math.cos(pitch),Math.sin(pitch)),
               mix(side,top,Math.cos(roll),-Math.sin(roll)));
}

// Rotate the camera frame by the shortest arc from a to b. Points sampled on
// the near half of the ball cannot be antipodal.
function swing(view,a,b) {
  const v=cross(a,b),k=1/Math.max(1e-12,1+dot(a,b));
  const rotate=p=>{
    const z=cross(v,p);
    return shifted(shifted(p,z,1),cross(v,z),k);
  };
  return frame(rotate(view.front),rotate(view.right));
}

const ballRadius=box=>Math.max(1,Math.min(box.width,box.height)*.5);
export function trackball(view,box,from,to) {
  if (from.x===to.x && from.y===to.y) return view;
  // Sphere with a tangent hyperbolic skirt. Drags beyond the silhouette
  // still rotate smoothly. A tangential drag near its edge produces roll.
  const radius=ballRadius(box);
  const project=p=>{
    const x=(p.x-box.left-box.width*.5)/radius;
    const y=(box.top+box.height*.5-p.y)/radius;
    const r2=x*x+y*y;
    const z=r2<=.5?Math.sqrt(1-r2):.5/Math.sqrt(r2);
    return unit(view.right.map((r,i)=>r*x+view.up[i]*y-view.front[i]*z));
  };
  // Inverse of the object's rotation, because we move the eye instead.
  return swing(view,project(to),project(from));
}

const initialView=()=>({right:[1,0,0],up:[0,-1,0],front:[0,0,1]});

// Keep the original pivot fixed. Using the difference of the two front
// vectors also restores the exact eye when the pointer returns to the press.
function gaussianOrbit(start,to) {
  const {axes,eye,distance,from,box}=start;
  const at=point=>{
    const view=trackball(axes,box,from,point);
    const position=eye.map((x,i)=>x+distance*(axes.front[i]-view.front[i]));
    return {axes:view,eye:position};
  };
  const pose=at(to);
  const valid=p=>p.eye.every(x=>Math.abs(x)<=32);
  if (valid(pose)) return pose;
  // Resolve the renderer's offset limit along the chord from the press,
  // so even the limiting pose is independent of any intermediate events.
  let lo=0,hi=1,best=start;
  for (let i=0;i<18;i++) {
    const t=(lo+hi)/2;
    const p=at({x:from.x+(to.x-from.x)*t,y:from.y+(to.y-from.y)*t});
    if (valid(p)) {lo=t;best=p} else hi=t;
  }
  return best;
}

// Show the rotation relative to this press, independent of the scene's
// world axes. Only the three great circles change while the pointer moves.
export function createOrbitGuide(guide,box,from,initialAxes) {
  const basis=look(initialAxes,.57,-.43);
  const normals=[basis.right,basis.up,basis.front];
  // The rim marks the transition from sphere to hyperbolic skirt.
  guide.style.width=(2*ballRadius(box)*Math.SQRT1_2)+'px';
  const marker=guide.querySelector('.dragOrigin');
  const dx=from.x-box.left-box.width/2,dy=from.y-box.top-box.height/2;
  marker.hidden=Math.hypot(dx,dy)<20;
  marker.style.left='calc(50% + '+dx+'px)';
  marker.style.top='calc(50% + '+dy+'px)';
  const rings=guide.querySelectorAll('g');
  return axes=>normals.forEach((n,i)=>{
    // Orthographic projection of a circle normal to n. The major axis is
    // perpendicular to its screen normal. Depth selects the visible half.
    const x=dot(n,axes.right),y=-dot(n,axes.up),z=dot(n,axes.front);
    const ring=rings[i], ry=100*Math.abs(z);
    ring.setAttribute('transform','rotate('+Math.atan2(-x,y)*DEG+')');
    const arc=sweep=>'M100 0 A100 '+ry+' 0 0 '+sweep+' -100 0';
    ring.firstElementChild.setAttribute('d',arc(z>=0?0:1));
    ring.lastElementChild.setAttribute('d',arc(z>=0?1:0));
  });
}

/** Camera positions use the training camera's right/down/forward coordinates
 * and its reference scene depth. Both render and pick share this convention.
 */
export class GSControls {
  constructor(element,{request,frame=-1,pick,onPivot=()=>{},onOrbit}) {
    this.request=request;
    this.pick=pick;
    this.onPivot=onPivot;
    this.sequence=0;
    this.el=element;
    this.frame=frame;
    this.tanX=.6;
    this.gesture=new Gestures(element,{
      onOrbit,
      look:(dx,dy)=>{
        const b=imageBox(element);
        const k=1.9/Math.max(b.width,b.height);
        this.fly(0,0,0,dx*k,-dy*k);
      },
      captureOrbit:()=>({axes:this.axes,eye:this.eye,distance:this.distance,moved:this.moved}),
      rotate:(start,to)=>{
        const pose=gaussianOrbit(start,to);
        this.axes=pose.axes;
        this.eye=pose.eye;
        this.changed(start.moved || this.axes!==start.axes);
        return this.axes;
      },
      pan:(dx,dy)=>{
        const k=2*this.tanX*this.distance/imageBox(element).width;
        this.translate(-dx*k,dy*k,0);
        this.changed();
      },
      scale:(factor,event)=>this.zoomBy(factor,event),
      focus:e=>this.focus(e),
      end:()=>this.flush()
    });
    this.reset(false);
  }

  get enabled() { return this.gesture.enabled; }
  set enabled(value) {
    if (!value) { this.sequence++;this.cancel() }
    this.gesture.enabled=value;
  }
  lens({width:w,height:h,fov,intrinsics}) {
    // The live renderer reports the rectified horizontal field of view.
    if (fov>0 && fov<180) {this.tanX=Math.tan(.5*fov/DEG);return}
    if (!intrinsics || !(w>0 && h>0)) return;
    const [f,cx,cy,k]=intrinsics;
    const mx=Math.min(cx,w-cx)-.5,my=Math.min(cy,h-cy)-.5;
    if (!(f>0 && mx>0 && my>0 && Number.isFinite(k))) return;
    // Same centered SIMPLE_RADIAL projection as shared_rgb.camera_focal.
    const x=(w-1)/2,y=(h-1)/2;
    this.tanX=.5*w/(f*Math.max(1,x/mx,y/my)*(1+Math.max(0,k)*(x*x+y*y)/(f*f)));
  }

  params() {
    const p={frame:this.frame};
    if (this.moved) {
      const {right,up,front}=this.axes;
      p.eye=this.eye.slice();
      p.axes=[...right,...up.map(v=>-v),...front];
    }
    return p;
  }
  basis() { return this.axes; }

  async focus(event) {
    if (!this.pick || !this.enabled) return;
    const b=imageBox(this.el);
    const u=(event.clientX-b.left)/b.width,v=(event.clientY-b.top)/b.height;
    if (!(u>=0 && u<=1 && v>=0 && v<=1)) {this.onPivot('miss');return}
    const seq=++this.sequence;
    this.onPivot('waiting');
    try {
      const hit=await this.pick({...this.params(),pick:[u,v]});
      if (seq!==this.sequence || !this.enabled) return;
      if (!hit || hit.frame!==this.frame || !(hit.depth>0) ||
          hit.ray?.length!==3 || !hit.ray.every(Number.isFinite)) {
        this.onPivot('miss');
        return;
      }
      const [x,y]=hit.ray;
      const {right,up}=this.axes;
      // Center by translating parallel to the image. Keep the original
      // orientation, scale and roll. The picked surface sets the sphere radius.
      const d=hit.depth;
      const eye=shifted(shifted(this.eye,right,x*d),up,-y*d);
      if (!Number.isFinite(d) || d<.0001 || d>32 || eye.some(v=>Math.abs(v)>32)) {
        this.onPivot('miss');return;
      }
      this.gesture.endOrbit();
      this.eye=eye;
      this.distance=d;
      this.focused=true;
      this.changed();
      this.flush();
      this.onPivot('hit');
    } catch(e) {
      if (seq===this.sequence) this.onPivot('failed',e);
    }
  }
  translate(x,y,z) {
    const {right,up,front}=this.axes;
    this.eye=shifted(shifted(shifted(this.eye,right,x),up,y),front,z);
  }
  fly(x,y,z,yaw,pitch,roll=0) {
    this.gesture.endOrbit();
    this.axes=look(this.axes,yaw,pitch,roll);
    this.translate(x*this.distance,y*this.distance,z*this.distance);
    this.changed();
  }
  zoomBy(factor,event) {
    if (!(factor>0 && Number.isFinite(factor))) return;
    this.gesture.endOrbit();
    const box=imageBox(this.el),[x,y]=cursor(box,this.focused?null:event);
    const d=clamp(this.distance/factor,Math.min(.035,this.distance),Math.max(12,this.distance));
    const delta=this.distance-d;
    const k=2*this.tanX*delta;
    this.translate(x*k,y*k*box.height/box.width,delta);
    this.distance=d;
    this.changed();
    if (!event) this.flush();
  }
  changed(moved=true) {
    this.sequence++;this.moved=moved;
    this.eye=this.eye.map(x=>clamp(x,-32,32));
    if (!this.raf) this.raf=requestAnimationFrame(()=>{
      this.raf=0;
      if (this.enabled) this.request(this.params(),true);
    });
  }
  cancel() {
    clearTimeout(this.gesture.timer);
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf=0;
  }
  flush(notify=true) {
    this.cancel();
    if (notify && this.enabled) this.request(this.params(),false);
  }
  select(frame,{reset=true,notify=true}={}) {
    if (!Number.isSafeInteger(frame) || frame < -1 || frame > 2147483647) {
      throw new RangeError('Invalid camera ID');
    }
    this.frame=frame;
    if (reset) this.reset(notify);
    else this.flush(notify);
  }
  reset(notify=true) {
    this.gesture.endOrbit();
    this.eye=[0,0,0];
    this.distance=1;
    this.sequence++;this.axes=initialView();
    this.moved=this.focused=false;
    this.flush(notify);
  }
  dispose() {
    this.cancel();
    this.gesture.dispose();
  }
}
