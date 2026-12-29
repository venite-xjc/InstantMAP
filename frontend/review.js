// Scores, selections and projected camera centers share the renderer frame ID.
// Timeline positions are display-only and can change after relocalization.
const $=id=>document.getElementById(id);
const format=(v,d)=>Number.isFinite(v)?v.toFixed(d):'–';
const setText=(node,s)=>{if(node.textContent!==s)node.textContent=s};
const visible=(id,value)=>{$(id).hidden=!value};

export function createReview({viewer,tr,toast,dialog,action,tag,modal,stop,state,inspect,ensureCameras,request,exclude}){
  const canvas=$('curves'),box=$('cameraPicker'),rect=$('cameraRect');
  const retained=new Map();
  const limits={psnr:'25',ssim:'0.80',rule:'any'};
  let wasPending=false;
  let identity='',generation=0,refresh,scheduled=0,active=false,drag,loading=false,sending=false;
  let marked=new Set(),excluded=new Set(),scores=new Map(),response=null,lastIds=[],offlineInput='';
  const selected=()=>state().ids.filter(f=>marked.has(f)&&!excluded.has(f));
  const rows=()=>state().ids.map((id,index)=>({id,index,...scores.get(id)}));
  function payload(s){
    return s.online?s.target:{serial:s.serial,...(offlineInput?{input:offlineInput}:{})};
  }
  function hint(i){
    const id=state().ids[i],v=scores.get(id);
    const label=tr('camera')+' '+(i+1);
    return [label,v?'PSNR '+format(v.psnr,2)+' dB · SSIM '+format(v.ssim,3):'',
      marked.has(id)?tr('marked'):excluded.has(id)?tr('excludedAlready'):''].filter(Boolean).join(' · ');
  }
  function loadLater(ms){
    clearTimeout(refresh);
    refresh=setTimeout(load,ms);
  }
  async function load(){
    const s=state(),version=generation;
    if(!active||loading||!s.ready||s.key!==identity)return;
    loading=true;
    try{
      const r=await request(s.online,'view_quality',payload(s));
      if(version!==generation)return;
      response=r;
      scores=new Map((r.scores||[]).filter(v=>Number.isInteger(v.frame)&&Number.isFinite(v.psnr)&&Number.isFinite(v.ssim)).map(v=>[v.frame,v]));
      excluded=new Set(r.excluded||[]);
      for(const id of excluded)marked.delete(id);
      if(s.streaming||r.pending||s.qualityPending)loadLater(s.streaming?1650:800);
    }catch{
      if(version!==generation)return;
      response={failed:true};
      if(s.streaming||state().busy)loadLater(1000);
    }finally{
      if(version===generation){loading=false;updateMarks();sync()}
    }
  }
  // A path left in the setup form may belong to a different scene. Relink
  // only after the user has explicitly selected a replacement for this one.
  function sourceChanged(){
    const s=state();
    if(!active||s.online||!s.ready||!s.input||response?.reason!=='missing_inputs')return;
    offlineInput=s.input;
    generation++;loading=false;
    loadLater(0);
  }
  function updateMarks(){
    viewer.markCameras([...marked,...excluded]);
    plot();
  }
  function canEdit(s){
    return !!response?.can_exclude&&!s.busy&&!sending;
  }
  function overview(s){
    const show=!s.online&&s.gaussians&&scores.size>0;
    visible('offlineQuality',show);
    if(!show)return;
    const source=response?.source;
    const sampled=source==='training_rgb',mixed=source==='mixed';
    setText($('qualityOrigin'),tr(sampled?'trainQuality':mixed?'mixedQuality':'finalQuality'));
    $('offlineQuality').title=tr(sampled?'trainSource':mixed?'mixedSource':'scoreHint');
    const valid=s.ids.map(id=>scores.get(id)).filter(Boolean);
    const mean=k=>valid.length?valid.reduce((sum,v)=>sum+v[k],0)/valid.length:null;
    setText($('meanPsnr'),format(mean('psnr'),2)+' dB');
    setText($('meanSsim'),format(mean('ssim'),3));
    setText($('scoreCoverage'),valid.length+' / '+s.ids.length);
  }
  function sync(){
    const s=state(),enabled=s.ready&&!!s.supported&&s.ids.length>0;
    if(!enabled||s.key!==identity){
      if(active){
        endBox();
        active=false;clearTimeout(refresh);generation++;
        viewer.markCameras([]);
      }
      if(!enabled){
        for(const id of ['reviewScores','markFrame','boxSelect','clearSelection','excludeViews','reviewHelp','offlineQuality'])visible(id,false);
        setText($('qualityState'),'');setText($('curveNote'),tr('noScores'));
        setText($('viewPsnr'),'–');setText($('viewSsim'),'–');
        canvas.hidden=true;
        return;
      }
    }
    if(!active){
      identity=s.key;active=true;wasPending=false;
      scores=new Map();excluded=new Set();lastIds=[];response=null;loading=false;
      offlineInput='';
      if(!retained.has(identity))retained.set(identity,new Set());
      if(retained.size>8)retained.delete(retained.keys().next().value);
      marked=retained.get(identity);canvas.hidden=false;
      updateMarks();loadLater(0);
    }
    if(lastIds!==s.ids&&(lastIds.length!==s.ids.length||lastIds.some((id,i)=>id!==s.ids[i]))){
      lastIds=s.ids.slice();plot();
    }
    // Capture, refit and resume can change editability without changing the model.
    if(response&&!response.failed&&typeof s.liveEdit==='boolean')response.can_exclude=s.liveEdit;
    if(wasPending&&!s.qualityPending&&!loading)loadLater(0);
    wasPending=s.qualityPending;
    overview(s);
    const current=scores.get(s.frame),edit=canEdit(s);
    const locked=excluded.has(s.frame);
    const queued=selected().length;
    setText($('viewPsnr'),current?format(current.psnr,2)+' dB':'–');
    setText($('viewSsim'),format(current?.ssim,3));
    visible('reviewScores',!!scores.size||response?.failed||s.gaussians&&(!response||response.pending));
    $('reviewScores').disabled=!scores.size&&!response?.failed;
    visible('boxSelect',s.sparse&&!!response?.can_exclude);
    visible('markFrame',!!response?.can_exclude);
    visible('reviewHelp',!!response?.can_exclude||queued>0);
    visible('clearSelection',queued>0);
    $('clearSelection').disabled=sending;
    visible('excludeViews',queued>0);
    $('markFrame').disabled=!edit||locked||!s.ids.includes(s.frame);
    $('boxSelect').disabled=!edit;
    $('excludeViews').disabled=!edit;
    setText($('chosenCount'),String(queued));
    const label=tr(locked?'excludedAlready':marked.has(s.frame)?'unmarkView':'markView');
    $('markFrame').title=label;$('markFrame').setAttribute('aria-label',label);
    $('markFrame').setAttribute('aria-pressed',String(marked.has(s.frame)));
    setText($('markFrame').querySelector('span'),label);
    if(!edit||!s.sparse)endBox();
    let note='';
    if(!scores.size){
      note=tr(response?.failed?'couldNotLoad':response?.reason==='missing_inputs'?'sourceNeeded':
        !s.gaussians&&!s.online?'noScoreHint':s.streaming?'awaitingScores':
        !response||response.pending?'calculating':'noScores');
    }
    setText($('curveNote'),note);
    let status=response?.sampled?tr('liveSamples'):response?.pending?tr('calculating'):'';
    if(!status&&response?.reason==='missing_inputs')status=tr('sourceNeeded');
    if(!status&&response&&!response.can_exclude&&!response.failed)status=tr('reviewOnly');
    if(s.streaming&&excluded.size)status=tr('excludedAlready')+' '+excluded.size;
    setText($('qualityState'),status);
    $('qualityState').title=status;
    $('curveLabels').title=tr('scoreHint');
    $('reviewScores').title=tr(response?.failed?'couldNotLoad':'scoresTitle');
  }

  // Each band has its own scale. Never interpolate a missing camera's score.
  function plot(){if(!scheduled)scheduled=requestAnimationFrame(draw)}
  function draw(){
    scheduled=0;
    if(!active||!canvas.clientWidth)return;
    const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(2,devicePixelRatio);
    canvas.width=w*d;canvas.height=h*d;
    const ctx=canvas.getContext('2d');ctx.scale(d,d);
    const entries=rows(),pitch=w/Math.max(entries.length-1,1);
    const style=getComputedStyle(canvas);
    for(const item of entries){
      if(!marked.has(item.id)&&!excluded.has(item.id))continue;
      ctx.fillStyle=excluded.has(item.id)?'#8d96ae55':'#f4576350';
      const width=Math.max(3,Math.min(20,pitch));
      ctx.fillRect(item.index*pitch-width/2,0,width,h);
    }
    for(const [band,field] of ['psnr','ssim'].entries()){
      const values=entries.map(item=>item[field]).filter(Number.isFinite);
      if(!values.length)continue;
      const low=Math.min(...values),high=Math.max(...values);
      const color=style.getPropertyValue('--'+field).trim(),base=(band+1)*h/2-3;
      const height=h/2-8;
      const y=v=>base-height*(low===high ? .5 :(v-low)/(high-low));
      const fill=ctx.createLinearGradient(0,base-height,0,base);
      fill.addColorStop(0,color+'55');fill.addColorStop(1,color+'0a');
      ctx.lineWidth=1.4;ctx.lineJoin='round';ctx.strokeStyle=color;
      for(let i=0;i<entries.length;){
        if(!Number.isFinite(entries[i][field])){i++;continue}
        const begin=i;
        ctx.beginPath();ctx.moveTo(i*pitch,y(entries[i][field]));i++;
        while(i<entries.length&&Number.isFinite(entries[i][field])){
          ctx.lineTo(i*pitch,y(entries[i][field]));i++;
        }
        if(i-begin===1){
          ctx.beginPath();ctx.arc(begin*pitch,y(entries[begin][field]),2.4,0,2*Math.PI);
          ctx.fillStyle=color;ctx.fill();
        }else{
          ctx.stroke();
          ctx.lineTo((i-1)*pitch,base);ctx.lineTo(begin*pitch,base);ctx.closePath();
          ctx.fillStyle=fill;ctx.fill();
        }
      }
    }
  }
  new ResizeObserver(plot).observe(canvas);
  new MutationObserver(plot).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});

  function toggle(id){
    if(!canEdit(state())||excluded.has(id))return;
    if(marked.has(id))marked.delete(id);else marked.add(id);
    updateMarks();sync();
  }
  $('markFrame').onclick=()=>{stop();toggle(state().frame)};
  function endBox(){
    if(box.hidden)return false;
    box.hidden=rect.hidden=true;drag=null;
    $('boxSelect').setAttribute('aria-pressed','false');
    return true;
  }
  $('boxSelect').onclick=()=>{
    if(endBox())return;
    stop();ensureCameras();box.hidden=false;
    $('boxSelect').setAttribute('aria-pressed','true');
  };
  function position(e){
    const b=box.getBoundingClientRect();
    return [Math.max(0,Math.min(b.width,e.clientX-b.left)),Math.max(0,Math.min(b.height,e.clientY-b.top))];
  }
  box.onpointerdown=e=>{
    if(e.button!==0||!e.isPrimary||drag)return;
    e.preventDefault();stop();
    const [x,y]=position(e);
    drag={x,y,id:e.pointerId,identity};
    box.setPointerCapture(e.pointerId);
  };
  box.onpointermove=e=>{
    if(!drag||e.pointerId!==drag.id)return;
    const [x,y]=position(e);
    rect.hidden=false;
    Object.assign(rect.style,{left:Math.min(x,drag.x)+'px',top:Math.min(y,drag.y)+'px',
      width:Math.abs(x-drag.x)+'px',height:Math.abs(y-drag.y)+'px'});
  };
  box.onpointerup=e=>{
    if(!drag||drag.id!==e.pointerId||drag.identity!==identity)return;
    const [x,y]=position(e),start=drag;
    drag=null;rect.hidden=true;
    const tap=Math.hypot(x-start.x,y-start.y)<5;
    const hits=tap?[viewer.pick(e)]:viewer.camerasInBox(start.x,start.y,x,y);
    const valid=hits.filter(id=>state().ids.includes(id)&&!excluded.has(id));
    if(!valid.length)return toast(tr('nothingInside'));
    if(tap)toggle(valid[0]);
    else{
      for(const id of valid)marked.add(id);
      updateMarks();sync();
    }
    endBox();
  };
  box.onlostpointercapture=()=>{drag=null;rect.hidden=true};
  window.addEventListener('blur',endBox);

  function clearSelection(){
    if(sending)return;
    endBox();marked.clear();updateMarks();sync();
  }
  $('clearSelection').onclick=clearSelection;
  // The filter uses the same snapshot as the checklist, even during a live scan.
  // Only the final confirmation is allowed to submit an exclusion request.
  function thresholdPanel(entries, current, render, alert){
    const box=tag('div',null,'thresholds'),head=tag('div',null,'thresholdHeading');
    const rule=tag('select'),fields=tag('div',null,'thresholdFields');
    rule.id='thresholdRule';rule.setAttribute('aria-label',tr('thresholdTitle'));
    rule.append(new Option(tr('matchAny'),'any'),new Option(tr('matchAll'),'all'));
    rule.value=limits.rule;
    head.append(tag('b',tr('thresholdTitle')),rule);
    const inputs=['psnr','ssim'].map(key=>{
      const label=tag('label'),input=tag('input');
      input.type='number';input.id=key+'Limit';input.inputMode='decimal';
      input.min=key==='ssim'?'-1':'0';if(key==='ssim')input.max='1';
      input.step='any';input.placeholder=tr('ignoreLimit');input.value=limits[key];
      const caption=key==='psnr'?'PSNR (dB)':'SSIM';
      input.setAttribute('aria-label',caption+' '+tr('lowLimit'));
      label.append(tag('span',caption+' <'),input);fields.append(label);
      return [key,input];
    });
    const add=tag('button',null,'addMatches');
    add.id='selectMatches';
    const summary=tag('small',tr('filterTip'));
    summary.setAttribute('aria-live','polite');
    fields.append(add);box.append(head,fields,summary);
    let found=[];
    function preview(){
      const valid=inputs.every(([,input])=>input.validity.valid);
      const active=inputs.filter(([,input])=>input.value!=='');
      if(valid){
        limits.rule=rule.value;
        for(const [key,input] of inputs)limits[key]=input.value;
      }
      found=valid&&active.length?entries.filter(v=>{
        if(excluded.has(v.id)||marked.has(v.id)||!Number.isFinite(v.psnr)||!Number.isFinite(v.ssim))return false;
        const below=([key,input])=>v[key]<input.valueAsNumber;
        return rule.value==='all'?active.every(below):active.some(below);
      }):[];
      add.disabled=!found.length;
      setText(add,tr('selectMatches')+' · '+found.length);
      setText(summary,tr(valid?'filterTip':'badThreshold'));
      summary.classList.toggle('invalid',!valid);
    }
    fields.oninput=rule.onchange=preview;
    add.onclick=()=>{
      if(!current()||!canEdit(state())){alert.textContent=tr('reviewStale');return}
      const available=new Set(state().ids);
      for(const {id} of found)if(available.has(id)&&!excluded.has(id))marked.add(id);
      updateMarks();sync();render();
    };
    preview();
    return {box,preview};
  }
  function showList(confirming, previous=null){
    stop();endBox();
    const initial=state(),origin=identity,body=dialog(tr(confirming?'reviewMarked':'scoresTitle'),'quality');
    const entries=rows(),sort=tag('select'),list=tag('div',null,'viewRows');
    const info=tag('p',tr(confirming?initial.streaming?'deferNote':'keepOriginals':'markTip'));
    function display(v,key,digits){
      const rounded=format(v[key],digits);
      // A value just below a cutoff must not look equal to it in the checklist.
      return limits[key]!==''&&v[key]<Number(limits[key])&&Number(rounded)>=Number(limits[key])
        ? String(v[key]) : rounded;
    }
    const labels=['lowestPsnr','lowestSsim','scoreOrder'];
    for(const key of labels)sort.append(new Option(tr(key),key));
    sort.value=confirming?'scoreOrder':previous?.sort||'lowestPsnr';sort.setAttribute('aria-label',tr('scoreOrder'));
    const actions=tag('div',null,'actions');
    const current=()=>active&&identity===origin&&state().streaming===initial.streaming&&state().serial===initial.serial;
    const back=action(tr(confirming?'returnToViews':'clearMarks'),()=>{
      if(confirming&&previous&&current())return showList(false,previous);
      if(!confirming&&current())clearSelection();
      modal.close();
    },'');
    const apply=tag('button','',confirming?'applyViews confirmExclusion':'applyViews');
    const alert=tag('p',null,'reviewError');alert.setAttribute('role','alert');
    const filters=!confirming&&canEdit(initial)&&scores.size?thresholdPanel(entries,current,render,alert):null;
    const footer=()=>{
      filters?.preview();
      const n=selected().length;
      back.disabled=sending||(!confirming&&!n);
      apply.disabled=!n||sending;
      setText(apply,tr(!confirming?'reviewMarked':initial.streaming?'confirmDefer':'confirmRebuild')+' · '+n);
    };
    apply.onclick=async()=>{
      alert.textContent='';
      if(!current()||!canEdit(state())){alert.textContent=tr('reviewStale');return}
      if(!confirming)return showList(true,{sort:sort.value,scroll:list.scrollTop});
      const frames=selected();
      if(!frames.length||sending)return;
      if(!initial.streaming&&state().ids.length-frames.length<3){alert.textContent=tr('keepThree');return}
      const target=payload(initial);
      if(!initial.online){delete target.serial;target.expected_serial=initial.serial}
      const selection=marked;
      sending=true;apply.disabled=back.disabled=true;
      sort.disabled=true;list.inert=true;sync();
      try{
        const result=await exclude(initial.online,{...target,frames});
        for(const id of frames)selection.delete(id);
        if(active&&origin===identity){
          if(result?.deferred)for(const id of frames)excluded.add(id);
          updateMarks();loadLater(200);
        }
        if(apply.isConnected)modal.close();
        if(initial.online)toast(tr(result?.deferred?'deferred':'rerunStarted'));
      }catch(e){
        if(apply.isConnected)alert.textContent=e.message;
        else toast(e.message);
      }finally{
        sending=false;list.inert=false;sort.disabled=false;sync();footer();
      }
    };
    function render(){
      const field=sort.value==='lowestPsnr'?'psnr':sort.value==='lowestSsim'?'ssim':null;
      const ordered=entries.filter(v=>!confirming||marked.has(v.id));
      if(field)ordered.sort((a,b)=>(a[field]??Infinity)-(b[field]??Infinity));
      const fragment=document.createDocumentFragment();
      for(const v of ordered){
        const row=tag('div',null,'viewRow'),check=tag('input'),button=tag('button');
        check.type='checkbox';check.checked=marked.has(v.id)||excluded.has(v.id);
        check.disabled=!canEdit(initial)||excluded.has(v.id);
        const name=tr('camera')+' '+(v.index+1);
        check.setAttribute('aria-label',name);
        check.onchange=()=>{if(!current())return;alert.textContent='';toggle(v.id);footer()};
        button.append(tag('span',name),tag('span',Number.isFinite(v.psnr)?display(v,'psnr',2)+' dB':'–'),
          tag('span',display(v,'ssim',3)));
        button.title=tr('frame')+' '+v.id;
        button.onclick=()=>{
          if(!current()||!state().ids.includes(v.id))return toast(tr('reviewStale'));
          modal.close();inspect(v.id);
        };
        row.append(check,button);fragment.append(row);
      }
      list.replaceChildren(fragment);list.scrollTop=0;footer();
    }
    sort.onchange=render;
    const head=tag('div',null,'viewHead');
    head.append(sort,tag('span','PSNR'),tag('span','SSIM'));
    actions.append(back,apply);
    if(filters)body.append(filters.box);
    if(!filters)body.append(info);
    body.append(head,list,alert);
    if(canEdit(initial))body.append(actions);
    render();
    if(!confirming&&previous)list.scrollTop=previous.scroll;
  }
  $('offlineQuality').onclick=()=>showList(false);
  $('reviewScores').onclick=()=>response?.failed?load():showList(false);
  $('excludeViews').onclick=()=>showList(true);
  return {sync,hint,sourceChanged,endBox};
}
