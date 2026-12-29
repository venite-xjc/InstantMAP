// Desktop only. Paths shown here belong to the machine running the GPU service.
export const libraryText={
  libraryTitle:['场景与存储','Scenes and storage'],
  libraryResult:['已保存的场景','Saved scenes'],libraryCapture:['手机采集','Phone captures'],
  storageTitle:['存储目录','Storage'],
  pathState:['内部存储','Internal storage'],pathOutput:['默认保存位置','Default export folder'],
  pathCapture:['手机原图及轨迹','Phone photos and poses'],pathSupplement:['补拍原图','Additional photos'],
  pathRuns:['停拍重建及各次优化','Post-capture models and revisions'],
  pathPreview:['当前临时预览','Temporary previews for this session'],
  pathService:['工作台设置及历史索引','Settings and history index'],
  pathZip:['ZipDepth 权重及引擎','ZipDepth weights and engines'],pathPGSR:['InstantPGSR 扩展','InstantPGSR extension'],
  pathExtra:['其他保存位置','Other export folder'],pathInput:['素材目录','Input folder'],
  pathNote:['目录属于运行 InstantMAP 的主机。导入的照片和视频保留在原处。','These paths are on the host running InstantMAP. Imported photos and videos stay in place.'],
  pathCopy:['复制路径','Copy path'],copiedPath:['已复制路径','Path copied'],manualCopy:['已选中路径，请按复制快捷键。','Path selected. Use your copy shortcut.'],
  libraryEmpty:['暂无手机采集记录','No phone captures yet'],libraryLoading:['正在读取记录…','Loading history…'],
  captureNotice:['同一场景的原图、补拍、轨迹和历次停拍模型归为一组。另存的场景单独管理。','Each group includes the photos, additional scans, poses and model revisions for one scene. Saved exports are separate.'],
  resultNotice:['点击场景打开模型。删除只影响该份导出及其中的文件。','Select a scene to open it. Deleting an export removes only that copy and its contents.'],
  capturePhotos:['张照片','photos'],capturePickups:['次补拍','additional scans'],captureRuns:['个版本','versions'],
  unlinkedPickup:['独立补拍记录','Unlinked scan'],unlinkedModel:['独立模型记录','Unlinked model'],
  blockedCurrent:['使用中，请先在手机扫描页清除重置','In use. Reset the phone scan first.'],
  blockedIncomplete:['采集未完成','Incomplete capture'],blockedUnsafe:['目录包含无法确认归属的文件，已保护。','Protected because the folder contains unrecognized data.'],
  blockedDependency:['其他场景仍在使用这些数据。','Another scene still uses these files.'],
  historyBusy:['请等待当前采集、重建或保存完成。','Wait for the current scan, reconstruction or save to finish.'],
  historyStale:['记录已变化或确认已过期，请重新检查。','The files changed or the confirmation expired. Review the entry again.'],
  historyDelete:['删除','Delete'],deleteResult:['删除已保存的场景？','Delete this saved scene?'],
  deleteCapture:['删除这组手机采集？','Delete this phone capture?'],deletePermanent:['永久删除','Delete permanently'],
  deleteCancel:['取消','Cancel'],deletedItem:['已删除','Deleted'],deleteFiles:['个文件','files'],
  deleteExportNote:['将永久删除这份导出的模型和随附文件。外部导入的素材、手机原始采集和其他存档会保留。','This permanently removes the exported model and its bundled files. External inputs, phone archives and other exports are kept.'],
  deleteCaptureNote:['将永久删除上述目录中的手机原图、补拍、轨迹和历次重建。另存的场景会保留。','This permanently removes the phone photos, additional scans, poses and model revisions in the listed folders. Separate exports are kept.'],
  deleteCurrent:['当前正在查看此模型，删除后将关闭预览。','This model is open. Deleting it will close the preview.'],
  confirmPhotos:['我确认删除这组采集的原图和关联数据','I understand that the original capture and related data will be deleted'],
  deleteWorking:['正在删除…','Deleting…'],deleteCheck:['正在核对目录…','Checking folders…']
};

const blocked={current:'blockedCurrent',incomplete:'blockedIncomplete',unsafe:'blockedUnsafe',dependency:'blockedDependency'};
const displayBytes=n=>{
  let unit=0;
  while(n>=1024&&unit<4){n/=1024;unit++}
  return n.toFixed(unit?1:0)+' '+['B','KiB','MiB','GiB','TiB'][unit];
};

export function createLibrary({tr,tag,icon,action,modal,dialog,call,catalog,openResult,removed,toast}){
  let epoch=0;
  modal.addEventListener('close',()=>++epoch);
  const symbol=k=>{const i=tag('i');i.innerHTML=icon(k);return i};
  const count=(n,key)=>n+(document.documentElement.lang==='en'?' ':'')+tr(key);
  const date=t=>t?new Date(t*1000).toLocaleString(document.documentElement.lang,{dateStyle:'medium',timeStyle:'short'}):'';
  const summary=item=>[count(item.images,'capturePhotos'),item.supplements&&count(item.supplements,'capturePickups'),
    count(item.versions,'captureRuns')].filter(Boolean).join(' · ');
  const valid=id=>modal.open&&epoch===id&&['history','deleteHistory'].includes(modal.dataset.mode);
  const flag=(parent,message,error=false)=>{
    const info=parent.querySelector('.libraryMessage');
    if(info){info.textContent=message;info.classList.toggle('libraryError',error)}
  };
  function explain(error){
    const message=error.message||String(error);
    if(message.startsWith('Capture deletion blocked: '))return tr(blocked[message.split(' ').at(-1)]||'blockedUnsafe');
    if(/History is busy|job is already running/.test(message))return tr('historyBusy');
    if(/in use/.test(message))return tr('blockedDependency');
    if(/Unsafe|unrecognized/.test(message))return tr('blockedUnsafe');
    if(/expired|changed|Unknown result|Unknown capture|No such file/.test(message))return tr('historyStale');
    return message;
  }
  function status(){
    const info=tag('p',null,'libraryMessage');info.setAttribute('role','status');return info;
  }
  function locations(body,cat){
    const paths=cat.locations,rows=[
      ['pathState',paths.state],['pathOutput',paths.output],['pathCapture',paths.captures],
      ['pathSupplement',paths.supplements],['pathRuns',paths.models],['pathPreview',paths.preview],['pathService',paths.service],
      ['pathZip',paths.zipdepth],['pathPGSR',paths.pgsr],
      ...cat.outputs.filter(p=>p!==paths.output).map(p=>['pathExtra',p]),...cat.roots.map(p=>['pathInput',p])];
    const list=tag('div',null,'pathInventory');
    body.append(tag('p',paths.system+' · '+tr('pathNote'),'libraryNote'),list);
    for(const [key,path] of rows){
      if(!path)continue;
      const row=tag('div'),text=tag('div'),code=tag('code',path);
      const copy=action('',async()=>{
        try{
          await navigator.clipboard.writeText(path);
          flag(body,tr('copiedPath'));
        }catch{
          const range=document.createRange();range.selectNodeContents(code);
          const selection=window.getSelection();selection.removeAllRanges();selection.addRange(range);
          flag(body,tr('manualCopy'));
        }
      },'copyPath');
      copy.title=tr('pathCopy');copy.setAttribute('aria-label',tr('pathCopy')+' · '+tr(key));
      copy.append(symbol('copy'));text.append(tag('b',tr(key)),code);
      row.append(text,copy);list.append(row);
    }
  }
  async function preview(item,kind,id,body){
    flag(body,tr('deleteCheck'));
    let report;
    try{
      report=await call('preview_delete',{kind,name:item.name,...(kind==='result'?{directory:item.directory}:{})});
    }catch(e){if(valid(id))flag(body,explain(e),true);return}
    if(!valid(id))return;
    const token=++epoch,phone=kind==='capture';
    const confirm=dialog(tr(phone?'deleteCapture':'deleteResult'),'deleteHistory');
    const details=tag('div',null,'deletionDetails'),paths=tag('div',null,'deletionPaths');
    const amounts=[displayBytes(report.bytes),count(report.files,'deleteFiles')];
    if(phone)amounts.push(summary(report));
    else if(report.images)amounts.push(count(report.images,'capturePhotos'));
    details.append(tag('strong',report.name),tag('p',amounts.join(' · ')));
    for(const path of report.paths||[report.path])paths.append(tag('code',path));
    details.append(paths);
    confirm.append(details,tag('p',tr(phone?'deleteCaptureNote':'deleteExportNote'),'removalNote'));
    if(report.closes_preview)confirm.append(tag('p',tr('deleteCurrent'),'removalNote'));
    const buttons=tag('div',null,'actions');
    const cancel=action(tr('deleteCancel'),()=>show(kind),'');
    const submit=action(tr('deletePermanent'),async()=>{
      if(!valid(token)||phone&&!check.checked)return;
      cancel.disabled=true;submit.textContent=tr('deleteWorking');
      let result;
      try{result=await call('delete_history',{ticket:report.ticket})}
      catch(e){
        if(valid(token)){cancel.disabled=false;submit.remove();flag(confirm,explain(e),true)}
        return;
      }
      removed(result,report);
      const message=tr('deletedItem')+' · '+report.name;
      if(valid(token))await show(kind,message);
      else toast(message);
    },'confirmClear');
    const check=tag('input');
    if(phone){
      const label=tag('label',null,'confirmPhotos');
      check.type='checkbox';check.onchange=()=>{submit.disabled=!check.checked};submit.disabled=true;
      label.append(check,tag('span',tr('confirmPhotos')));confirm.append(label);
    }
    cancel.id='cancelDelete';submit.id='confirmDelete';buttons.append(cancel,submit);
    confirm.append(status(),buttons);cancel.focus({preventScroll:true});
  }
  async function show(kind='result',notice=''){
    const cat=catalog(),id=++epoch,phone=kind==='capture',modern=!!cat.locations;
    const body=dialog(tr(modern?'libraryTitle':'results'),'history');
    const tabs=tag('div',null,'guideTabs switch libraryTabs');
    if(modern){
      for(const [name,key] of [['result','libraryResult'],['capture','libraryCapture'],['paths','storageTitle']]){
        const b=tag('button',tr(key));
        b.dataset.section=name;b.setAttribute('aria-pressed',String(name===kind));
        b.onclick=()=>{if(kind!==name)show(name)};
        tabs.append(b);
      }
      body.append(tabs);
    }
    const info=status();
    if(kind==='paths'){
      locations(body,cat);body.append(info);return;
    }
    const list=tag('div',null,'list sceneList');
    if(modern)body.append(tag('p',tr(phone?'captureNotice':'resultNotice'),'libraryNote'));
    body.append(list,info);
    const loading=tag('p',tr('libraryLoading'));list.append(loading);
    let items;
    try{
      items=modern?(await call('history',{kind})).items:(await call('catalog',{})).results;
    }catch(e){if(valid(id)){loading.remove();flag(body,explain(e),true)}return}
    if(!valid(id))return;
    list.replaceChildren();flag(body,notice);
    if(!items.length)list.append(tag('p',tr(phone?'libraryEmpty':'noResults')));
    for(const item of items){
      const row=tag('div',null,'historyRow'),title=tag('span');
      const primary=phone?tag('div',null,'historyMain'):action('',()=>openResult(item),'historyMain');
      const label=phone?date(item.time)||item.name:item.name;
      title.append(tag('b',label));
      const note=phone?summary(item):[item.gs?'SfM + 3DGS':'SfM',date(item.time)].filter(Boolean).join(' · ');
      title.append(tag('small',note));
      if(phone||item.directory!==cat.output)title.append(tag('small',phone?item.name:item.directory,'historyPath'));
      if(item.orphan)title.append(tag('small',tr(item.orphan==='model'?'unlinkedModel':'unlinkedPickup')));
      primary.append(symbol(phone?'scanPhone':item.gs?'cube':'cloud'),title);
      primary.title=item.directory||'';row.append(primary);
      if(modern){
        const button=action('',()=>preview(item,kind,id,body),'deleteEntry');
        const hint=item.blocked?tr(blocked[item.blocked]||'blockedUnsafe'):tr('historyDelete');
        button.setAttribute('aria-label',hint+' · '+item.name);button.title=hint;
        if(item.blocked){
          title.append(tag('small',hint,'historyBlocked'));button.disabled=true;
        }
        button.append(symbol('trash'),tag('span',tr('historyDelete')));row.append(button);
      }
      list.append(row);
    }
  }
  return {show};
}
