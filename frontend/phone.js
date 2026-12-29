'use strict';

const strings = {
  app: ['InstantMAP · 手机采集', 'InstantMAP · Camera'],
  preview: ['预览', 'Preview'],
  cloud: ['点云', 'Cloud'],
  previewModes: ['实时重建预览', 'Live reconstruction'],
  previewSfm: ['SfM 点云和相机轨迹', 'SfM cloud and camera path'],
  previewGs: ['最近定位视角的高斯渲染', '3DGS at the latest registered camera'],
  previewExpand: ['放大预览', 'Expand preview'],
  previewShrink: ['缩小预览', 'Shrink preview'],
  previewClose: ['关闭预览', 'Close preview'],
  previewWaiting: ['定位后显示点云', 'Waiting for camera tracking…'],
  previewFirstGs: ['正在生成首帧 3DGS…', 'Waiting for the first 3DGS view…'],
  previewIdle: ['等待地图更新…', 'Waiting for an update…'],
  previewError: ['预览暂不可用，采集继续', 'Preview unavailable. Still capturing.'],
  lightMode: ['切换至浅色模式', 'Switch to light mode'],
  darkMode: ['切换至深色模式', 'Switch to dark mode'],
  pairing: ['正在配对', 'Pairing'],
  connecting: ['正在连接', 'Connecting'],
  connected: ['已连接', 'Connected'],
  offline: ['正在重连', 'Reconnecting'],
  unpaired: ['未配对', 'Unpaired'],
  ended: ['已结束', 'Finished'],
  offlinePass: ['正在离线重建', 'Rebuilding offline'],
  keepOpen: ['在电脑上查看重建进度。保持本页打开，完成后可直接补拍。', 'Follow progress on your computer. Keep this page open to add views when the model is ready.'],
  checkLatest: ['请在电脑切回最新离线版，然后在此继续补拍。', 'Select the latest offline model on your computer to add more views.'],
  noMore: ['本轮已达图像上限。请在电脑上保存结果或新建采集。', 'Frame limit reached. Save the result or create a new capture on your computer.'],
  needsCheck: ['暂时无法补拍，请在电脑上检查重建状态。', 'Unable to add views. Check the reconstruction on the computer.'],
  memoryError: ['电脑显存不足', 'Out of GPU memory'],
  retryOffline: ['请在电脑上查看已保存的照片，释放显存后重试。', 'Check the saved photos on your computer, free GPU memory, then retry.'],
  sfmFailed: ['SfM 重建失败', 'SfM reconstruction failed'],
  retryScene: ['未建立可靠地图。请在电脑上新建采集，从纹理清晰的区域开始，横移并保持画面重叠。', 'No reliable map. Start a new capture on the computer. Move sideways with overlapping views of a textured area.'],
  retryPickup: ['补拍定位失败，已保留上次模型。先对齐参考图，再缓慢横移。', 'Could not register the new views. The previous model is safe. Match the reference, then move sideways.'],
  suggested: ['查看补拍建议 · 相机 {0}', 'Suggested view · Camera {0}'],
  again: ['从参考图开始，慢慢移回缺失的区段，保持画面重叠。', 'Match the reference, then move slowly back through the gap with overlapping views.'],
  shaky: ['定位不稳，请放慢速度，让画面多保留一些已拍过的细节。', 'Tracking is weak. Slow down and keep familiar details in view.'],
  texture: ['可跟踪的细节少，把周围有纹理的区域也拍进去。', 'Few trackable details. Include textured surroundings in the frame.'],
  parallax: ['保持目标在画面中，向侧面移几步，避免只转动手机。', 'Keep the subject in view and step sideways instead of just turning the phone.'],
  reshoot: ['对齐参考图，靠近目标后缓慢横移补拍。', 'Match the reference. Move closer and slowly step sideways.'],
  left: ['画面左侧', 'Left of frame'], right: ['画面右侧', 'Right of frame'],
  up: ['画面上方', 'Top of frame'], down: ['画面下方', 'Bottom of frame'],
  center: ['画面中央', 'Center of frame'],
  gpuBusy: ['正在使用显卡，空闲后可继续补拍。','The GPU is busy. You can continue when it is free.'],
  autoStop: ['已达到采集上限，正在自动离线重建。', 'Capture limit reached. Rebuilding offline.'],
  samePhone: ['手机仍已配对。可直接补拍，也可在电脑上更换参考视角。', 'This phone is still paired. Add views now or choose another reference on your computer.'],
  retry: ['立即重连', 'Reconnect now'],
  reconnectTip: ['请检查手机和电脑的网络。保持页面打开，手机会自动重连。', 'Check the network on both devices. Keep this page open to reconnect automatically.'],
  authorize: ['允许使用相机', 'Allow camera access'],
  authorizeTip: ['打开相机，预览并选择镜头。', 'Open the camera to preview and choose a lens.'],
  scanStep: ['沿主体慢慢移动', 'Move slowly sideways'],
  scanTip: ['让前后画面至少有一半重叠。', 'Overlap views by half.'],
  alignStep: ['回到参考位置', 'Return to the reference'],
  alignTip: ['使用原来的镜头，对齐参考图再开始补拍。', 'Use the same lens and match the reference before starting.'],
  pickupStep: ['慢慢向侧面移动', 'Move slowly sideways'],
  pickupTip: ['逐渐移向缺失区域，至少补拍 3 帧。', 'Move into the gap for at least 3 frames.'],
  finishStep: ['结束并重建', 'Finish & rebuild'],
  finishTip: ['电脑自动重建，之后还可补拍。', 'Review on your computer.'],
  live: ['实时采集', 'Live capture'],
  resume: ['补拍 · 原图 #{0}', 'Add views · Source #{0}'],
  streaming: ['正在发送', 'Streaming'],
  sent: ['已发送', 'Sent'],
  received: ['已接收', 'Received'],
  rate: ['实时 FPS', 'Live FPS'],
  skipped: ['本地跳帧', 'Skipped'],
  fps: ['发送帧率', 'Target frame rate'],
  privacy: ['720p 原图、时间戳和优化日志保存在服务器。', 'The server saves 720p images, timestamps and optimization logs.'],
  saved: ['服务器已保存 {0} 张照片', 'Saved on server · {0}'],
  openCamera: ['打开相机', 'Open camera'],
  openPickup: ['补拍', 'Add views'],
  start: ['开始采集', 'Start capture'],
  switchLens: ['切换镜头', 'Switch lens'],
  lensCount: ['镜头 {0}/{1}', 'Lens {0}/{1}'],
  lensCurrent: ['当前镜头', 'Current camera'],
  lensHint: ['仅在手机上预览。开始采集后无法切换镜头。', 'Local preview only. Choose your lens before starting capture.'],
  lensSingle: ['浏览器没有提供其他可选镜头。确认画面后再开始采集。', 'No other camera is available in this browser. Check the preview before starting.'],
  lensSwitching: ['正在切换镜头…', 'Switching lenses…'],
  lensFailed: ['无法打开所选镜头，请确认当前画面。', 'Could not open that lens. Check the current preview.'],
  rearOnly: ['请允许使用后置镜头，再重新打开相机。', 'Allow access to a rear camera and try again.'],
  lensLocked: ['已锁定原镜头。请对齐参考图再补拍。', 'Original lens locked. Match the reference before adding views.'],
  lensMismatch: ['原镜头或倍率不可用。请在原手机上恢复后重试。', 'Original lens or zoom unavailable. Restore it on the original phone and retry.'],
  lensVerify: ['无法自动核对镜头，请对照参考图。', 'Check the lens against the reference.'],
  lensMatch: ['我已确认镜头和倍率一致', 'Lens and zoom match the original'],
  startMore: ['开始补拍', 'Add views'],
  cancel: ['取消', 'Cancel'],
  stop: ['结束并重建', 'Finish & rebuild'],
  stopMore: ['结束补拍并重建', 'Finish & rebuild'],
  landscape: ['横握手机，准备扫描', 'Hold your phone sideways'],
  process: ['选择光线充足、细节清晰的区域作为起点。', 'Start in a well-lit area with visible texture and detail.'],
  more: ['对齐参考视角', 'Match the reference view'],
  align: ['横握手机，从拍过的区域开始补拍。', 'Hold the phone sideways. Start in an area you already scanned.'],
  ref: ['补拍参考视角', 'Reference view'],
  hideRef: ['收起参考图', 'Hide reference'],
  showRef: ['显示参考图', 'Show reference'],
  noCamera: ['无法使用摄像头', 'Camera unavailable'],
  cameraBlocked: ['未获得相机权限', 'Camera access blocked'],
  https: ['请在 Safari 或 Chrome 中打开受信任的 HTTPS 配对链接。',
          'Open the pairing link in Safari or Chrome over trusted HTTPS.'],
  pairAgain: ['请重新配对', 'Pair your phone'],
  scan: ['在电脑上选择新采集或补拍，用手机扫描配对二维码。',
         'On your computer, start a capture or select Add views. Scan the QR code with your phone.'],
  changed: ['配对已变化，请重新扫码。', 'Pairing changed. Scan the new QR code.'],
  reconnect: ['正在恢复传输…', 'Resuming stream…'],
  disconnect: ['请先停在原地，正在重连。40 秒内未恢复将关闭相机。', 'Stay still while reconnecting. The camera will close after 40 seconds offline.'],
  timeout: ['相机已关闭。请检查网络，重新连接后确认进度。', 'Camera off. Check your network and reconnect to see progress.'],
  rotate: ['请关闭竖屏锁定，横向握持手机后继续。', 'Turn off portrait lock and hold your phone sideways.'],
  busy: ['网络或编码繁忙，已跳过旧帧', 'Skipping frames to keep up with capture'],
  move: ['缓慢横移，让前后画面保持重叠。', 'Move slowly sideways and keep views overlapping.'],
  match: ['对齐参考画面，保持稳定', 'Hold steady and match the reference'],
  lost: ['正在重定位，请慢慢回到拍过的区域', 'Move back slowly to an area you captured earlier'],
  init: ['正在建立初始地图，请平稳横移', 'Building the initial map. Move steadily to one side.'],
  progress: ['已定位 {0} 帧 · 高斯 {1} 步', '{0} registered · {1} GS steps'],
  failed: ['实时预览暂停。继续保存照片，结束后尝试离线重建。', 'Live preview paused. Photos are still saved for the offline rebuild.'],
  ok: ['正在更新模型，请缓慢移动并保持画面重叠', 'Keep moving with overlapping views.'],
  locating: ['正在定位，请缓慢横移', 'Locating camera. Move slowly to one side.'],
  matches: ['参考内点 {0}', '{0} reference inliers'],
  camera: ['正在开启摄像头', 'Opening camera'],
  permission: ['请允许此页面访问后置摄像头。', 'Allow access to the rear camera.'],
  permissionDenied: ['请在浏览器的网站设置中允许相机访问，然后重试。', 'Allow camera access in the browser’s site settings and try again.'],
  cameraBusy: ['请关闭占用摄像头的应用，然后重试。', 'Close other apps using the camera and try again.'],
  waiting: ['正在连接重建服务…', 'Connecting to the reconstruction service…'],
  paused: ['采集已暂停', 'Capture paused'],
  complete: ['采集已结束', 'Capture complete'],
  completeMore: ['补拍已结束', 'Additional capture complete'],
  processing: ['请在电脑上查看离线重建进度。如需补拍，请在模型中选择参考视角，重新扫码。',
               'Check the offline rebuild on your computer. To add more views, select a reference on the model and scan a new QR code.'],
  verify: ['请在电脑上确认照片是否上传成功。如需补拍，请重新扫码。',
           'Check that the photos arrived on your computer. Scan a new QR code to add more views.'],
  hidden: ['离开页面后摄像头已关闭。请在电脑上查看重建进度。', 'Camera turned off when you left the page. Check progress on your computer.'],
  remoteStop: ['电脑已结束本次采集。', 'Capture ended on the computer.'],
  uploadError: ['上传失败，请在电脑上检查会话状态。', 'Upload failed. Check the session on your computer.'],
  startupError: ['初始化未完成，请重新配对。', 'Initialization failed. Pair your phone again.'],
  invalidFormat: ['仅支持 1280 × 720 的横向 JPEG。', 'Only 1280 × 720 landscape JPEGs are supported.'],
  storageError: ['存档失败，请检查服务器磁盘空间和写入权限。', 'Saving failed. Check disk space and write access on the server.']
};
const serverMessages = {
  '本次配对已结束': 'changed',
  '本次采集已结束': 'remoteStop',
  '初始化未完成，请重新配对': 'startupError',
  '仅支持 1280 × 720 的横向 JPEG': 'invalidFormat',
  '原图写入队列已满，已暂停接收，请检查服务器存储': 'storageError',
  '手机存档写入失败，请检查服务器可用容量与权限': 'storageError'
};

// Read the language before Wire consumes and removes the pairing fragment.
const $ = id => document.getElementById(id);
let lang = new URLSearchParams(location.hash.slice(1)).get('lang');
if (!['zh', 'en'].includes(lang)) {
  try { lang = localStorage.getItem('instantmap.phoneLanguage') ?? localStorage.getItem('rayomap.phoneLanguage'); } catch {}
}
if (!['zh', 'en'].includes(lang)) lang = /^zh/i.test(navigator.language) ? 'zh' : 'en';

const labels = new Map();
const translate = (key, ...values) => key
  ? strings[key][lang === 'zh' ? 0 : 1].replace(/\{(\d+)}/g, (_, index) => values[index])
  : '';
let theme = 'light';
try { if ((localStorage.getItem('instantmap.theme') ?? localStorage.getItem('rayomap.theme') ?? localStorage.getItem('imap.theme')) === 'dark') theme = 'dark'; } catch {}
function updateTheme() {
  const dark = theme === 'dark';
  $('phoneRoot').setAttribute('data-theme', theme);
  $('themeColor').content = dark ? '#0a0c0f' : '#f4f6f8';
  $('theme').title = translate(dark ? 'lightMode' : 'darkMode');
  $('theme').setAttribute('aria-label', $('theme').title);
}
$('theme').onclick = () => {
  theme = theme === 'dark' ? 'light' : 'dark';
  updateTheme();
  try { localStorage.setItem('instantmap.theme', theme); } catch {}
};
const fmt = (n, decimals=0) => n.toLocaleString(lang === 'zh' ? 'zh-CN' : 'en-US', {
  minimumFractionDigits: decimals, maximumFractionDigits: decimals
});
function label(id, ...args) {
  // Keep the message keys so a language switch never interrupts a capture.
  labels.set(id, args);
  const text = translate(...args);
  if ($(id).textContent !== text) $(id).textContent = text;
}
function localize() {
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  document.title = translate('app');
  $('language').lang = lang === 'zh' ? 'en' : 'zh-CN';
  $('languageLabel').textContent = lang === 'zh' ? 'EN' : '中文';
  $('language').setAttribute('aria-label', lang === 'zh' ? 'Switch to English' : '切换到中文');
  updateTheme();
  $('rates').setAttribute('aria-label', translate('fps'));
  previewLabels();
  $('referencePreview').alt = $('referenceImage').alt = translate('ref');
  for (const node of document.querySelectorAll('[data-text]')) node.textContent = translate(node.dataset.text);
  for (const [id, args] of labels) label(id, ...args);
  renderNotice();
}
$('language').onclick = () => {
  lang = lang === 'zh' ? 'en' : 'zh';
  try { localStorage.setItem('instantmap.phoneLanguage', lang); } catch {}
  localize();
};
function statusText(key, cls='') {
  label('connection', key);
  $('connection').className = 'status ' + cls;
}

const video = $('camera'), canvas = $('buffer'), ctx = canvas.getContext('2d', {alpha:false});
let hint = '', inliers, message = '', armed = false, stream, active = false;
let generation = 0, rate = 5, due = 0, lastTime = -1;
let sent = 0, confirmed = 0, dropped = 0, pending = 0, lastAck = 0, encoding = false;
let measuredAt = 0, base = 0, disconnectTimer;
let reusable = false, offerId, limitReached=false;
let supplement = false, submitted = false, begun = false, overlap = false;
const lensKey = 'instantmap.phoneLens';
// Keep the capture separate from the device-wide preference. A fresh pairing
// cannot establish which lens produced the reference, so ask the user to check.
let sceneLens;
let lenses = [], lensId = '', lensBusy = false, lensFailed = false;
let previewMode = '', previewId = 0, expanded = false, cloud, rgbUrl, lastPreview;
const wire = new window.Wire('phone', {fps:()=>rate, state:connection, message:receive, image:showPreview});

function previewLabels() {
  for (const id of ['previewModes','previewSfm','previewGs','previewClose','previewExpand']) {
    const key = id === 'previewExpand' && expanded ? 'previewShrink' : id;
    $(id).title = translate(key);
    $(id).setAttribute('aria-label', translate(key));
  }
  $('previewCloud').setAttribute('aria-label',translate('previewSfm'));
  $('previewRgb').alt = translate('previewGs');
}
function expandPreview(value) {
  expanded = value;
  $('preview').className = value ? 'enlarged' : '';
  $('previewExpand').setAttribute('aria-expanded',String(value));
  previewLabels();
  cloud?.resize();
}
function resetPreview(mode) {
  // Invalidate any asynchronous decode or module load from the previous view.
  ++previewId;
  previewMode = mode;
  lastPreview = 0;
  if (cloud) {
    cloud.dispose();
    cloud = null;
  }
  if (rgbUrl) {
    $('previewRgb').removeAttribute('src');
    URL.revokeObjectURL(rgbUrl);
    rgbUrl = null;
  }
  $('previewModes').hidden = !armed;
  $('mapPreview').hidden = !mode || !armed;
  $('previewClose').hidden = $('previewExpand').hidden = !mode;
  $('previewSfm').setAttribute('aria-pressed',String(mode === 'sfm'));
  $('previewGs').setAttribute('aria-pressed',String(mode === 'gs'));
  $('previewCloud').hidden = $('previewRgb').hidden = true;
  $('previewNote').hidden = false;
  label('previewNote', mode === 'gs' ? 'previewFirstGs' : 'previewWaiting');
  if (!mode || !armed) expandPreview(false);
  if (armed && supplement) $('reference').hidden = !$('referenceImage').hasAttribute('src');
}
$('previewSfm').onclick = () => resetPreview(previewMode === 'sfm' ? '' : 'sfm');
$('previewGs').onclick = () => resetPreview(previewMode === 'gs' ? '' : 'gs');
$('previewClose').onclick = () => resetPreview('');
$('previewExpand').onclick = () => expandPreview(!expanded);

async function showPreview(blob) {
  if (!armed || !previewMode || blob.size < 16) return;
  const id = previewId;
  let nextUrl;
  try {
    const header = new DataView(await blob.slice(0,16).arrayBuffer());
    if (previewId !== id || header.getUint32(0,true) !== 0x31564d49 ||
        header.getUint32(4,true) !== id || header.getUint32(8,true) !== (previewMode === 'sfm' ? 1 : 2)) return;
    if (previewMode === 'sfm') {
      const [{SparseViewer}, data] = await Promise.all([import('/scene.js'), blob.slice(16).arrayBuffer()]);
      if (previewId !== id) return;
      $('previewCloud').hidden = false;
      if (!cloud) {
        cloud = new SparseViewer($('previewCloud'));
        cloud.setOptions({size:1.6, grid:false});
      }
      cloud.load(data,{preserve:true});
      cloud.select(header.getUint32(12,true));
    } else {
      const image = new Image();
      nextUrl = URL.createObjectURL(blob.slice(16,blob.size,'image/jpeg'));
      image.src = nextUrl;
      await image.decode();
      if (previewId !== id) return;
      $('previewRgb').src = nextUrl;
      $('previewRgb').hidden = false;
      if (rgbUrl) URL.revokeObjectURL(rgbUrl);
      rgbUrl = nextUrl;
      nextUrl = null;
    }
    lastPreview = performance.now();
    $('previewNote').hidden = true;
  } catch {
    if (previewId !== id) return;
    label('previewNote','previewError');
    $('previewNote').hidden = false;
  } finally {
    if (nextUrl) URL.revokeObjectURL(nextUrl);
  }
  // The server responds once per id. Ask for another only after painting this one.
  ++previewId;
}

function stage(name) {
  $('phoneRoot').setAttribute('data-stage', name);
}
function guide(title, explanation, name='setup') {
  stage(name);
  $('phoneError').hidden = true;
  label('title', title);
  label('explain', explanation);
}
function setupSteps(more) {
  label('firstStep', more ? 'alignStep' : 'authorize');
  label('firstTip', more ? 'alignTip' : 'authorizeTip');
  label('secondStep', more ? 'pickupStep' : 'scanStep');
  label('secondTip', more ? 'pickupTip' : 'scanTip');
}
function notice(key) {
  if (message !== key) {
    $('notice').className = ['disconnect', 'busy', 'lost', 'failed', 'rotate', 'shaky', 'texture', 'parallax', 'reshoot'].includes(key) ? 'warn' : '';
  }
  message = key;
  renderNotice();
}
function renderNotice() {
  let text = translate(message || (active && armed ? 'move' : ''));
  if ((message === 'locating' || message === 'match') && Number.isFinite(inliers)) {
    text += ' · ' + translate('matches', fmt(inliers));
  }
  $('notice').hidden = !text;
  if ($('notice').textContent !== text) $('notice').textContent = text;
  $('record').hidden = !stream || !armed || !sent || !$('pickupProgress').hidden;
}
function clearReference() {
  $('suggestion').hidden = true;
  $('reference').hidden = $('referencePreview').hidden = $('pickupProgress').hidden = true;
  $('referenceImage').removeAttribute('src');
  $('referencePreview').removeAttribute('src');
}
const tips = {gap:'again', error:'shaky', coverage:'texture', support:'texture',
  baseline:'parallax', photo:'reshoot', lost:'lost', failed:'failed'};
function suggestions(msg) {
  if (active || !supplement || submitted || !wire.ready || msg.offer_id !== offerId) return;
  const button = $('suggestion');
  const items = (msg.items || []).filter(x=>Number.isInteger(x.frame));
  const index = items.findIndex(x=>x.frame === referenceFrame);
  const target = items[index];
  const next = items[index+1] || items[0];
  button.hidden = !next || next.frame === referenceFrame;
  if (!button.hidden) {
    label('suggestion','suggested',next.frame);
    button.onclick = () => {
      if (!active && !submitted && offerId === msg.offer_id)
        wire.send({type:'suggestion', offer_id:offerId, frame:next.frame});
    };
  }
  if (msg.sfm_failed) guide('sfmFailed','retryPickup');
  else if (target) guide(target.direction || 'more', tips[target.reason] || 'align');
}
let referenceFrame;
$('reference').onclick = () => {
  const show = $('reference').getAttribute('aria-expanded') !== 'true';
  $('reference').setAttribute('aria-expanded', String(show));
  label('referenceCaption', show ? 'hideRef' : 'showRef');
};
function connection(state, info={}) {
  $('start').disabled = state !== 'ready';
  if (active && !begun) updateLensControls();
  $('retry').hidden = state !== 'offline' || active;
  if (state === 'ready') {
    reusable = info.sessionReuse === true;
    clearTimeout(disconnectTimer);
    disconnectTimer = null;
    if (info.waiting && reusable) {
      waitForOffer('processing');
      return;
    }
    // During a network loss the computer can reset the scene or change the
    // reference. Resume a running camera only for its original offer.
    if (reusable && info.offer_id && info.offer_id !== offerId) {
      if (active) stop(false);
      if (info.mode === 'new') {
        sent = confirmed = dropped = pending = base = due = 0;
        limitReached = false;
        $('savedImages').hidden = $('captureSaved').hidden = true;
        numbers();
      }
    }
    offerId = info.offer_id;
    referenceFrame = info.reference_frame;
    $('suggestion').hidden = true;
    submitted = false;
    $('start').hidden = active;
    const mode = info.mode === 'resume';
    if (active && mode !== supplement) {
      stop(false, 'changed');
      wire.close();
      $('start').disabled = true;
      statusText('unpaired', 'offline');
      return;
    }
    supplement = mode;
    if (!mode && !active) sceneLens = undefined;
    setupSteps(mode);
    label('phoneMode', mode ? 'resume' : 'live', info.reference_frame ?? '—');
    label('startLabel', mode ? 'openPickup' : 'openCamera');
    label('confirmLens', mode ? 'startMore' : 'start');
    label('stopLabel', active && !begun ? 'cancel' : mode ? 'stopMore' : 'stop');
    if (mode && /^data:image\/jpeg;base64,[A-Za-z0-9+/]+=*$/.test(info.reference_jpeg || '')) {
      $('referenceImage').src = $('referencePreview').src = info.reference_jpeg;
      $('referencePreview').hidden = false;
      $('reference').hidden = !active || !stream;
    } else if (!mode || !active) clearReference();
    clearTimeout(disconnectTimer);
    disconnectTimer = null;
    pending = 0;
    statusText('connected', 'online');
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      $('start').disabled = true;
      guide('noCamera', 'https', 'blocked');
    } else if (active && stream && begun) {
      armed = false;
      wire.send({type:'begin',offer_id:offerId});
      notice('reconnect');
    } else if (!active) {
      if (mode) guide('more', reusable ? 'samePhone' : 'align');
      else guide('landscape', 'process');
    }
  } else if (state === 'missing' || state === 'denied') {
    if (active) stop(false);
    submitted = false;
    clearReference();
    statusText('unpaired', 'offline');
    guide('pairAgain', 'scan', 'blocked');
  } else {
    if (!active) {
      clearReference();
      if (state === 'offline') guide('offline', 'reconnectTip', 'offline');
      else guide('pairing', 'waiting', 'connecting');
    }
    statusText(state === 'offline' ? 'offline' : 'connecting');
    if (active) {
      armed = false;
      resetPreview(previewMode);
      notice('disconnect');
      disconnectTimer ??= setTimeout(() => !wire.ready && stop(false, 'timeout'), 40000);
    }
  }
}
function waitForOffer(state) {
  if (active) stop(false);
  submitted = true;
  clearReference();
  $('start').hidden = true;
  $('retry').hidden = true;
  statusText('connected', 'online');
  label('phoneMode', supplement ? 'completeMore' : 'complete');
  if (state === 'memory_error') {
    guide('memoryError','retryOffline','blocked');
    return;
  }
  if (state === 'sfm_failed') {
    guide('sfmFailed','retryScene','blocked');
    return;
  }
  if (state === 'failed' || state === 'reference_error') {
    guide('paused', 'needsCheck', 'blocked');
    return;
  }
  const reason = {busy:'gpuBusy',
    latest:'checkLatest',limit:'noMore'}[state] || (limitReached ? 'autoStop':'keepOpen');
  if (state === 'processing') guide('offlinePass', reason, 'processing');
  else guide('complete', reason, 'complete');
}

function receive(msg) {
  if (msg.type === 'suggestions') {
    suggestions(msg);
    return;
  }
  if (msg.type === 'waiting') {
    waitForOffer(msg.status);
    return;
  }
  if (msg.type === 'offer') {
    // Only a user gesture on Start may reopen the physical camera.
    if (active) stop(false);
    connection('ready',{...msg,sessionReuse:true});
    return;
  }
  if (msg.type === 'stopped' && reusable) {
    limitReached = msg.reason === 'frame_limit' || msg.reason === 'map_limit';
    waitForOffer('processing');
  }
  if (msg.type === 'armed' && active && begun) {
    armed = true;
    // A local phone bridge can be newer than the GPU service it connects to.
    const canPreview = msg.preview === 'IMV1';
    resetPreview(canPreview ? previewMode : '');
    $('previewModes').hidden = !canPreview;
    due = 0;
    hint = supplement ? 'match' : 'move';
    notice(hint);
  }
  // "ack" confirms reception. Only the writer can report saved images.
  const ack = msg.type === 'ack' && (!active || (armed && pending));
  if ((ack || (msg.type === 'stopped' && !active)) &&
      Number.isInteger(msg.saved_images) && msg.saved_images >= 0) {
    const count = fmt(msg.saved_images);
    for (const id of ['savedImages','captureSaved']) {
      $(id).hidden = false;
      label(id, 'saved', count);
    }
  }
  // The last replies may arrive after Stop has closed the camera.
  if (ack) confirmed = supplement && Number.isInteger(msg.resume_count) ? msg.resume_count :
    Number.isInteger(msg.received) ? msg.received : confirmed+1;
  if (ack && pending) {
    --pending;
    if (supplement) {
      // Reference overlap is a starting hint, separate from live map registration.
      inliers = msg.resume_inliers;
      if (Number.isFinite(inliers) && inliers >= 12) overlap = true;
      const state = msg.pickup_tracking;
      const status = $('pickupProgress');
      status.hidden = false;
      label('pickupProgress', 'progress', fmt(msg.pickup_registered || 0), fmt(msg.pickup_steps || 0));
      status.classList.toggle('warn', state === 'lost' || state === 'failed');
      if (state === 'lost' || state === 'failed' || state === 'ok') hint = state;
      else hint = overlap ? 'locating' : 'match';
    } else hint = msg.tracking === 'lost' ? 'lost' : msg.tracking === 'init' ? 'init' : '';
    if (tips[msg.hint] && hint !== 'lost' && hint !== 'failed') hint = tips[msg.hint];
    if (active && armed) notice(hint);
    lastAck = performance.now();
  } else if (msg.type === 'stop' && submitted) {
    statusText('ended');
  } else if (msg.type === 'stop' || msg.type === 'error') {
    const reason = serverMessages[msg.message] || (msg.type === 'error' ? 'uploadError' : 'remoteStop');
    stop(false, reason);
    if (msg.type === 'error') {
      guide('paused', '', submitted ? 'blocked' : 'paused');
      label('phoneError', reason);
      $('phoneError').hidden = false;
    }
  }
}
function numbers() {
  $('sent').textContent = fmt(sent);
  $('accepted').textContent = fmt(confirmed);
  $('skip').textContent = fmt(dropped);
  const now = performance.now();
  if (armed && previewMode && lastPreview && now-lastPreview > 4000 && $('previewNote').hidden) {
    label('previewNote','previewIdle');
    $('previewNote').hidden = false;
  }
  if (active && now - measuredAt > 950) {
    $('rateNow').textContent = fmt((sent-base)*1000/(now-measuredAt),1);
    measuredAt = now;
    base = sent;
  }
  if (active && pending && wire.ready && now-lastAck > 10000) wire.open();
}
function stop(signal, reason) {
  ++generation;
  const delivered = signal && active && stream && begun && wire.send({type:'stop'});
  if ((supplement || reusable) && begun) {
    submitted = true;
    clearReference();
    statusText('ended');
  }
  begun = false;
  clearTimeout(disconnectTimer);
  disconnectTimer = null;
  releaseCamera();
  lenses = [];
  lensId = '';
  lensBusy = lensFailed = false;
  $('reference').hidden = true;
  armed = encoding = active = false;
  resetPreview('');
  pending = 0;
  numbers();
  $('rateNow').textContent = '—';
  $('stop').hidden = video.hidden = true;
  $('start').hidden = submitted;
  $('guide').hidden = false;
  notice('');
  if (submitted) {
    if (reusable) {
      if (wire.ready) waitForOffer('processing');
      else {
        guide('paused', reason || 'timeout', 'offline');
        $('retry').hidden = false;
      }
      return;
    }
    guide('completeMore', delivered ? 'processing' : 'verify', 'complete');
    return;
  }
  if (reason) guide(reason === 'permissionDenied' ? 'cameraBlocked' : 'paused', reason, 'paused');
  else if (delivered) guide('complete', 'processing', 'paused');
  else if (supplement) guide('more', 'align');
  else guide('landscape', 'process');
}

function releaseCamera() {
  stream?.getTracks().forEach(track => {
    track.onended = null;
    track.stop();
  });
  stream = null;
  video.srcObject = null;
}

function facingModes(camera) {
  try { return camera.getCapabilities?.().facingMode || []; } catch { return []; }
}

function frontCamera(camera) {
  const facing = facingModes(camera);
  return camera.getSettings?.().facingMode === 'user' ||
    (facing.includes('user') && !facing.includes('environment')) ||
    /\b(front|user|selfie|facetime)\b|前置|正面|前[摄攝镜鏡]/i.test(camera.label || '');
}

function cameraIssue(track) {
  if (!track || track.readyState === 'ended') return 'cameraBusy';
  if (frontCamera(track)) return 'rearOnly';
  if (!supplement || !sceneLens) return '';
  const settings = track.getSettings?.() || {};
  if (sceneLens.id && settings.deviceId && settings.deviceId !== sceneLens.id) return 'lensMismatch';
  if (Number.isFinite(sceneLens.zoom) && Number.isFinite(settings.zoom) &&
      Math.abs(settings.zoom - sceneLens.zoom) > 0.01) return 'lensMismatch';
  return '';
}

function needsLensCheck(track) {
  if (!supplement) return false;
  const settings = track?.getSettings?.() || {};
  return !sceneLens?.id || !settings.deviceId ||
    (Number.isFinite(sceneLens.zoom) && !Number.isFinite(settings.zoom));
}

// Camera IDs and enumeration order do not identify a physical lens.
function rearLensRank(camera) {
  const name = (camera.label || '').trim().toLowerCase().replace(/[-_]/g, ' ');
  if (/\b(front|user|selfie|facetime|ultra\w*|super\s*wide|tele\w*|macro|depth|dual|triple)\b/.test(name) ||
      /前置|正面|超[广廣]|[长長]焦|微距|景深|[双雙三][摄攝广廣镜鏡]/.test(name)) return 0;
  const power = name.match(/(\d+(?:\.\d+)?)\s*[x×](?!\w)/);
  if (power && Number(power[1]) !== 1) return 0;
  const facing = facingModes(camera);
  if (facing?.includes('user') && !facing.includes('environment')) return 0;
  if (/\b(main|primary) camera\b|主摄|主攝|主镜头|主鏡頭/.test(name)) return 3;
  if (!facing?.includes('environment') && !/\b(back|rear|environment)\b|后置|後置|背面/.test(name)) return 0;
  if (power || /\b(main|primary|standard)\b|标准|標準/.test(name)) return 3;
  if (/\bwide(?:angle)?\b|广角|廣角/.test(name)) return 2;
  return /^(back camera|rear camera|(?:后置|後置|背面)(?:摄像头|攝像頭|相机|相機))$/.test(name) ? 1 : 0;
}

// Keep all selectable rear lenses in browser order, even when labels are just numbers.
async function preferredLens(session, track) {
  const devices = await navigator.mediaDevices.enumerateDevices();
  if (session !== generation) return;
  const current = track.getSettings?.().deviceId;
  const front = frontCamera(track);
  const available = devices.filter(d => d.kind === 'videoinput' && d.deviceId &&
    !frontCamera(d) && !(front && d.deviceId === current));
  lenses = [...new Map(available.map(d => [d.deviceId, d])).values()];
  let saved;
  try { if (!supplement) saved = localStorage.getItem(lensKey); } catch {}
  if (lenses.some(d => d.deviceId === saved)) return saved === current ? '' : saved;
  const [best, next] = lenses.map(d => ({id:d.deviceId, rank:rearLensRank(d)}))
    .sort((a,b) => b.rank - a.rank);
  if (best && best.id !== current && (front ||
      (best.rank > rearLensRank(track) && best.rank !== next?.rank))) return best.id;
}

async function openCamera(session, requested) {
  const media = navigator.mediaDevices;
  const defaults = {
    facingMode:{ideal:'environment'}, width:{ideal:1280}, height:{ideal:720}, frameRate:{ideal:30,max:30}
  };
  async function open(deviceId) {
    const video = deviceId ? {...defaults, deviceId:{exact:deviceId}} : defaults;
    const camera = await media.getUserMedia({audio:false, video});
    if (session !== generation) {
      camera.getTracks().forEach(track => track.stop());
      return;
    }
    const track = camera.getVideoTracks()[0];
    const actual = track.getSettings?.().deviceId;
    if (deviceId && ((actual && actual !== deviceId) || frontCamera(track))) {
      camera.getTracks().forEach(t => t.stop());
      throw new Error('Camera selection was not applied');
    }
    stream = camera; // Make cancellation effective while inspecting devices.
    return track;
  }

  // Labels may only become available after the first camera permission grant.
  const locked = supplement && sceneLens?.id;
  let track, preferred = locked || requested;
  if (!preferred) {
    track = await open();
    if (!track) return;
    try { preferred = await preferredLens(session, track); } catch {}
    if (session !== generation) return;
  }
  if (preferred) {
    // Some phones cannot open two cameras at once.
    releaseCamera();
    try {
      track = await open(preferred);
    } catch (error) {
      if (locked || session !== generation || error.name === 'NotAllowedError' || error.name === 'SecurityError') throw error;
      // Skip the unavailable choice for this preview so the next press can advance.
      lenses = lenses.filter(d => d.deviceId !== preferred);
      lensFailed = true;
      preferred = requested ? lensId : '';
      track = await open(preferred);
    }
    if (!track) return;
  }

  // A pickup must keep the original magnification, even if 1x is available.
  const target = supplement ? sceneLens?.zoom : 1;
  try {
    const zoom = track.getSettings?.().zoom;
    const range = track.getCapabilities?.().zoom;
    if (Number.isFinite(target) && Number.isFinite(zoom) && zoom !== target &&
        range?.min <= target && range.max >= target) {
      const advanced = [{zoom:target}];
      try {
        await track.applyConstraints({...track.getConstraints?.(), advanced});
      } catch (error) {
        // Some Chromium versions require zoom separately from video constraints.
        if (session === generation && error.name === 'OverconstrainedError') {
          await track.applyConstraints({advanced});
        }
      }
    }
  } catch {} // Verify the applied setting on the actual track below.
  if (session !== generation) return;
  const sameName = lenses.filter(d => track.label && d.label === track.label);
  lensId = track.getSettings?.().deviceId || preferred ||
    (sameName.length === 1 ? sameName[0].deviceId : '');
  return stream;
}

function updateLensControls() {
  const index = lenses.findIndex(d => d.deviceId === lensId);
  const other = lenses.length > 1 || (lenses.length === 1 && !!lensId && index < 0);
  const busy = !active || begun || lensBusy || !stream || !wire.ready;
  const track = stream?.getVideoTracks()[0];
  const locked = supplement && !!sceneLens?.id;
  const verify = needsLensCheck(track);
  $('matchLens').hidden = !verify;
  $('lensMatches').disabled = busy;
  $('confirmLens').disabled = busy || (verify && !$('lensMatches').checked);
  $('switchLens').disabled = busy || locked || !other;
  if (index < 0) label('lensCount', 'lensCurrent');
  else label('lensCount', 'lensCount', index+1, lenses.length);
  const name = stream?.getVideoTracks()[0]?.label;
  $('lensName').textContent = name && name !== lensId ? name : '';
  label('lensHint', !wire.ready ? 'disconnect' : lensBusy ? 'lensSwitching' :
    verify ? 'lensVerify' : locked ? 'lensLocked' :
    lensFailed ? 'lensFailed' : other ? 'lensHint' : 'lensSingle');
}
$('lensMatches').onchange = updateLensControls;

async function previewLens(deviceId) {
  const session = generation;
  lensBusy = true;
  lensFailed = false;
  $('lensMatches').checked = false;
  updateLensControls();
  try {
    const camera = await openCamera(session, deviceId);
    if (!camera || session !== generation) return;
    const track = camera.getVideoTracks()[0];
    const issue = cameraIssue(track);
    if (issue) return stop(false, issue);
    track.onended = () => {
      if (session === generation && stream === camera) stop(true, 'cameraBusy');
    };
    video.srcObject = camera;
    video.hidden = false;
    await video.play();
    if (session !== generation) return;
    $('lensMatches').checked = false;
    lensBusy = false;
    $('guide').hidden = true;
    $('reference').hidden = !supplement || !$('referenceImage').hasAttribute('src');
    stage('lens');
    updateLensControls();
  } catch (error) {
    if (session === generation) stop(false, error.name === 'NotAllowedError' ? 'permissionDenied' :
      supplement && sceneLens?.id ? 'lensMismatch' : 'cameraBusy');
  }
}

$('switchLens').onclick = () => {
  if (!active || begun || lensBusy || (supplement && sceneLens?.id) || $('switchLens').disabled) return;
  const index = lenses.findIndex(d => d.deviceId === lensId);
  const next = lenses[(index+1) % lenses.length];
  if (next && next.deviceId !== lensId) return previewLens(next.deviceId);
};

function start() {
  if (active || !wire.ready || submitted) return;
  active = true;
  // Set the default only for an explicit start, including a new pickup.
  // Re-arming after a disconnect preserves the user's choice, including Off.
  previewMode = 'gs';
  limitReached = false;
  hint = '';
  inliers = undefined;
  overlap = false;
  $('phoneError').hidden = $('savedImages').hidden = $('captureSaved').hidden = true;
  ++generation;
  $('start').hidden = true;
  $('stop').hidden = false;
  label('stopLabel', 'cancel');
  guide('camera', 'permission', 'opening');
  sent = confirmed = dropped = pending = base = due = 0;
  lastTime = -1;
  measuredAt = performance.now();
  numbers();
  return previewLens();
}

// Reuse the exact preview stream. No begin message or frame callback before confirmation.
$('confirmLens').onclick = () => {
  if (!active || begun || lensBusy || !stream || !wire.ready || submitted) return;
  const session = generation;
  try {
    const track = stream.getVideoTracks()[0];
    const issue = cameraIssue(track);
    if (issue) return stop(false, issue);
    if (needsLensCheck(track) && !$('lensMatches').checked) return updateLensControls();
    if (!supplement) {
      const {deviceId, zoom, facingMode} = track.getSettings?.() || {};
      // A stream-only ID may change on every open. Do not lock a pickup to
      // an unverified ID that cannot be selected from the device list.
      const selectable = facingMode === 'environment' || lenses.some(d => d.deviceId === deviceId);
      sceneLens = {id:selectable ? deviceId : undefined, zoom};
      if (deviceId && facingMode === 'environment') {
        try { localStorage.setItem(lensKey, deviceId); } catch {}
      }
    }
    $('switchLens').disabled = $('confirmLens').disabled = true;
    stage('capturing');
    label('stopLabel', supplement ? 'stopMore' : 'stop');
    measuredAt = performance.now();
    armed = false;
    begun = true;
    notice(wire.send({type:'begin',offer_id:offerId}) ? 'waiting' : 'disconnect');
    const next = video.requestVideoFrameCallback?.bind(video) || window.requestAnimationFrame.bind(window);
    function capture(now) {
      if (session !== generation) return;
      next(capture);
      if (!armed || !wire.ready || now+4 < due || video.currentTime === lastTime || video.readyState < 2) return;
      lastTime = video.currentTime;
      due = (due && now - due < 1000/rate ? due : now) + 1000/rate;
      const w = video.videoWidth, h = video.videoHeight;
      if (!w || !h || w<h) {
        notice('rotate');
        return;
      }
      // Never build a backlog of JPEGs. Each ACK frees one slot.
      if (encoding || wire.ws.bufferedAmount > 524288 || pending >= Math.ceil(.2*rate)+1) {
        ++dropped;
        notice('busy');
        return;
      }
      const cw = Math.min(w,h*16/9), ch = cw*9/16;
      const meta = {type:'frame_meta',capture_ms:Date.now(),media_s:video.currentTime};
      ctx.drawImage(video,(w-cw)/2,(h-ch)/2,cw,ch,0,0,1280,720);
      encoding = true;
      const socket = wire.ws;
      canvas.toBlob(blob => {
        if (session !== generation) return;
        encoding = false;
        if (previewMode && armed) Object.assign(meta,{preview:previewMode,preview_id:previewId});
        if (!blob || socket !== wire.ws || !wire.send(meta) || !wire.send(blob)) { ++dropped; return; }
        if (pending === 0) lastAck = performance.now();
        ++pending;
        ++sent;
        notice(hint);
      },'image/jpeg',.78);
    }
    next(capture);
  } catch (error) {
    if (session === generation) stop(false, error.name === 'NotAllowedError' ? 'permissionDenied' : 'cameraBusy');
  }
};

$('start').onclick = start;
$('stop').onclick = () => stop(true);
$('retry').onclick = () => wire.open();
for (const button of document.querySelectorAll('[data-fps]')) {
  button.onclick = () => {
    rate = Number(button.dataset.fps);
    due = 0;
    for (const option of button.parentElement.children) option.setAttribute('aria-pressed',String(option === button));
  };
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden && active) stop(true, 'hidden');
});
window.addEventListener('pagehide', () => {
  if (active) stop(true);
  clearReference();
  wire.close();
});
window.addEventListener('pageshow', e => { if (e.persisted) wire.open(); });
label('referenceCaption', 'hideRef');
label('phoneMode', 'live');
label('startLabel', 'openCamera');
label('stopLabel', 'stop');
guide('pairing', 'waiting', 'connecting');
localize();
setInterval(numbers, 300);
wire.open();
