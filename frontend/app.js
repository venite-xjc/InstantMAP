import {createLibrary,libraryText} from './library.js';
import {createReview} from './review.js';
import {sampleScene} from './garden.js';
import {SparseViewer} from './scene.js';
import {GSControls,CameraKeys,createOrbitGuide} from './gscontrols.js';

const $=id=>document.getElementById(id), one=s=>document.querySelector(s);
const dict={
 ...libraryText,
 scoresTitle:['逐帧质量与筛选','View quality and selection'],filterTitle:['质量筛选','Quality filter'],
 finalQuality:['训练视角均值','Mean view scores'],trainQuality:['训练采样均值','Training samples'],mixedQuality:['逐帧均值','Mean view scores'],
 trainSource:['各视角最近一次全分辨率训练时的分数','Last full-resolution training score for each view'],
 mixedSource:['训练中记录各视角分数，未覆盖的视角用训练结束后的渲染补齐。','Training samples with final renders for missing views.'],
 matchAny:['任一低于','Either below'],matchAll:['同时低于','Both below'],
 lowLimit:['低于','below'],ignoreLimit:['不限','Off'],thresholdTitle:['按阈值批量选择','Select by threshold'],
 selectMatches:['加入选择','Add matches'],badThreshold:['PSNR 需为非负数，SSIM 需在 −1 到 1 之间。','PSNR must be nonnegative and SSIM between −1 and 1.'],
 filterTip:['留空表示不限。已选视角会保留，未评分的视角会跳过。','Leave a field blank to ignore it. Existing selections are kept and unscored views skipped.'],
 filterGuide:['按阈值批量选择','Select by threshold'],
 filterGuideTip:['打开「质量筛选」，设置 PSNR 或 SSIM 下限。选择「任一低于」或「同时低于」，点「加入选择」。再逐帧勾选或取消，核对后确认剔除。','Open Quality filter and enter a PSNR or SSIM limit. Choose Either below or Both below and click Add matches. Adjust the checked views before confirming exclusions.'],scoreOrder:['相机顺序','Camera order'],
 lowestPsnr:['PSNR 从低到高','Lowest PSNR'],lowestSsim:['SSIM 从低到高','Lowest SSIM'],
 calculating:['逐帧评分中…','Scoring views…'],liveSamples:['实时抽样','Live samples'],
 awaitingScores:['等待可评分的渲染帧','Waiting for rendered views'],
 noScores:['暂无逐帧评分','Scores unavailable'],sfmOnly:['仅 SfM · 无渲染评分','SfM only · no rendered scores'],
 sourceNeeded:['请在重建设置中重新选择原图目录','Select the original image folder in settings'],
 scoreMissing:['未评分','Not scored'],couldNotLoad:['加载评分失败，点击重试','Could not load scores. Click to retry'],
 markView:['选择此帧','Select view'],unmarkView:['取消本帧','Deselect view'],shortBox:['框选相机','Box select'],
 selectPoses:['在 SfM 视图中框选相机','Box-select SfM cameras'],
 boxHint:['拖框选择相机中心，点按切换单个相机 · Esc 退出','Drag around camera centers or tap a camera · Esc to exit'],
 nothingInside:['框内没有可选的相机中心','No camera centers in this area'],
 exclude:['剔除所选','Exclude selected'],clearMarks:['取消选择','Deselect all'],reviewMarked:['确认剔除视角','Review exclusions'],
 clearOnly:['取消全部选择，保留所有视角','Clear the selection without excluding any views'],
 reviewHelp:['手动剔除指南','How to exclude views'],returnToViews:['返回选择','Back to selection'],
 reviewIntro:['如何手动剔除视角','How to exclude views'],
 manualTitle:['手动剔除视角','Exclude views manually'],
 manualGuide:['可按 PSNR、SSIM 批量筛选，也可在时间轴选帧或在 SfM 点云中框选相机。点「取消选择」只会清空选择。点「剔除所选」核对列表，确认后用其余图片重建，原图保留。','Filter by PSNR or SSIM, select a timeline view or box-select cameras in the SfM cloud. Deselect all clears the selection. Choose Exclude selected, review the list and confirm to rebuild. Originals are kept.'],
 manualLive:['扫描中确认的剔除会在停拍时生效。','During a scan, confirmed exclusions take effect when you stop.'],
 reviewChoose:['在时间轴上选帧','Select a view on the timeline'],
 reviewChooseTip:['点击时间轴回看画面，点「选择此帧」做标记。有 3DGS 评分时，可以从曲线低谷开始检查。','Click the timeline to inspect a view and choose Select view. If you have 3DGS scores, start with dips in the curves.'],
 reviewBoxTip:['在 SfM 点云中点「框选相机」，拖框圈住相机中心。可以多次框选，点按单个相机可切换选中状态。','In the SfM cloud, click Box select and drag around camera centers. Repeat to add views or click one camera to toggle its selection.'],
 reviewClearTip:['「取消本帧」只取消当前帧的标记。「取消选择」清空所有标记，模型保持不变。','Deselect view clears one mark. Deselect all clears every mark. Your model stays unchanged.'],
 reviewApplyTip:['点「剔除所选」核对列表，至少保留 3 个视角。确认后用剩余照片重建，原图和已保存的模型都会保留。','Click Exclude selected and review the list. Keep at least 3 views. Confirm to rebuild with the remaining photos. Originals and saved models are preserved.'],
 keepThree:['至少保留 3 个有效视角。','Keep at least 3 valid views.'],
 keepThreeEach:['补拍时，原场景至少保留 3 个已定位视角，新增照片至少保留 3 张。','Keep at least 3 registered views from the original scene and 3 new photos from this scan.'],
 markTip:['点击相机回看画面。勾选只会选中视角，核对并确认后才会剔除。','Click a camera to inspect it. Checking views only selects them. Review and confirm to exclude them.'],
 keepOriginals:['原图和已保存的模型都会保留。用其余图片重新估计位姿并重建。','Original photos and saved models are kept. Poses and the scene will be rebuilt from the remaining views.'],
 deferNote:['原图会保留。标记的图片在本轮停拍后排除，当前实时预览不变。','Originals stay on disk. Selected views are excluded when you stop. Live preview continues.'],
 confirmRebuild:['剔除并重建','Exclude and rebuild'],confirmDefer:['停拍后剔除','Exclude on stop'],
 deferred:['已标记，停拍时剔除','Queued for exclusion on stop'],marked:['已标记','Marked'],
 reviewStale:['模型已变化，请重新选择','The model changed. Select the views again.'],
 excludedAlready:['已剔除','Excluded'],reviewOnly:['当前版本仅供查看','Read-only model'],
 noScoreHint:['点云模式可框选相机。PSNR 和 SSIM 需要 3DGS 渲染。','Box-select cameras here. PSNR and SSIM require a 3DGS render.'],
 scoreHint:['与输入图像对比，曲线越低表示该视角的渲染误差越大。','Lower values indicate a weaker match to the input photo.'],
home:['首页','Home'],quickHelp:['入门指南','Quick guide'],
 startTitle:['开始快速三维重建','Fast 3D reconstruction'],
 startIntro:['从不同角度拍摄同一场景，生成点云和三维模型。','Build a 3D scene from photos, video or a live scan.'],
 importTitle:['从照片或视频重建','Use photos or video'],
 importDesc:['选择服务端的图片文件夹或视频文件','Choose a folder of images or a video on the server'],
 liveDesc:['扫码链接手机，快速交互式重建你身边的任何场景','Scan the QR code to map a scene in real time'],
 openSaved:['历史场景与任务','Scene history'],
 returnJob:['返回离线任务','Back to offline job'],returnLive:['继续手机会话','Resume phone session'],
 showPoses:['相机轨迹','Camera path'],
 demoHint:['Garden · 拖动旋转，滚轮缩放','Garden · Drag to orbit, scroll to zoom'],
 shortBrowse:['浏览','Browse'],resultType:['重建内容','Output'],
 moreOptions:['高级设置','Advanced options'],
 modeSparse:['只计算相机位置和稀疏点云，适合检查拍摄覆盖。','Recover camera poses and sparse points to check coverage.'],
 modeModel:['同时生成可从新视角查看的三维模型。','Also build a 3D model to explore from new viewpoints.'],
 sequentialTip:['按拍摄顺序排列的连拍照片可开启序列优化。','Use sequential matching for photos in capture order.'],
 movieTip:['已为视频开启序列优化。FPS 决定每秒抽取的帧数。','Sequential matching is on. FPS sets the number of frames sampled per second.'],
 pickFiles:['选择图片文件夹或视频','Choose photos or a video'],
 prepFiles:['请使用从多个角度拍摄的清晰画面，相邻画面要有重叠。','Choose sharp views of the same scene from different angles, with overlap between views.'],
 changeFiles:['更换素材','Change input'],setupReady:['确认设置后，点击「开始重建」。','Review your settings and click Reconstruct.'],
 stepInput:['选择素材','Select input'],stepMode:['设置重建','Configure'],stepResult:['查看结果','Review'],
 stepPhone:['扫码连接','Pair phone'],stepCapture:['移动拍摄','Capture'],stepFinish:['停拍优化','Refine'],
 pairTitle:['用手机扫描场景','Scan a scene with your phone'],
 pairIntro:['手机和电脑连接同一网络，用手机相机扫描二维码。','Join the same network on both devices, then scan the QR code with your phone.'],
 cameraIntro:['在手机上点「打开相机」，确认取景后点「开始采集」。围绕目标慢慢移动，保持相邻画面重叠。','Tap Open camera on your phone. Check the preview and tap Start capture. Move slowly and keep views overlapping.'],
 phoneDisabled:['请先启用手机服务，或使用照片和视频离线重建。','Enable the phone service, or use offline reconstruction with photos or video.'],
 guideFolder:['在运行服务的电脑上找到素材。选中包含照片的文件夹，或直接打开视频文件。','Find your files on the computer running the service. Select a folder containing photos or open a video file.'],
 guideMode:['只看相机与点云，选「仅 SfM」。想从新视角浏览，保留「SfM + 3DGS」。点击「开始重建」。','Choose SfM only for poses and points, or keep SfM + 3DGS for new views. Click Reconstruct.'],
 guideResult:['拖动旋转，滚轮缩放，双击设置中心。用时间轴切换相机，点击「保存结果」选择目录。','Drag to rotate, scroll to zoom and double-click to set the pivot. Scrub the timeline to visit a camera, then save your result.'],
 guideFinish:['停拍后自动离线重建。在原手机上点击「补拍」即可继续。需要参考图时，先在时间轴或补拍建议中选中相机，点击「发送当前帧到手机作参考」。再次停拍即可更新模型。','Stop to rebuild offline. Tap Add views on the same phone to continue. For a reference, select a camera on the timeline or in Suggested views, then click Send current view to phone. Stop again to update the model.'],
 introActions:['查看相机操作','Camera controls'],showQR:['显示连接二维码','Show QR code'],
 connectionInfo:['连接详情','Connection details'],
 phoneOnline:['已连接','Connected'],phoneSaved:['已配对','Paired'],phoneIdle:['未连接','Not connected'],
 pickupTitle:['补拍','Add views'],refitTitle:['停拍后离线重建','Offline rebuild'],
 referenceStatus:['手机参考','Phone reference'],pairPickup:['扫码连接手机','Scan to pair'],
 connectFirst:['先在上方扫码连接手机，再从参考视角附近开始补拍。','Pair your phone above, then start near the reference view.'],
 changeDeviceTip:['重新扫码将替换当前手机的配对','Pairing another phone replaces the current pairing'],
 referenceTip:['从时间轴或补拍建议中选择相机，发送该帧原图供手机取景。','Pick a camera on the timeline or in Suggested views to send its original photo to the phone.'],
 shootingTips:['拍摄提示','Capture tips'],
 startTip:['横握手机，从有纹理的区域开始。','Hold your phone sideways and start near visible detail.'],
 moveTip:['沿目标缓慢侧移，相邻画面至少重叠一半。','Move sideways slowly. Keep at least half of each view in the next one.'],
 finishTip:['手机可预览 3DGS，停拍后还可补拍。','A 3DGS preview opens as you scan. Stop to refine, then add more views if needed.'],
 phaseBusy:['正在处理所选素材，完成后将自动显示结果。','Your scene will open when processing finishes.'],
 missingFiles:['此目录没有可用图片。打开下一级目录或选择视频。','No supported photos here. Open a subfolder or choose a video.'],

 sfmFailed:['SfM 重建失败','SfM reconstruction failed'],
 trackingLost:['相机跟踪丢失','Tracking lost'],
 guideTitle:['补拍建议','Suggested views'],
 guideComplete:['定位检查','Pose review'],
 guideFilled:['后续视角已覆盖原轨迹缺口，当前无需重复补拍。','Later views cover the gap in the camera path. No need to repeat that pass.'],
 guideFailed:['从有纹理的位置重新开始，慢慢横移，保持相邻画面重叠。','Start again near visible detail. Move sideways slowly and keep adjacent views overlapping.'],
 guideLost:['退回到刚才成功定位的位置，保持手机朝向，缓慢接近。','Return to the last tracked view. Match its orientation and approach slowly.'],
 guideGap:['定位失败。从参考视角开始，沿缺失的路径慢慢补拍。','Pose unavailable. Start at the reference view and slowly retrace the gap.'],
 guideSupport:['匹配点少。把附近有纹理的物体一起拍进去。','Few matches. Include nearby textured objects in the shot.'],
 guideError:['定位误差较大。放慢移动速度，从邻近角度重拍。','High pose error. Slow down and rescan from nearby angles.'],
 guideBaseline:['视差不足。保持目标居中，向侧面移动补拍。','Too little parallax. Keep the subject centered and step sideways.'],
 guidePhoto:['局部画质偏低。靠近该区域，从不同角度缓慢补拍。','Low image quality. Move closer and capture the area from several angles.'],
 guideCoverage:['覆盖不足。保持画面重叠，向未拍全的区域移动。','Limited coverage. Move toward the gap while keeping the views overlapping.'],
 guideLeft:['画面左侧','Left of image'],guideRight:['画面右侧','Right of image'],
 guideUp:['画面上方','Top of image'],guideDown:['画面下方','Bottom of image'],guideCenter:['画面中央','Image center'],
 guideRejected:['定位失败的照片已排除，原图保留。','Unregistered photos excluded. Originals kept.'],
 guideExcluded:['已排除','Excluded'],guideWeak:['低质量','Weak'],guidePending:['待定位','Pending'],
 guideSource:['原图','Source'],guideArea:['补拍区域','Rescan area'],
 warnReplace:['本页替换未保存结果前提醒','Warn before replacing unsaved results in this tab'],
 rerunHint:['重建后保留上一版，可在下方切换对比。','Compare this model with the previous version below.'],
 rerunStarted:['正在重建当前场景，可继续查看已有模型。','Rebuilding this scene. You can keep exploring the current model.'],
 rerunFailed:['重建失败，已保留原有模型。','Rebuild failed. Your previous model is still available.'],
 renderChannels:['渲染通道','Render channel'],
 depthTip:['深度 · 当前画面统一归一化，近处暖、远处冷','Depth · Colors adapt to the current view. Warm is near and cool is far.'],
 channelDepth:['深度','Depth'],channelNormal:['法线','Normals'],
 refitTrainer:['训练器','Trainer'],
 refitFast:['InstantPGSR · 快速','InstantPGSR · Fast'],
 refitFull:['InstantPGSR · 全量','InstantPGSR · Full'],
 refitHint:['实时预览使用 InstantGS，停拍后按此设置优化。','InstantGS runs the live preview. This choice applies when you stop.'],
 refitOnly:['实时预览和停拍重建均使用 InstantGS。安装 InstantPGSR V2 后可切换停拍训练器。','InstantGS handles live previews and offline rebuilds. Install InstantPGSR V2 for more rebuild options.'],
 refitNext:['本轮已开始重建，修改将用于下一轮停拍。','Reconstruction has started. Changes apply the next time you stop.'],
 refitSaving:['正在同步停拍设置…','Updating the capture settings…'],
 refitFailed:['停拍设置未生效，已恢复服务端设置。','The change failed. Server settings have been restored.'],
 trainer:['高斯训练','Gaussian trainer'],
 pgsrInstall:['启用 InstantPGSR','Enable InstantPGSR'],
 pgsrRepair:['重新编译 InstantPGSR','Rebuild InstantPGSR'],
 pgsrUpgrade:['InstantPGSR V1 · 升级以启用快速和全量模式','InstantPGSR V1 · Upgrade for Fast and Full'],
 zipdepthUpgrade:['更新 InstantPGSR 以支持 ZipDepth','Update InstantPGSR for ZipDepth'],
 zipdepthInstall:['启用 ZipDepth 深度监督','Enable ZipDepth supervision'],
 zipdepthEngine:['构建 ZipDepth 的 TensorRT 引擎','Build the ZipDepth TensorRT engine'],
 zipdepthSetting:['重置 ZipDepth 推理后端','Reset the ZipDepth backend'],
 trainerHelpHost:['在 GPU 主机的项目目录，使用已配置的环境运行','Run in the configured environment from the project directory on the GPU host'],
 trainerRefresh:['保存当前工作后重启服务。','Save your work and restart the service.'],
 trainerReload:['完成后刷新本页。','Reload this page when complete.'],
 supervision:['全图监督','Plane supervision'],
 planeFast:['快速 · 每步一张','Fast · one view per step'],
 planeFull:['全量 · 每步整批','Full · all batch views'],
 planeHint:['用单视图深度和法线约束高斯平面。','Uses single-view depth and normals to constrain Gaussian planes.'],
 zipdepth:['ZipDepth 深度监督','ZipDepth supervision'],
 zipdepthHint:['使用 ZipDepth 预测的深度约束训练，默认权重 0.5，每次增减 0.1。支持时自动加入局部结构监督。','Guide training with ZipDepth at a default weight of 0.5. The arrows adjust it by 0.1. Local supervision is automatic when supported.'],
 zipdepthWeight:['权重','Weight'],
 zipdepthInvalid:['ZipDepth 权重须大于 0 且不超过 10。','ZipDepth weight must be greater than 0 and at most 10.'],
 legacyWeights:['请重新编译 InstantPGSR 以使用更高的权重。','Rebuild InstantPGSR to use higher weights.'],
 distortionWeight:['Distortion Loss 权重','Distortion loss weight'],
 distortionHint:['收拢同一视线上的多层表面。范围 0–10，设为 0 可关闭。','Reduce the spread of surfaces along each ray. Set 0 to disable. Maximum 10.'],
 distortionInvalid:['Distortion Loss 权重须在 0–10 之间。','Distortion loss weight must be between 0 and 10.'],
 zipdepthUnavailable:['此服务当前无法使用 ZipDepth。','ZipDepth is unavailable on this server.'],
 planeExport:['保存 COLMAP、高斯 PLY 及首个视角的平面数据。','Save COLMAP, Gaussian PLY and plane maps for the first view.'],
 refreshMobile:['刷新地址','Refresh address'],refreshQR:['刷新二维码','Refresh QR'],
 addressChecked:['已检查手机连接地址','Phone address checked'],addressUpdated:['手机连接地址已更新','Phone address updated'],
 qrUpdated:['二维码已更新','QR code updated'],
 saveLocation:['保存位置','Save location'],changeFolder:['更改','Change'],chooseLocation:['选择保存位置','Choose save location'],
 parentFolder:['上一级','Parent folder'],
 serverPath:['输入服务端目录路径','Enter a server folder path'],defaultFolder:['默认位置','Default'],goFolder:['前往','Go'],
 createFolder:['新建文件夹','New folder'],folderName:['文件夹名称','Folder name'],create:['创建','Create'],
 noFolders:['没有可选的子目录，可直接使用当前目录。','No subfolders. You can use this folder.'],
 invalidLocation:['请选择可用位置下已存在的目录。','Choose an existing folder under an available location.'],
 insideResult:['不能保存到已有结果内部，请选择其他目录。','Choose a folder outside an existing result.'],
 readOnlyFolder:['当前目录不可写，请选择其他目录。','This folder is read-only. Choose another folder.'],
 alreadyExists:['名称已存在，请换一个名称或保存位置。','This name already exists. Change the name or save location.'],
 toLight:['切换至浅色模式','Switch to light mode'],toDark:['切换至深色模式','Switch to dark mode'],
 keySpeed:['键盘速度','Keyboard speed'],speedDefault:['恢复默认','Reset'],
 moveSpeed:['移动速度','Movement'],turnSpeed:['转头与滚转','Look and roll'],
 controls:['操作指南','Controls'],navView:['三维视图','3D viewport'],
 navMouse:['鼠标与触控','Mouse and touch'],navKeys:['键盘','Keyboard'],
 navOrbit:['轨迹球旋转','Trackball rotation'],navPan:['平移画面','Pan the view'],
 navZoom:['缩放','Zoom'],navLook:['原地转头','Look around in place'],
 navPick:['设置轨迹球中心','Set trackball center'],navDouble:['双击','Double-click'],
 pivotWaiting:['正在定位…','Locating surface…'],pivotHit:['已设置旋转中心','Rotation center set'],
 pivotMiss:['这里没有可选的点，请双击物体表面','No point here. Double-click a surface.'],
 pivotFailed:['暂时无法定位，请重试','Could not locate the surface. Try again.'],
 navPitch:['向上看 / 向下看','Look up / down'],navYaw:['向左看 / 向右看','Look left / right'],
 navRoll:['绕相机 Z 轴左倾 / 右倾','Roll left / right about camera Z'],
 navMove:['前后移动','Move forward or back'],navSide:['向左或向右移动','Move left or right'],
 navRise:['下降或上升','Move down or up'],navFast:['按住加速','Hold to move faster'],
 navFrames:['上一个或下一个相机','Previous or next camera'],
 navHint:['双击物体设置旋转中心。拖动时十字标出中心，空心圈标出起点。按住左键回到起点即可还原本次旋转。沿边缘拖动可滚转，按 R 复位。','Double-click to set the pivot. During a drag the cross marks the pivot and the hollow circle marks your starting point. Drag back to the start to undo the rotation. Drag along the edge to roll. Press R to reset.'],
 navDrag:['左键拖动 · 单指拖动','Drag · One finger'],navRight:['右键 · Shift + 拖动 · 双指拖动','Right drag · Shift + drag · Two fingers'],
 navWheel:['滚轮 · 双指捏合','Wheel · Pinch'],navAlt:['Alt / ⌥ + 拖动','Alt / ⌥ + drag'],
 guard:['几何约束','Geometry'],guardTip:['训练中根据多视角深度抑制飞点，并限制过大的高斯','Suppress free-space floaters and limit oversized Gaussians during training'],
 backgroundScan:['正在后台评估画质，可以先浏览或补拍。','Checking quality in the background. You can explore or add views.'],
 scanFailed:['画质检查未完成，离线模型仍可查看。','Quality checks are unavailable. The model is ready.'],
 untilView:['停拍到模型就绪','Stop to model ready'],stopTail:['停拍收尾','Capture shutdown'],reloadGS:['模型载入','Model load'],
 residentGS:['首帧准备','First frame'],writeGS:['写出模型','Model export'],workerWait:['启动及其他','Startup & other'],
 prepareGS:['训练准备','Training setup'],
 clearScene:['清除重置','Reset'], clearDone:['场景已清空，可以重新开始','Scene cleared. Ready to start.'],
 startOver:['在手机上点「打开相机」，确认取景后点「开始采集」拍摄新场景。','Tap Open camera on your phone, then Start capture for a new scene.'],
 cancelReset:['返回','Back'],confirmReset:['确认清除重置','Clear scene'],
 discardOnline:['停止当前实时任务并清空视图。已保存的原图、日志和导出文件会保留，当前场景将无法直接续拍。已连接的手机可以继续拍摄新场景。','Stop this live task and clear the viewer. The photos, logs and exports stay on disk. This scene will no longer resume here. Your paired phone can start a new capture.'],
 discardOffline:['清空离线视图和输入设置。已保存的结果仍可从历史打开。','Clear inputs and the offline view. Saved results remain in History.'],
 discardPreview:['清空离线视图和输入设置。当前预览尚未保存，确认后将无法恢复。','Clear inputs and the offline view. This unsaved preview will be lost.'],
 discardRunning:['停止当前任务并清空离线视图。已保存的文件会保留。','Stop this task and clear the offline viewer. Saved files will be kept.'],
 paired:['手机已连接','Phone connected'],sleeping:['配对保留中 · 请回到原手机页面','Paired · return to your phone tab'],
 reuseHelp:['在手机上点击补拍按键即可进行补拍。','Tap Add views on your phone to continue scanning.'],
 sendRef:['发送当前帧到手机作参考','Send current view to phone'],sentRef:['已更新手机参考图','Phone reference updated'],otherDevice:['换手机','Switch phone'],
 unpair:['解除配对','Unpair'],vram:['可用 / 总显存','Free / total VRAM'],
 lowMemory:['当前显存不足以载入全部照片。','There is not enough free GPU memory to load all the photos.'],
 noMemory:['本轮无法直接重试。请检查已保存的原图，释放显存后从离线重建打开。','This scan cannot be retried here. Check the saved photos, free GPU memory, then open them in Offline.'],
 outOfMemory:['显存不足','Out of GPU memory'],
 retryOffline:['重试离线重建','Retry offline'],
 retryLoad:['重新加载模型','Reload model'],
 retryLoadHint:['模型已保存。释放显存后可直接重新加载，无需再次训练。','Your model is saved. Free GPU memory and reload it without retraining.'],
 retryPhotos:['原图已保留。释放显存后可直接重试，无需重新拍摄。','Your photos are saved. Free GPU memory and retry without rescanning.'],
 retryMore:['本轮照片和上一版模型均已保留。释放显存后可继续用这批照片重建。','Your photos and previous model are saved. Free GPU memory and retry with these photos.'],
 retrySettings:['重试时将使用当前设置。','The retry will use these settings.'],
 retryStarted:['正在用已保存的照片重建。','Rebuilding from saved photos.'],
 retryBatch:['重试重建','Retry reconstruction'],
 freeGPU:['请等待其他 GPU 任务结束，或关闭暂时不用的 GPU 应用，释放显存后再试。','Wait for other GPU tasks to finish or close unused GPU apps, then retry.'],
 checkLogs:['请查看服务端日志。','Check the server logs for details.'],
 latestOnly:['在下方「查看版本」中切回最新离线版即可补拍。','Select the latest offline model under View model below to add views.'],
 imageLimit:['本场景已达采集上限，请保存模型后新建采集。','This scene reached the capture limit. Save the model and start a new scene.'],
 offline:['离线重建','Offline'], live:['手机扫描','Phone scan'], sparse:['SfM 点云','SfM cloud'], cams:['显示相机与轨迹','Show camera path'],grid:['地面网格','Ground grid'],center:['重置视角','Reset view'],full:['切换全屏','Toggle full screen'],in:['放大','Zoom in'],out:['缩小','Zoom out'],camera:['相机','Camera'],play:['播放 / 暂停','Play / pause'],back:['上一帧','Previous'],next:['下一帧','Next'],follow:['跟随最新相机','Follow latest'],hints:['双击设中心 · 拖动旋转 · R 复位','Double-click to focus · Drag to rotate · R to reset'],
 newJob:['重建设置','Reconstruction'], results:['历史结果','History'],input:['输入目录或视频','Image folder or video'],browse:['选择目录或输入服务端路径','Browse or enter a server path'],only:['仅 SfM','SfM only'],video:['视频序列优化','Sequential'],autoSave:['完成后自动保存','Save automatically'],width:['限宽 (0 原图)','Width (0 full)'],run:['开始重建','Reconstruct'],phone:['手机连接','Phone'],phoneHelp:['用同一局域网内的手机扫码。结束采集后会自动用全部照片进行离线重建。','Scan on the same network. Stopping capture starts an offline pass on all images.'],
 pair:['连接手机','Pair phone'],finish:['停止采集并离线重建','Stop and reconstruct'],extend:['补拍新视角','Add views'],rerun:['重新离线重建','Rebuild offline'],fresh:['新建采集','New capture'],version:['查看版本','View model'],summary:['重建数据','Scene metrics'],registered:['已注册 / 输入','Registered'],points:['稀疏点','Sparse points'],gaussians:['高斯数量','Gaussians'],detail:['SfM 阶段明细','SfM breakdown'],save:['保存结果','Save results'],close:['关闭','Close'],saved:['已保存','Saved'],saveAs:['另存为','Save as'],name:['结果目录名','Result folder name'],server:['服务端文件','Server files'],choose:['选择当前目录','Use this folder'],roots:['可用位置','Available locations'],noResults:['暂无已保存的结果','No saved models'],noItems:['当前目录没有子目录或视频','No subfolders or videos'],images:['张图片','images'],cancel:['取消任务','Cancel job'],running:['重建中','Reconstructing'],saving:['保存中','Saving'],failed:['失败','Failed'],cancelled:['已取消','Cancelled'],ready:['已完成','Complete'],idle:['待机','Idle'],stream:['初始实时版','Original stream'],previous:['上轮离线版','Previous offline'],pickup:['补拍实时版','Live additions'],final:['最新离线版','Latest offline'],round:['轮次','Round'],training:['全量离线重建中','Rebuilding all views'],capturing:['采集中','Capturing'],waiting:['等待相机','Waiting for camera'],loading:['正在载入','Loading'],weak:['建议补拍','Check views'],init:['正在初始化','Initializing'],error:['重建失败','Reconstruction failed'],lost:['正在重新连接','Reconnecting'],noPhone:['未启用手机服务','Phone service disabled'],total:['计算耗时','Compute time'],wall:['处理总耗时','Processing time'],perFrame:['最近一帧','Latest frame'],reproj:['重投影误差','Reproj. error'],rate:['注册率','Registration rate'],prep:['读取与导出','I/O / export'],decode:['读取图像','Read images'],gs:['训练 3DGS','Train 3DGS'],sfm:['求解相机','Solve cameras'],export:['导出模型','Export model'],done:['完成','Done'],pose:['位姿与准备','Pose / prep'],frontend:['读图、特征与匹配','Images and matching'],verify:['几何验证','Verification'],calibration:['标定','Calibration'],relative:['相对位姿','Relative poses'],rotation:['旋转平均','Rotation averaging'],position:['全局定位','Positioning'],ba:['光束法平差','Bundle adjustment'],triangulate:['三角化','Triangulation'],handoff:['数据传递','Handoff'],retry:['重新求解','Retry'],badName:['请使用新的目录名','Choose a new folder name'],failedConn:['服务连接已断开，请刷新页面','Connection lost. Refresh this page.'],empty:['选择输入，开始重建','Choose an input to begin'],emptyHint:['可打开已经保存的场景','You can also open a saved result'],scan:['使用手机浏览器扫描二维码，5 分钟内有效。首次使用请允许相机权限。','Scan within five minutes. Allow camera access in your phone browser.'],hintAdd:['从参考图附近开始，慢慢移向新区域。','Start near the reference view and move slowly into the new area.'],hintLive:['正在接收照片并更新模型。停止后会自动进行离线重建。','Updating the scene as photos arrive. Stop to rebuild offline.'],hintBusy:['离线求解中，可继续浏览已有模型。','Rebuilding offline. You can still explore the current model.'],hintStream:['扫码连接手机，实时预览场景','Pair your phone to preview the scene'],inactive:['尚未连接','Not connected'],noGPU:['显卡正在工作，请等待当前重建完成','GPU busy. Wait for reconstruction to finish.'],more:['补拍','Added'],ms:['毫秒','ms'],filename:['请先选择图片目录或视频文件','Choose an image folder or video'],unknown:['请求失败，请重试','Request failed. Try again.'],unsaved:['临时结果，打开其他场景前请先保存','Temporary result. Save it before opening another scene.'],cancelHint:['取消将停止当前任务','Cancel stops the current job'],failure:['请检查输入图像的重叠和清晰度','Check image overlap and sharpness'],offlineFailed:['离线重建未完成','Offline pass failed'],exportNote:['将 COLMAP 和高斯 PLY 保存到服务端','Save COLMAP and Gaussian PLY on the server'],newWarn:['当前预览尚未保存，继续将替换此预览。','Your preview is unsaved. Continue and replace it?'],ref:['参考相机','Reference'],frame:['帧','Frame'],count:['已接收','Received'],matching:['按拍摄顺序匹配相邻帧与跨帧图像','Use sequential matching for ordered images'],quality:['训练视图','Training views']
};
// Private browsing can disallow storage. Preferences still work for the current tab.
function preference(key){
  try {
    const value=localStorage.getItem(key);
    if(value!==null)return value;
    const prior=localStorage.getItem(key.replace('instantmap.','rayomap.')) ?? localStorage.getItem(key.replace('instantmap.','imap.'));
    if(prior!==null)remember(key,prior);
    return prior;
  }catch{return null}
}
function remember(key,value){try{localStorage.setItem(key,value)}catch{}}
let lang=preference('instantmap.language')==='en'?1:0;
const tr=k=>dict[k]?.[lang]??k;
const art={
 trash:'M3 6h18M9 6V3h6v3M5 6l1 14q0 1 1 1h10q1 0 1-1l1-14M10 10v7M14 10v7',
 copy:'M9 8h10q2 0 2 2v9q0 2-2 2H9q-2 0-2-2v-9q0-2 2-2M4 16H3V4q0-1 1-1h11v2',
 rank:'M4 6h2M4 12h2M4 18h2M10 6h11M10 12h8M10 18h5',
 flag:'M5 22V4m0 1c5-5 9 5 16 0v10c-7 5-11-5-16 0',
 select:'M3 8V3h5M16 3h5v5M21 16v5h-5M8 21H3v-5M3 12h.1M21 12h.1M12 3h.1M12 21h.1M9 9h6v6H9Z',
 home:'M3 10 12 3l9 7v10H15v-6H9v6H3z',
 book:'M12 6c-3-2-6-2-10-2v15c4 0 7 0 10 2 3-2 6-2 10-2V4c-4 0-7 0-10 2v15',
 chevron:'m9 5 7 7-7 7',
 photos:'M6 5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2zM2 8v11a3 3 0 0 0 3 3h12M6 15l4-4 3 3 4-5 5 5M12 7.6a1.2 1.2 0 1 1-2.4 0 1.2 1.2 0 1 1 2.4 0Z',
 scanPhone:'M6 9V4a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v5M6 15v5a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2v-5M3 12h18M11 18h2',
 refresh:'M20 5v5h-5m-11 9v-5h5M20 10A8.3 8.3 0 0 0 5 7m-1 7a8.3 8.3 0 0 0 15 3',
 go:'M5 12h14m-6-6 6 6-6 6',
 moon:'M20.8 14.1A9.1 9.1 0 0 1 9.9 3.2 9 9 0 1 0 20.8 14.1Z',
 sun:'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5',
 shrink:'M3 9h6V3m6 0v6h6m0 6h-6v6m-6 0v-6H3',
 upDir:'m15 5-7 7 7 7',
 scene:'M3 8V4h4m10 0h4v4m0 8v4h-4M7 20H3v-4M12 6l5.5 3v6L12 18l-5.5-3V9L12 6Zm-5.5 3 5.5 3 5.5-3M12 12v6',
 timer:'M20 14a8 8 0 1 1-16 0 8 8 0 1 1 16 0M12 14l3-3M10 2h4M12 2v3M18 8l2-2',
 mouse:'M5 9a7 7 0 0 1 14 0v6a7 7 0 0 1-14 0ZM12 6v4',
 gpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
 send:'M21 3 3 10l8 3 3 8 7-18ZM11 13 21 3',
 phone:'M8 2h8q3 0 3 3v14q0 3-3 3H8q-3 0-3-3V5q0-3 3-3M10 18h4',
 dots:'M5 12h.01M12 12h.01M19 12h.01',
 sliders:'M4 7h3m4 0h9M4 17h9m4 0h3M7 5h4v4H7zM13 15h4v4h-4z',
 pulse:'M2 12h5l3-8 4 16 3-8h5',
 photo:'M4 7h3l2-3h6l2 3h3q2 0 2 2v9q0 2-2 2H4q-2 0-2-2V9q0-2 2-2M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
 target:'M3 8V4h5m8 0h5v4m0 8v4h-5M8 20H3v-4M15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0',
 splat:'M19.8 4.2a11 6 135 1 0-15.6 15.6 11 6 135 1 0 15.6-15.6ZM16.3 7.7a6 2.5 135 1 0-8.6 8.6 6 2.5 135 1 0 8.6-8.6Z',
 speed:'M3 7h4m4 0h10M3 17h10m4 0h4M7 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0M13 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
 clear:'M4 7V3m0 4h4M4 7a9 9 0 1 1-1 9M9 10l6 6m0-6-6 6',
 stack:'M2 7 12 2l10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',signal:'M8 8a6 6 0 0 0 0 8m8-8a6 6 0 0 1 0 8M5 4a11 11 0 0 0 0 16M19 4a11 11 0 0 1 0 16M11 12a1 1 0 1 0 2 0 1 1 0 1 0-2 0',
 globe:'M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0M2 12h20M12 2c-6 5-6 15 0 20 6-5 6-15 0-20',
 cube:'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10',cloud:'M12 3h.1M7 6h.1M17 6h.1M12 9h.1M3 9h.1M21 9h.1M3 15h.1M21 15h.1M7 18h.1M17 18h.1M12 15h.1M7 12h.1M17 12h.1M12 21h.1',cam:'M3 5h12v14H3zM15 10l6-4v12l-6-4',grid:'M6 6h12l5 12H1zM10 6 8 18M14 6l2 12M5 10h14M3 14h18',
 reset:'M2 12h4m12 0h4M12 2v4m0 12v4M4 12a8 8 0 1 0 16 0 8 8 0 1 0-16 0M11 12h2',
 full:'M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6',plus:'M4 12h16M12 4v16',minus:'M4 12h16',play:'M6 4v16l14-8z',pause:'M8 5v14M16 5v14',back:'M6 5v14m12-14L9 12l9 7z',next:'M18 5v14M6 5l9 7-9 7z',history:'M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l3 2',
 folder:'M2 6q0-2 2-2h5l3 3h8q2 0 2 2v9q0 2-2 2H4q-2 0-2-2zM3 10h18',qr:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h3v3h4M14 20h2M21 14h.1M21 21h.1',save:'M12 3v12m-5-5 5 5 5-5M3 15v5h18v-5',x:'M6 6l12 12M18 6 6 18'
};
function icon(k){return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="'+(['play','next','back'].includes(k)?'currentColor':'none')+'" stroke="currentColor" stroke-width="'+(k==='cloud'||k==='pause'?3:1.75)+'" stroke-linejoin="round" stroke-linecap="round"><path d="'+art[k]+'"/></svg>'}
document.querySelectorAll('[data-i]').forEach(e=>e.innerHTML=icon(e.dataset.i));

function localize(){
  document.documentElement.lang=lang?'en':'zh-CN';
  document.querySelectorAll('[data-t]').forEach(e=>e.textContent=tr(e.dataset.t));
  document.querySelectorAll('[data-tip]').forEach(e=>{e.title=tr(e.dataset.tip);e.setAttribute('aria-label',e.title)});
  $('source').placeholder=tr('browse');$('output').placeholder=tr('name');
  $('output').setAttribute('aria-label',tr('name'));
  $('folderPath').placeholder=tr('serverPath');$('folderName').placeholder=tr('folderName');
  $('folderName').setAttribute('aria-label',tr('folderName'));
  $('video').parentNode.title=tr('matching');
  one('#lang span').textContent=lang?'中文':'EN';
  $('viewport').setAttribute('aria-label',tr('navView'));
  $('channelDepth').title=tr('depthTip');
  $('frame').setAttribute('aria-label',tr('camera'));
}
localize();
let timer;
function toast(s){$('toast').textContent=String(s);$('toast').hidden=false;clearTimeout(timer);timer=setTimeout(()=>$('toast').hidden=true,5500)}
function warn(err){
  let s=err.message||String(err);
  if(/ZipDepth is unavailable/i.test(s))s=tr('zipdepthUnavailable');
  else if(/Choose a new output name|File exists/i.test(s))s=tr('alreadyExists');
  else if(/Invalid save location|Unsafe output path/.test(s))s=tr('invalidLocation');
  else if(/Inside existing result/.test(s))s=tr('insideResult');
  else if(/Read-only save location|Permission denied/.test(s))s=tr('readOnlyFolder');
  else if(/output (name|directory)/i.test(s))s=tr('badName');
  if($('folders').open){text('folderError',s);show('folderError',true);return}
  if(!modal.open)return toast(s);
  let p=$('modalError');
  if(!p){p=tag('p');p.id='modalError';$('body').append(p)}
  p.textContent=s;
}
const act=(id,fn)=>$(id).onclick=()=>Promise.resolve().then(fn).catch(warn);
const show=(id,ok)=>$(id).toggleAttribute('hidden',!ok);
const text=(id,s)=>{const el=$(id);if(el.textContent!==String(s??''))el.textContent=s};
function active(id,ok){
  $(id).classList.toggle('active',!!ok);
  $(id).setAttribute('aria-pressed',String(!!ok));
}
const tag=(name,s,cls)=>{let e=document.createElement(name);if(s!=null)e.textContent=s;if(cls)e.className=cls;return e};
const num=n=>Number.isFinite(n)?n.toLocaleString('en-US'):'–';
const secs=n=>Number.isFinite(n)?n>=1?n.toFixed(2)+' s':Math.round(n*1000)+' ms':'–';
const modeBusy=j=>['saving','running'].includes(j?.state);
let token=one('meta[name=local-key]').content;
one('meta[name=local-key]').remove();

let renewing;
async function refreshAccess(){
  // A restarted service rotates the local key. Keep the current page and inputs.
  if(!renewing)renewing=fetch('/',{cache:'no-store',redirect:'error',signal:AbortSignal.timeout(7000)})
    .then(r=>r.text()).then(s=>{
      const value=new DOMParser().parseFromString(s,'text/html').querySelector('meta[name=local-key]')?.content;
      if(/^[0-9a-f]{64}$/.test(value)&&value!==token){token=value;context=''}
    }).catch(()=>{}).finally(()=>{renewing=null});
  await renewing;
}

class Channel{
  constructor(path,ready,receive){
    Object.assign(this,{path,ready,receive,n:0,requests:new Map()});this.open();
  }
  open(){
    const ws=this.ws=new WebSocket('ws://'+location.host+'/ws/'+this.path);
    ws.binaryType='arraybuffer';
    ws.onopen=()=>ws.send(JSON.stringify({type:'auth',token}));
    ws.onmessage=e=>{
      const bin=e.data instanceof ArrayBuffer;
      const m=bin?this.meta:JSON.parse(e.data);
      if(!m)return;
      if(m.type==='ready'){this.connected=true;this.ready?.();return}
      if(!bin&&['binary','meta'].includes(m.type)){this.meta=m;return}
      const req=this.requests.get(m.id);
      if(req){
        this.requests.delete(m.id);clearTimeout(req.timer);
        if(m.type==='error'){
          const reason=m.code==='keep_three'?'keepThree':m.code==='keep_three_each'?'keepThreeEach':null;
          req.reject(new Error(reason?tr(reason):lang&&/[\u4e00-\u9fff]/.test(m.message)?tr('unknown'):m.message));
        }
        else req.resolve(bin?e.data:(m.value??m));
      }else if(m.type==='error')warn(tr('unknown'));
      else this.receive?.(m);
    };
    ws.onclose=async e=>{
      this.connected=false;
      for(const r of this.requests.values()){clearTimeout(r.timer);r.reject(new Error(tr('failedConn')))}
      this.requests.clear();
      if(this.path==='jobs'){$('chip').classList.remove('up');text('device',tr('lost'));paint()}
      if(this.path==='view'&&online)text('mobileState',tr('lost'));
      if(e.code===4401)await refreshAccess();
      setTimeout(()=>this.open(),2000);
    };
  }
  send(type,arg={}){
    if(!this.connected)throw Error(tr('failedConn'));
    this.ws.send(JSON.stringify({type,...arg}));
  }
  call(type,arg={}){
    const id=++this.n;
    return new Promise((resolve,reject)=>{
      this.send(type,{...arg,id});
      const timeout=['export_phone','history','preview_delete','delete_history'].includes(type)?300000:type==='render'||type==='picture'?60000:45000;
      const timer=setTimeout(()=>{this.requests.delete(id);reject(new Error(tr('unknown')))},timeout);
      this.requests.set(id,{resolve,reject,timer});
    });
  }
}

let home=true,navigated=false,browseSeq=0;
let online=false, kind='sfm', train=true, job={state:'idle'}, live={state:'stopped'}, cat={},mobile=true;
const preferredView={online:null,offline:null};
const workspace=()=>online?'online':'offline';
const lastView={online:null,offline:null};
let jobRevision=0, rerunPending=false, pendingVariant=null, exported=null;
let ids=[],frame=-1,playing=0,context='',hasCloud=false,hasImage=false,keepLatest=true;
let working=false,queued=false,coarse=false,lastDraw=0,pending=false,modalMode='',sparseCount=0;
const modal=one('dialog');
let pivotTimer,updateGuide;
function pivotFeedback(state){
  clearTimeout(pivotTimer);
  updateGuide=null;
  const label={waiting:'pivotWaiting',hit:'pivotHit',miss:'pivotMiss',failed:'pivotFailed'}[state];
  show('orbitGuide',state==='orbit');
  show('pivotMark',state==='hit'||state==='orbit');
  show('pivotStatus',!!label);
  if(label){
    text('pivotStatus',tr(label));
    pivotTimer=setTimeout(()=>pivotFeedback(),state==='hit'?950:1800);
  }
}
function onOrbit(axes,box,from,initialAxes){
  if(!axes) return pivotFeedback();
  if(!updateGuide){
    pivotFeedback('orbit');
    updateGuide=createOrbitGuide($('orbitGuide'),box,from,initialAxes);
  }
  updateGuide(axes);
}
// Project the world axes into the actual SfM view, including any roll.
const axisNodes=[...$('orientation').querySelectorAll('g')];
function orient({right,up,front}){
  axisNodes.forEach((node,i)=>{
    const x=30*right[i],y=-30*up[i];
    const [line,point,label]=node.children;
    line.setAttribute('x2',x);line.setAttribute('y2',y);
    point.setAttribute('cx',x);point.setAttribute('cy',y);
    label.setAttribute('x',x);label.setAttribute('y',y);
    node.style.opacity=Math.min(1,Math.hypot(x,y)/13)*(front[i]>.65 ? .65 : 1);
  });
}
const viewer=new SparseViewer($('cloud'),{onCamera:f=>pick(f),onPivot:pivotFeedback,onOrbit,onView:orient});
const sample=sampleScene($('sampleCloud'));
const themeKey='instantmap.theme';
function applyTheme(value){
  const dark=value==='dark',theme=dark?'dark':'light',button=$('theme');
  document.documentElement.dataset.theme=theme;
  one('meta[name="theme-color"]').content=dark?'#101215':'#ffffff';
  button.dataset.tip=dark?'toLight':'toDark';
  button.title=tr(button.dataset.tip);
  button.setAttribute('aria-label',button.title);
  button.querySelector('i').innerHTML=icon(dark?'sun':'moon');
  viewer.setOptions({theme});
  sample.redraw();
}
applyTheme(preference(themeKey));
$('theme').onclick=()=>{
  const theme=document.documentElement.dataset.theme==='dark'?'light':'dark';
  applyTheme(theme);
  remember(themeKey,theme);
};
window.addEventListener('storage',e=>{if(e.key===themeKey)applyTheme(e.newValue)});
let inspection,renderChannel='rgb',imageEpoch=0;
const channelButtons={rgb:'channelRgb',depth:'channelDepth',normal:'channelNormal'};
const hasPlanes=()=>online?live.backend==='instantpgsr'&&['offline','previous'].includes(live.variant):
  job.metrics?.backend==='instantpgsr'||(!job.metrics?.backend&&!!job.metrics?.pgsr);
const hasChannels=()=>cat.render_channels?.includes('depth')??!!live.phone_refit;
function releaseImage(){
  ++imageEpoch;hasImage=false;
  const img=$('gs'),url=img.src;
  img.hidden=true;img.removeAttribute('src');
  if(url.startsWith('blob:'))URL.revokeObjectURL(url);
  show('patch',false);
}
function updateChannels(){
  const planes=dataReady()&&hasChannels()&&hasPlanes()&&metrics().gaussians;
  if(!planes&&renderChannel!=='rgb'){renderChannel='rgb';releaseImage()}
  show('renderChannels',planes&&kind==='gs');
  for(const [channel,id] of Object.entries(channelButtons))active(id,channel===renderChannel);
}
function selectChannel(next){
  if(next===renderChannel||kind!=='gs'||!dataReady())return;
  if(next!=='rgb'&&(!hasPlanes()||!hasChannels()))return;
  renderChannel=next;releaseImage();
  updateChannels();redraw();
}
for(const [channel,id] of Object.entries(channelButtons))act(id,()=>selectChannel(channel));
function patch(){
  const img=$('gs'),v=inspection;
  const enabled=online&&v?.box?.length===4&&kind==='gs'&&renderChannel==='rgb'&&hasImage&&img.naturalWidth>0&&frame===v.frame;
  show('patch',enabled);
  if(!enabled)return;
  const scale=Math.min(img.clientWidth/img.naturalWidth,img.clientHeight/img.naturalHeight);
  const w=img.naturalWidth*scale,h=img.naturalHeight*scale,[x,y,r,b]=v.box;
  Object.assign($('patch').style,{left:((img.clientWidth-w)/2+x*w)+'px',top:((img.clientHeight-h)/2+y*h)+'px',
    width:((r-x)*w)+'px',height:((b-y)*h)+'px'});
  text('patch',Number.isFinite(v.patch_psnr)?v.patch_psnr+' dB':tr('guideArea'));
}
$('gs').onload=patch;
window.addEventListener('resize',patch);
const renderer=new GSControls($('gs'),{
  request:(_,moving)=>redraw(moving),onPivot:pivotFeedback,onOrbit,
  pick:params=>{
    params.width=Math.max(320,Math.min(1600,$('gs').naturalWidth||800));
    return online?phone.call('render',params):api.call('picture',{serial:job.serial,params});
  }
});
function takeControl(){
  if (inspection) {inspection=null;patch()}
  if (playing) play(false);
  if (keepLatest && online && ids.length) {keepLatest=false;timeline()}
}
for(const el of [$('cloud'),$('gs')])for(const evt of ['pointerdown','wheel','dblclick']){
  el.addEventListener(evt,takeControl);
}
const streaming=()=>live.state==='live'||live.resume_state==='capturing';
const building=()=>['running','loading'].includes(live.offline_state)||live.resume_state==='training';
const occupied=()=>streaming()||building()||['loading','waiting'].includes(live.state);
const memoryFailure=()=>!building()&&!!(live.offline_memory_error||live.resume_memory_error);
const retryAvailable=()=>!!live.can_retry_offline&&!occupied();
const dataReady=()=>online?live.ready:job.state==='ready'||(job.state==='saving'&&!!job.metrics);
const metrics=()=>online?live:job.metrics||{};
const key=()=>online?['phone',live.run_id,live.variant,live.resume_round,live.variant==='pickup'?live.pickup_id:''].join('/'):
  ('job/'+(job.model_id??job.serial));
// The ruler, slider and counter use the same one-based position in the
// registered camera list. Source frame IDs can be sparse or out of order.
const review=createReview({
  viewer,tr,toast,dialog,action,tag,modal,stop:takeControl,
  state:()=>({
    key:context,ids,frame,lang,online,sparse:kind==='sfm',ready:!home&&!!dataReady(),
    supported:online?live.view_quality:cat.view_quality,gaussians:!!metrics().gaussians,
    liveEdit:online?live.can_exclude:undefined,qualityPending:online&&!!live.quality_pending,
    streaming:online&&streaming(),busy:online?building()||retryAvailable()||modeBusy(job)||rerunPending||!!refitPending||!!pendingVariant:pending||modeBusy(job)||occupied(),
    input:!online&&$('source').dataset.path||'',serial:job.serial,
    target:online?{run_id:live.run_id,round:live.resume_round??0,variant:live.variant||'stream',
      ...(live.variant==='pickup'?{pickup_id:live.pickup_id}:{})}:null
  }),
  inspect:id=>{takeControl();pick(id)},
  ensureCameras:()=>{
    viewer.setOptions({cameras:true,path:true});active('cameras',true);
  },
  request:(on,type,payload)=>(on?phone:api).call(type,payload),
  exclude:async (on,payload)=>{
    if(on)return phone.call('exclude_views',payload);
    const rev=++jobRevision;
    pending=true;paint();
    try{
      const next=await api.call('exclude_views',payload);
      if(rev===jobRevision)setJob(next);
    }finally{pending=false;paint()}
  }
});
const ticks=$('ticks'), scrubber=one('.scrubber'), seek=$('seekHint');
let rulerWidth=0, rulerCount=-1;
function buildRuler(){
  if(!rulerWidth||rulerCount===ids.length)return;
  const count=rulerCount=ids.length;
  seek.hidden=true;
  ticks.replaceChildren();
  if(count<2)return;
  const span=count-1, spacing=Math.max(56,String(count).length*8+24);
  const step=distance=>{
    const unit=10**Math.floor(Math.log10(Math.max(1,distance)));
    return unit*[1,2,5,10].find(m=>m*unit>=distance);
  };
  const major=step(span*spacing/rulerWidth);
  const minor=Math.max(1,major/(major%10===0?10:major%5===0?5:2));
  const tick=(n,numbered)=>{
    const mark=tag('span',numbered?n:null,numbered?'major':'minor');
    mark.style.left=(n-1)*100/span+'%';
    ticks.append(mark);
  };
  tick(1,true);
  for(let n=minor;n<count;n+=minor){
    if(n<=1)continue;
    tick(n,n%major===0&&Math.min(n-1,count-n)*rulerWidth/span>=spacing*.8);
  }
  tick(count,rulerWidth>=spacing);
}
new ResizeObserver(([entry])=>{
  const width=Math.floor(entry.contentRect.width);
  if(width===rulerWidth)return;
  rulerWidth=width;rulerCount=-1;buildRuler();
}).observe(ticks);
$('frame').addEventListener('pointermove',e=>{
  if(e.pointerType==='touch'||ids.length<2)return;
  const rect=ticks.getBoundingClientRect();
  const ratio=Math.min(1,Math.max(0,(e.clientX-rect.left)/Math.max(1,rect.width)));
  const i=Math.round(ratio*(ids.length-1));
  seek.textContent=review.hint(i);
  const inset=Math.min(rect.width*.5,Math.max(60,seek.textContent.length*3.8));
  seek.style.left=Math.max(inset,Math.min(rect.width-inset,rect.width*i/(ids.length-1)))+'px';
  seek.hidden=false;
});
for(const ev of ['pointerleave','pointercancel','blur'])$('frame').addEventListener(ev,()=>seek.hidden=true);
function timeline(){
  let i=Math.max(0,ids.indexOf(frame));
  $('frame').max=Math.max(0,ids.length-1);$('frame').value=i;
  scrubber.style.setProperty('--fill',100*i/Math.max(1,ids.length-1)+'%');
  buildRuler();
  $('index').style.setProperty('--places',String(ids.length).length+'ch');
  $('index').replaceChildren(tag('b',ids.length?i+1:'–'),document.createTextNode(' / '+(ids.length||'–')));
  $('frame').setAttribute('aria-valuetext',$('index').textContent);
  if(online)text('referenceIndex',ids.length?'#'+(i+1):'');
  $('index').title=ids.length?tr('frame')+' '+frame:'';
  for(const b of ['frame','play','back','next'])$(b).disabled=ids.length<2;
  show('follow',online&&streaming());active('follow',keepLatest);
  updateGuidance();review.sync();
}
function pick(f,follow=false,notify=true){
  if(f==null||!ids.includes(f))return;
  // A live render may legitimately trail the latest camera by a few frames.
  if(f!==frame&&!(follow&&keepLatest&&online&&streaming()))++imageEpoch;
  pivotFeedback();
  inspection=null;patch();frame=f;keepLatest=follow;
  viewer.select(f);renderer.select(f,{reset:true,notify:notify&&kind==='gs'});timeline();
}
function move(step){
  if(ids.length)pick(ids[(ids.indexOf(frame)+step+ids.length)%ids.length]);
}
function play(value){
  if(!value&&playing&&kind==='gs')redraw(false);
  clearInterval(playing);playing=value?setInterval(()=>{if(!working)move(1)},160):0;
  one('#play i').innerHTML=icon(value?'pause':'play');
}
function mode(k,user=false){
  if(k==='gs'&&!metrics().gaussians)return;
  if(user)preferredView[workspace()]=k;
  if (kind!==k) {keys.stop();pivotFeedback();if(kind==='gs')releaseImage()}
  kind=k;patch();
  updateChannels();
  const sparse=k==='sfm';
  show('cloud',sparse&&hasCloud);show('gs',!sparse&&hasImage);
  viewer.enabled=sparse;renderer.enabled=!sparse;
  for(let name of ['grid','cameras'])show(name,sparse);
  active('sparse',sparse);active('gaussian',!sparse);review.sync();
  placeholder();
  if(dataReady()&&(online||!sparse||!hasCloud))redraw(false);
}
// Show a single next action while there is no model to manipulate.
function placeholder(){
  const ready=dataReady(), ok=ready&&(kind==='sfm'?hasCloud:hasImage);
  show('empty',!ok);
  show('orientation',!!ok&&kind==='sfm');
  $('viewport').classList.toggle('vacant',!ok);
  if(ok||home)return;
  const path=($('source').dataset.path||'').trim(), busy=modeBusy(job);
  const lost=online&&['failed','lost'].includes(live.guidance?.state);
  let title,desc,art='scene',step=-1;
  if(ready){
    title=tr('loading');
  }else if(online){
    if(memoryFailure()){
      title=tr('outOfMemory');desc=tr('freeGPU');art='gpu';
    }else if(!building()&&(lost||live.offline_sfm_failed||live.resume_sfm_failed)){
      const failed=liveState()==='sfmFailed';
      title=tr(failed?'sfmFailed':'trackingLost');
      desc=tr(failed?'guideFailed':'guideLost');art='target';
    }else if(!occupied()&&(live.state==='error'||live.offline_state==='failed')){
      title=tr('offlineFailed');desc=(!lang&&live.offline_message)||tr('checkLogs');art='stack';
    }else if(occupied()){
      step=building()?2:1;
      title=tr(building()?'training':streaming()?'capturing':live.state==='loading'?'loading':'waiting');
      desc=tr(building()?'hintBusy':'cameraIntro');art=building()?'cube':'photo';
    }else{
      step=live.phone_connected?1:0;
      title=tr(!mobile?'noPhone':step?'paired':'pairTitle');
      desc=tr(!mobile?'phoneDisabled':step?'cameraIntro':'pairIntro');
      art=step?'scanPhone':'qr';
      if(modeBusy(job))desc=tr('noGPU');
    }
  }else if(busy){
    title=job.detail==='ZipDepth'?'ZipDepth':tr(job.stage||job.state);
    desc=tr('phaseBusy');art='stack';step=2;
  }else if(job.state==='failed'&&job.memory_error){
    title=tr('outOfMemory');desc=tr('freeGPU');art='gpu';
  }else if(job.state==='failed'){
    title=tr('error');desc=job.error||tr('failure');art='target';
  }else{
    step=path?1:0;
    title=path?path.split('/').filter(Boolean).pop()||path:tr('pickFiles');
    desc=tr(path?'setupReady':'prepFiles');
    if(path&&$('source').dataset.count)desc=$('source').dataset.count+' '+tr('images')+' · '+desc;
    art=!path?'photos':$('video').disabled?'cam':'folder';
  }
  const box=$('stageIntro'),button=$('stageAction');
  if(box.dataset.art!==art){
    box.dataset.art=art;one('.stageArt i').innerHTML=icon(art);
  }
  box.classList.toggle('processing',ready||(!online&&busy)||(online&&building()));
  one('#stageIntro strong').textContent=title;
  one('#stageIntro small').textContent=desc||'';
  const pick=!online&&!ready&&!busy&&!(job.memory_error&&path);
  show('stageAction',pick);
  if(pick){
    button.querySelector('span').textContent=tr(path?'changeFiles':'pickFiles');
    button.className=path?'link':'primary';
    button.disabled=$('browse').disabled;
  }
  show('steps',step>=0);
  const steps=$('steps'),signature=[online,lang,step].join();
  if(steps.dataset.key!==signature){
    steps.dataset.key=signature;
    const labels=online?['stepPhone','stepCapture','stepFinish']:['stepInput','stepMode','stepResult'];
    steps.replaceChildren(...labels.map((key,i)=>{
      const li=tag('li',tr(key),i<step?'complete':'');
      if(i===step)li.setAttribute('aria-current','step');
      li.prepend(tag('span',i<step?'✓':i+1));return li;
    }));
  }
}
act('stageAction',browseRoots);
function modeHints(){
  text('modeNote',tr(train?'modeModel':'modeSparse'));
  text('advancedNote',tr($('video').disabled?'movieTip':'sequentialTip'));
}
function taskActions(){
  const path=($('source').dataset.path||'').trim();
  const busy=modeBusy(job);
  one('#run span').textContent=tr(busy?'cancel':job.state==='failed'&&job.memory_error&&path?'retryBatch':'run');
  $('browse').disabled=busy||pending||!api.connected;
  $('run').disabled=pending||rerunPending||occupied()||job.state==='saving'||!api.connected||(!path&&!busy);
  $('resetBatch').disabled=pending||!api.connected;
  show('runNotice',occupied());
  text('runNotice',occupied()?tr('noGPU'):'');
  show('resetBatch',!!path||busy||job.state!=='idle');
  $('source').readOnly=busy||pending;
  modeHints();
}

function updateScene(){
  renderer.lens(metrics());
  if(context!==key()){
    const saved=lastView[workspace()];
    const restore=saved?.key===key();
    const want=preferredView[workspace()]??(online?'gs':'sfm');
    keys.stop();
    renderer.select(-1,{notify:false});
    clearInterval(playing);playing=0;context=key();play(false);ids=[];frame=-1;keepLatest=true;inspection=null;
    renderChannel=restore&&hasPlanes()?saved.channel:'rgb';releaseImage();hasCloud=false;sparseCount=0;lastDraw=0;
    if(online&&live.frame_ids?.length)ids=live.frame_ids;
    if(restore&&!online)ids=saved.ids;
    if(restore&&ids.includes(saved.frame)&&!saved.follow)pick(saved.frame,false,false);
    else if(ids.length)pick(online?ids.at(-1):ids[0],online,false);
    timeline();mode(want==='gs'&&metrics().gaussians?'gs':'sfm');
  }else if(online&&Array.isArray(live.frame_ids)){
    ids=live.frame_ids;
    if(!ids.length){frame=-1;inspection=null;patch();timeline()}
    else if((keepLatest&&frame!==ids.at(-1))||!ids.includes(frame))pick(ids.at(-1),true,false);
    else timeline();
  }
  if(kind==='sfm'&&metrics().gaussians&&(preferredView[workspace()]??(online?'gs':'sfm'))==='gs')mode('gs');
  updateChannels();
  if(dataReady()&&(!hasCloud&&kind==='sfm'||!hasImage&&kind==='gs')&&!working)redraw(false);
}
function redraw(moving=false){
  if(home||!dataReady())return;
  coarse=moving;queued=true;
  if(!working)draw();
}
async function draw(){
  if(home||!queued||working||!dataReady())return;
  working=true;queued=false;
  // Entering a new offline model directly in 3DGS still needs the camera table.
  const init=!online&&kind==='gs'&&!ids.length;
  const sparse=kind==='sfm'||init, current=context, channel=online?phone:api, epoch=imageEpoch;
  const width=coarse||playing||online&&streaming()?760:Math.min(1600,Math.max(880,Math.round($('viewport').clientWidth*devicePixelRatio)));
  const params={...renderer.params(),frame:frame<0||online&&keepLatest?-1:frame,width,quality:coarse?78:92};
  if(!sparse&&hasChannels())params.channel=renderChannel;
  try{
    const packet=online?await channel.call('render',sparse?{sparse:true}:params):await channel.call(sparse?'scene':'picture',{serial:job.serial,params});
    if(current!==context||!dataReady()||(!init&&sparse!==(kind==='sfm'))||(!sparse&&epoch!==imageEpoch))return;
    if(sparse){
      viewer.load(packet,{preserve:hasCloud});hasCloud=true;sparseCount=viewer.pointCount;
      ids=[...viewer.frameIds];
      if(!ids.includes(frame))pick(online?ids.at(-1):ids[0],online,false);
      viewer.select(frame);timeline();
      if(kind==='sfm'){show('cloud',true);viewer.resize()}
      else if(init&&ids.length)queued=true;
      if(online&&!live.points)text('points',num(sparseCount));
    }else{
      const next=URL.createObjectURL(new Blob([packet],{type:'image/jpeg'}));
      const old=$('gs').src;
      $('gs').src=next;
      if(old.startsWith('blob:'))URL.revokeObjectURL(old);
      hasImage=true;if(kind==='gs')show('gs',true);
    }
    placeholder();
  }catch(e){
    if(context===current&&epoch===imageEpoch){
      if(!sparse&&renderChannel!=='rgb')selectChannel('rgb');
      if(!(online&&occupied()))warn(e);
    }
  }
  finally{working=false;lastDraw=performance.now();if(queued)requestAnimationFrame(draw)}
}
setInterval(()=>{
  if(online&&dataReady()&&streaming()&&!working&&performance.now()-lastDraw>(kind==='gs'?95:980))redraw(false);
},90);
act('play',()=>play(!playing));act('back',()=>move(-1));act('next',()=>move(1));
$('frame').oninput=e=>{play(false);pick(ids[+e.target.value])};
act('follow',()=>{if(keepLatest)pick(frame);else pick(ids.at(-1),true)});
act('sparse',()=>mode('sfm',true));act('gaussian',()=>mode('gs',true));
const navigator3d=()=>kind==='sfm'?viewer:renderer;
for(const [name,factor] of [['center',0],['plus',1.2],['minus',1/1.2]])act(name,()=>{
  keys.stop();takeControl();
  if (factor) navigator3d().zoomBy(factor);else navigator3d().reset();
});
active('grid',true);
for(const control of ['grid','cameras'])act(control,()=>{
  const v=!viewer.options[control];viewer.setOptions(control==='grid'?{grid:v}:{cameras:v,path:v});active(control,v);
});
function expand(){
  const expanded=$('viewport').classList.toggle('max');
  one('#full i').innerHTML=icon(expanded?'shrink':'full');
  $('full').setAttribute('aria-pressed',String(expanded));
  if(kind==='gs')redraw(false);
}
act('full',expand);
function help(){
  keys.stop();
  const body=dialog(tr('controls'),'navigation');
  const group=(title,entries)=>{
    const list=tag('div',null,'controlsList');
    for(const [label,command] of entries){
      const item=tag('div',null,'row');
      item.append(tag('span',tr(label)),tag('kbd',command));
      list.append(item);
    }
    body.append(tag('h3',tr(title)),list);
  };
  body.append(tag('p',tr('navHint')));
  group('navMouse',[['navPick',tr('navDouble')],['navOrbit',tr('navDrag')],['navPan',tr('navRight')],
    ['navZoom',tr('navWheel')],['navLook',tr('navAlt')]]);
  group('navKeys',[['navMove','W / S'],['navSide','A / D'],['navRise','Q / E'],
    ['navPitch','I / K'],['navYaw','J / L'],['navRoll','U / O'],
    ['navFast','Shift'],['navFrames','[   ]'],['center','R']]);
}
act('navHelp',help);
function reviewGuide(){
  if(!home){takeControl();review.endBox()}
  const body=dialog(tr('manualTitle'),'intro');
  const list=tag('ol',null,'guideSteps');
  for(const [title,copy] of [['reviewChoose','reviewChooseTip'],['filterGuide','filterGuideTip'],['shortBox','reviewBoxTip'],
    ['clearMarks','reviewClearTip'],['exclude','reviewApplyTip']]){
    const li=tag('li');
    li.append(tag('strong',tr(title)),tag('p',tr(copy)));list.append(li);
  }
  body.append(list);
  if(home||online)body.append(tag('p',tr('manualLive')));
}
act('reviewHelp',reviewGuide);
act('startReview',reviewGuide);
function setupCameraRates(){
  const button=$('speedButton'),panel=$('speedPanel'),store='instantmap.keyboardSpeed';
  const rates={move:1,turn:1};
  let saved;
  try{saved=JSON.parse(preference(store))}catch{}
  const save=()=>{try{localStorage.setItem(store,JSON.stringify(rates))}catch{}};
  for(const key of Object.keys(rates)){
    const input=$(key+'Rate'),value=saved?.[key];
    if(Number.isFinite(value)&&value>=+input.min&&value<=+input.max)input.value=value;
    const sync=()=>{
      rates[key]=input.valueAsNumber;
      const label=rates[key]+'×';
      text(key+'Value',label);
      input.setAttribute('aria-valuetext',label);
      input.style.setProperty('--rate',100*(input.valueAsNumber-input.min)/(input.max-input.min)+'%');
    };
    sync();
    input.oninput=()=>{sync();save()};
    // Release focus after dragging so WASD immediately controls the view.
    input.onpointerup=()=>button.focus({preventScroll:true});
  }
  function toggle(open,restore=false){
    panel.hidden=!open;
    button.setAttribute('aria-expanded',String(open));
    if(restore)button.focus({preventScroll:true});
  }
  button.onclick=()=>toggle(panel.hidden);
  $('speedClose').onclick=()=>toggle(false,true);
  $('speedReset').onclick=()=>{
    for(const key of Object.keys(rates)){
      const input=$(key+'Rate');
      input.value=input.defaultValue;
      input.oninput();
    }
  };
  const outside=e=>{
    if(!panel.hidden&&!panel.contains(e.target)&&!button.contains(e.target))toggle(false);
  };
  document.addEventListener('pointerdown',outside,true);
  document.addEventListener('focusin',outside);
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&!panel.hidden){
      e.preventDefault();e.stopPropagation();toggle(false,true);
    }
  },true);
  return ()=>rates;
}
const keys=new CameraKeys({
  rates:setupCameraRates(),
  current:navigator3d,ready:()=>!home&&!modal.open&&!$('folders').open&&dataReady()&&(kind==='sfm'?hasCloud:hasImage),
  start:takeControl,next:move,help:()=>home?guide(false):help(),
  exit:()=>{if (!review.endBox()&&$('viewport').classList.contains('max')) expand()}
});
// Home is a view of the current session. It never clears a job or opens a model.
function renderHome() {
  const busy=modeBusy(job)||pending||rerunPending;
  $('startBrowse').disabled=busy||!api.connected;
  $('startHistory').disabled=busy||!api.connected;
  show('startStorage',!!cat.locations);
  if(cat.locations){
    text('homePath',cat.locations.state);
    $('startStorage').title=cat.locations.state;
  }
  show('resumeJob',busy||job.state==='ready'||!!$('source').dataset.path);
  show('resumePhone',!!(live.ready||live.phone_connected||live.phone_paired||occupied()||retryAvailable()));
  text('resumeJobText',[tr('returnJob'),job.name].filter(Boolean).join(' · '));
  text('resumePhoneText',tr('returnLive')+' · '+tr(liveState()));
  show('record',streaming());
}
function presentPage(){
  one('main').classList.toggle('welcome',home);
  show('startPanel',home);show('viewport',!home);show('inspector',!home);
  for(const id of ['home','off','on']){
    const current=id===(home?'home':online?'on':'off');
    const button=$(id);
    if(button.classList.contains('current')!==current){
      button.classList.toggle('current',current);
      button.setAttribute('aria-pressed',String(current));
    }
  }
  if(home)renderHome();
}
function view(flag,landing=false){
  navigated=true;
  if(home===landing&&flag===online)return;
  ++browseSeq;
  keys.stop();
  if(!home&&dataReady())lastView[workspace()]={key:context,ids:ids.slice(),frame,follow:keepLatest,channel:renderChannel};
  if(landing){clearInterval(playing);playing=0;one('#play i').innerHTML=icon('play');queued=false}
  home=landing;online=flag;
  if(!flag&&$('pair').parentElement===$('stageIntro'))$('finish').before($('pair'));
  show('batch',!flag);show('stream',flag);
  $('inspector').scrollTop=0;
  paint();
  if(!landing&&dataReady()&&kind==='gs'&&hasImage)redraw();
  if(window.scrollY)window.scrollTo(0,0);
}
act('home',()=>view(online,true));act('off',()=>view(false));act('on',()=>view(true));
act('resumeJob',()=>view(false));act('resumePhone',()=>view(true));
act('startPhone',()=>view(true));
act('startBrowse',browseRoots);
act('startHistory',historyList);
act('quickHelp',()=>guide(!home&&online));
function guide(liveTab){
  keys.stop();
  const body=dialog(tr('quickHelp'),'intro');
  const tabs=tag('div',null,'guideTabs switch');
  for(const [i,key] of ['offline','live'].entries()){
    const b=tag('button',tr(key));
    b.setAttribute('aria-pressed',String(!!i===liveTab));
    b.onclick=()=>{guide(!!i);one('.guideTabs [aria-pressed=true]').focus()};
    tabs.append(b);
  }
  const list=tag('ol',null,'guideSteps');
  const entries=liveTab?[['stepPhone','pairIntro'],['stepCapture','cameraIntro'],['stepFinish','guideFinish']]:
    [['stepInput','guideFolder'],['stepMode','guideMode'],['stepResult','guideResult']];
  entries.push(['manualTitle','manualGuide']);
  for(const [title,copy] of entries){
    const li=tag('li');
    const text=tr(copy)+(liveTab&&copy==='manualGuide'?' '+tr('manualLive'):'');
    li.append(tag('strong',tr(title)),tag('p',text));list.append(li);
  }
  const actions=tag('div',null,'guideLinks');
  const controls=tag('button',tr('introActions'),'link');
  controls.onclick=help;
  const go=tag('button',tr(liveTab?'live':'offline'),'primary');
  go.insertAdjacentHTML('beforeend',icon('go'));
  go.onclick=()=>{modal.close();view(liveTab)};
  actions.append(controls,go);body.append(tabs,list,actions);
}

act('lang',()=>{
  lang=1-lang;remember('instantmap.language',lang?'en':'zh');
  localize();timeline();$('version').dataset.options='';paint();
});
function lines(el,values){
  const parent=$(el), max=Math.max(.001,...values.map(x=>x[1]||0));
  const code=JSON.stringify([lang,values]);
  if(parent.dataset.value===code)return;
  parent.dataset.value=code;parent.replaceChildren();
  for(const [label,n] of values){
    const row=tag('div',null,'item'),bar=tag('div',null,'bar'),fill=tag('div');
    fill.style.width=(n?Math.max(1.2,100*n/max):0)+'%';bar.append(fill);
    row.append(tag('span',tr(label)),bar,tag('span',secs(n)));parent.append(row);
  }
}
function liveState(){
  if(building())return 'training';
  if(memoryFailure())return 'outOfMemory';
  if(live.offline_sfm_failed||live.resume_sfm_failed||live.guidance?.state==='failed')return 'sfmFailed';
  if(live.guidance?.state==='lost')return 'trackingLost';
  if(streaming())return 'capturing';
  if(['skipped','failed'].includes(live.offline_state)||live.resume_state==='failed')return 'offlineFailed';
  if(live.state==='stopped')return live.phone_connected?'paired':'inactive';
  return live.state;
}
// This is a server-side preference shared by the paired phone and all desk tabs.
// Keep it separate from the trainer selected for ordinary directory or video jobs.
let refitSequence=0,refitPending=0,refitSnapshot='';
const canRefit=()=>live.phone_refit&&cat.backends?.includes('instantpgsr')&&
  cat.pgsr_presets?.includes('fast')&&cat.pgsr_presets.includes('full');
function renderRefit(){
  const enabled=canRefit();
  show('refitSettings',!!live.phone_refit&&!(retryAvailable()&&live.retry_reload));
  if(!live.phone_refit){refitSnapshot='';return}
  $('refitTrainer').disabled=!enabled;
  for(const option of $('refitTrainer').options){
    if(option.value!=='instantgs')option.disabled=option.hidden=!enabled;
  }
  if(!enabled){
    refitSnapshot='';$('refitTrainer').value='instantgs';
    show('refitDistortionField',false);
    show('refitZipSettings',false);text('refitHint',tr('refitOnly'));return;
  }
  const applied=live.phone_refit,signature=JSON.stringify(applied);
  // Frequent trajectory updates must not interrupt typing a fractional weight.
  if(!refitPending&&refitSnapshot!==signature){
    refitSnapshot=signature;
    $('refitTrainer').value=applied.backend==='instantpgsr'?applied.pgsr_preset:'instantgs';
    $('refitZip').checked=!!applied.zipdepth;
    if(document.activeElement!==$('refitDistortion')||applied.backend!=='instantpgsr')
      $('refitDistortion').value=applied.pgsr_distortion??'';
    if(document.activeElement!==$('refitWeight')||!applied.zipdepth)
      $('refitWeight').value=applied.zipdepth_weight??$('refitWeight').defaultValue;
  }
  show('refitDistortionField',$('refitTrainer').value!=='instantgs'&&hasDistortion());
  const zip=$('refitTrainer').value!=='instantgs'&&cat.zipdepth_available===true;
  show('refitZipSettings',zip);
  $('refitZip').disabled=!zip;
  $('refitWeight').disabled=!zip||!$('refitZip').checked;
  show('refitZipField',!$('refitWeight').disabled);
  $('refitSettings').setAttribute('aria-busy',String(!!refitPending));
  const label=tr(refitPending?'refitSaving':building()?'refitNext':retryAvailable()?'retrySettings':live.can_rerun?'rerunHint':'refitHint');
  if($('refitHint').textContent!==label)text('refitHint',label);
}
function hasDistortion(){return Number.isFinite(cat.pgsr_distortion_default)}
function lossWeight(field,distortion=false){
  // The arrows use tenths. Keep finer positive weights entered by hand or saved by older clients.
  const invalid=distortion?!field.validity.valid:
    field.validity.badInput||field.validity.rangeOverflow||(field.value!==''&&field.valueAsNumber<=0);
  if(invalid){
    field.focus();
    const legacy=field.validity.rangeOverflow&&+field.max<10;
    throw Error(tr(legacy?'legacyWeights':distortion?'distortionInvalid':'zipdepthInvalid'));
  }
  if(field.value==='')return distortion?cat.pgsr_distortion_default:Number(field.defaultValue);
  return field.valueAsNumber;
}
function depthOptions(field){
  const options={zipdepth:true,zipdepth_weight:lossWeight(field)};
  if(cat.zipdepth_patch===true)options.zipdepth_patch=.5;
  return options;
}
function refitOptions(){
  const preset=$('refitTrainer').value;
  if(preset==='instantgs')return {backend:'instantgs'};
  const zipdepth=cat.zipdepth_available===true&&$('refitZip').checked;
  const config={backend:'instantpgsr',pgsr_preset:preset,zipdepth};
  if(hasDistortion())config.pgsr_distortion=lossWeight($('refitDistortion'),true);
  if(zipdepth)Object.assign(config,depthOptions($('refitWeight')));
  return config;
}
async function sendRefit(){
  if(!canRefit())return;
  let config;
  try{config=refitOptions()}catch(e){
    $('refitWeight').value=live.phone_refit.zipdepth_weight??$('refitWeight').defaultValue;
    $('refitDistortion').value=live.phone_refit.pgsr_distortion??'';
    refitSnapshot='';renderRefit();return warn(e);
  }
  const seq=++refitSequence;
  refitPending=seq;renderRefit();
  try{
    const result=await phone.call('phone_refit',config);
    if(seq!==refitSequence)return;
    if(!result.phone_refit)throw Error();
    live.phone_refit=result.phone_refit;
  }catch{
    if(seq===refitSequence)warn(tr('refitFailed'));
  }finally{
    if(seq===refitSequence){refitPending=0;refitSnapshot='';renderRefit()}
  }
}
for(const id of ['zipdepthWeight','refitWeight']){
  const field=$(id);
  field.addEventListener('change',()=>{
    if(!field.value&&!field.validity.badInput)field.value=field.defaultValue;
  });
}
for(const id of ['refitTrainer','refitZip','refitWeight','refitDistortion'])$(id).onchange=sendRefit;
for(const id of ['refitWeight','refitDistortion'])$(id).onkeydown=e=>{if(e.key==='Enter')e.target.blur()};

const guideAdvice={gap:'guideGap',support:'guideSupport',error:'guideError',baseline:'guideBaseline',
  photo:'guidePhoto',coverage:'guideCoverage',lost:'guideLost',failed:'guideFailed'};
const guideDirection={left:'guideLeft',right:'guideRight',up:'guideUp',down:'guideDown',center:'guideCenter'};
function advice(item){
  const parts=[];
  if(Number.isInteger(item.first)){
    const range=item.last>item.first?'–'+item.last:'';
    parts.push(tr('guideSource')+' #'+item.first+range);
  }
  if(guideDirection[item.direction])parts.push(tr(guideDirection[item.direction]));
  if(Number.isFinite(item.psnr))parts.push((item.sampled?'≈ ':'')+item.psnr+' dB');
  if(Number.isFinite(item.ssim))parts.push('SSIM '+item.ssim.toFixed(3));
  const help=tr(item.reason==='failed'&&Number.isInteger(item.frame)?'guideLost':guideAdvice[item.reason]||'guidePhoto');
  return parts.length?parts.join(' · ')+'\n'+help:help;
}
function inspectView(item){
  if(!online||!dataReady()||!ids.includes(item.frame))return;
  play(false);
  // A previous orbit or a pending render of the same frame must not
  // receive the patch until this reference image has been drawn.
  if(kind==='gs'&&item.box)releaseImage();
  pick(item.frame);
  inspection=item;
  updateGuidance();
}
function updateGuidance(){
  const reviewPose=online&&!memoryFailure()&&!building();
  const g=reviewPose&&live.guidance;
  const final=reviewPose&&!occupied()&&live.variant==='offline';
  const fallback=final&&!g?live.weak_views?.map(x=>({...x,reason:'photo',patch_psnr:x.psnr})):null;
  const items=(g?.items||fallback||[]).slice(0,5);
  const failed=g?.state==='failed', lost=g?.state==='lost';
  const showGuide=!!(failed||lost||g?.weak||g?.rejected||items.length);
  const allowPick=online&&dataReady();
  const refs=items.filter(x=>allowPick&&Number.isInteger(x.frame)&&ids.includes(x.frame));
  const positions=refs.map(x=>ids.indexOf(x.frame));
  const ticks=$('guideTicks'), tickKey=JSON.stringify([ids.length,positions]);
  if(ticks.dataset.key!==tickKey){
    ticks.dataset.key=tickKey;
    ticks.replaceChildren(...positions.map(i=>{
      const dot=tag('span');
      dot.style.left=(100*i/Math.max(1,ids.length-1))+'%';
      return dot;
    }));
  }
  viewer.setGuidance([...new Set(refs.map(x=>x.frame))]);
  const current=refs.find(x=>inspection&&x.frame===inspection.frame&&x.reason===inspection.reason&&x.first===inspection.first);
  if(inspection){inspection=current;patch()}
  show('weak',showGuide);
  if(!showGuide)return;
  const filled=g?.covered>0&&!items.length&&g.state==='ok';
  const title=failed?'sfmFailed':lost?'trackingLost':filled?'guideComplete':'guideTitle';
  $('weak').dataset.state=title;
  text('guideTitle',tr(title));
  text('guideCounts',[[g?.rejected,'guideExcluded'],[g?.weak,'guideWeak'],[g?.pending,'guidePending']]
    .filter(([n])=>n>0).map(([n,key])=>tr(key)+' '+num(n)).join(' · '));
  const list=$('guideViews');
  // Frame IDs in the reconstruction can be non-contiguous. Labels always
  // match the one-based camera positions on the slider, not source indices.
  // Keep a button stable while the live range grows beneath the pointer.
  while(list.children.length>refs.length)list.lastChild.remove();
  for(const [i,item] of refs.entries()){
    const b=list.children[i]||list.appendChild(tag('button'));
    const label=tr('camera')+' '+(positions[i]+1);
    const short=refs.length>2?'#'+(positions[i]+1):label;
    if(b.textContent!==short)b.textContent=short;
    b.setAttribute('aria-label',label);
    b.title=label+' · '+advice(item);
    b.onclick=()=>inspectView(item);
    b.setAttribute('aria-pressed',String(item===current));
  }
  const focus=current||items[0];
  const message=focus?advice(focus):tr(failed?'guideFailed':lost?'guideLost':filled?'guideFilled':g?.rejected?'guideGap':'guideCoverage');
  const [hint,details]=message.split('\n').reverse();
  text('guideHint',hint);
  text('guideDetails',details||'');
  text('guideNote',g?.rejected?tr('guideRejected'):'');
}
function renderConnection({done,busy,retry,eligible}){
  const paired=live.phone_connected||live.phone_reusable||live.phone_paired;
  const connect=!retry&&!busy&&!done&&!live.ready&&!live.phone_connected&&live.state==='stopped';
  // Pairing and reconstruction are independent. A completed model may have no phone.
  const link=!mobile?'noPhone':live.phone_connected?'phoneOnline':paired?'phoneSaved':'phoneIdle';
  text('linkState',tr(link));
  $('linkState').dataset.state=live.phone_connected?'paired':paired?'waiting':'inactive';
  show('phoneEndpoint',!!live.mobile||!!live.mobile_managed);
  text('phoneOrigin',live.mobile||'');
  show('refreshMobile',!!live.mobile_managed);
  show('connectionInfo',paired||!!live.mobile||!!live.mobile_managed);
  show('deviceSession',paired);show('unpair',!busy);
  text('sessionNote',tr(live.phone_connected?'paired':'sleeping'));
  show('fresh',busy||!!live.ready||!!live.received||live.state==='error');
  show('connectionHelp',connect&&mobile);
  let prompt='';
  if(!mobile)prompt=tr('phoneDisabled');
  else if(streaming())prompt=tr('hintLive');
  else if(!busy&&!retry){
    if(paired&&!live.phone_connected)prompt=tr('sleeping');
    else if(!done&&live.state==='stopped'&&live.phone_connected)prompt=tr('startOver');
    else if(!done&&(!connect||live.received))prompt=tr('phoneHelp');
  }
  text('captureHelp',prompt);show('captureHelp',!!prompt);
  // Keep the initial QR action in the empty viewer. Later pairing stays in the connection group.
  const pair=$('pair'),anchor=$(connect?'steps':'finish');
  if(pair.nextElementSibling!==anchor)anchor.before(pair);
  one('#pair span').textContent=tr(connect?'showQR':'pair');
  show('pair',!retry&&!busy&&!done&&(!live.phone_connected||['failed','skipped'].includes(live.offline_state)||live.state==='error'));
  pair.disabled=!mobile||!phone.connected||modeBusy(job);
  show('finish',streaming());
  $('fresh').disabled=!phone.connected||!Number.isInteger(live.run_id)||rerunPending;
  show('otherDevice',eligible||(connect&&mobile&&!paired)||(!busy&&!done&&!retry&&live.phone_connected&&!live.received));
  one('#otherDevice span').textContent=tr(paired?'otherDevice':'pairPickup');
  $('otherDevice').title=tr(paired?'changeDeviceTip':'pairPickup');
  $('otherDevice').disabled=pair.disabled||rerunPending||(done&&!ids.length);
}

function renderPickup({pickup,latest,eligible}){
  updateGuidance();
  show('pickupPanel',pickup||!$('weak').hidden);
  show('resume',pickup);
  show('extend',eligible);
  if(!pickup){show('referenceStatus',false);return}
  const instruction=!latest?'latestOnly':!live.can_resume?'imageLimit':live.phone_reusable?'reuseHelp':'connectFirst';
  text('pickupHelp',tr(instruction));
  const currentRef=ids.indexOf(live.phone_reference);
  show('referenceStatus',eligible&&live.phone_connected&&currentRef>=0);
  text('referenceStatus',tr('referenceStatus')+' · #'+(currentRef+1));
  $('extend').disabled=!live.phone_reusable||!mobile||!phone.connected||!ids.length||modeBusy(job)||rerunPending;
  $('extend').title=tr(live.phone_reusable?'referenceTip':'connectFirst');
}

function renderOfflinePanel({done,pickup,latest,retry}){
  const status=liveState();
  text('mobileState',tr(status));
  $('mobileState').dataset.state=status;
  show('mobileState',!streaming()&&(done||building()||retry||memoryFailure()||['sfmFailed','offlineFailed','error'].includes(status)));
  let help=[];
  if(building())help.push(tr('hintBusy')+(Number.isFinite(live.rebuild_elapsed_s)?' · '+secs(live.rebuild_elapsed_s):''));
  if(pickup&&latest){
    if(live.quality_pending)help.push(tr('backgroundScan'));
    if(live.quality_failed)help.push(tr('scanFailed'));
    if(live.quality_warning)help.push(lang?'Earlier views lost quality in this round. Compare the previous offline model.':live.quality_warning);
  }
  if(live.resume_state==='failed')help=[lang?tr('rerunFailed'):live.resume_message||tr('rerunFailed')];
  if(memoryFailure()){
    const hint=live.retry_reload?'retryLoadHint':live.resume_memory_error?'retryMore':'retryPhotos';
    help=[tr(retry?hint:'noMemory')];
  }
  text('phoneHelp',help.join(' '));show('phoneHelp',!!help.length);
  renderRefit();
  show('retryOffline',retry);
  const count=live.retry_inputs;
  one('#retryOffline span').textContent=tr(live.retry_reload?'retryLoad':'retryOffline')+(count>0?' · '+num(count)+(lang?' photos':' 张'):'');
  $('retryOffline').disabled=!phone.connected||modeBusy(job)||rerunPending||!!refitPending||!live.phone_refit||
    (live.phone_refit.backend==='instantpgsr'&&!canRefit());
  show('rerun',pickup);
  show('offlinePanel',!!live.phone_refit||pickup||retry||!$('mobileState').hidden||!!help.length);
  $('rerun').disabled=!live.can_rerun||!phone.connected||modeBusy(job)||rerunPending||!!refitPending;
}

function streamPanel(){
  const done=live.offline_state==='ready', busy=occupied(), retry=retryAvailable();
  const pickup=done&&!busy&&!retry, latest=live.variant==='offline';
  const state={done,busy,retry,pickup,latest,eligible:pickup&&latest&&live.can_resume};
  renderConnection(state);
  renderPickup(state);
  renderOfflinePanel(state);

  const entries=[['offline','final']];
  for(let v of ['pickup','previous','stream'])if(live[v+'_available'])entries.push([v,v]);
  let sel=$('version'),key=JSON.stringify(entries);
  if(sel.dataset.options!==key){
    sel.replaceChildren(...entries.map(([v,t])=>new Option(tr(t),v)));sel.dataset.options=key;
  }
  if(!pendingVariant&&sel.value!==live.variant)sel.value=live.variant;
  show('versions',done&&entries.length>1);
  const scores=!busy&&live.variant==='offline'&&Number.isFinite(live.quality_psnr);
  show('viewScores',scores);
  if(scores){
    const label=live.quality_source==='training_rgb'?'trainQuality':live.quality_source==='mixed'?'mixedQuality':'quality';
    text('viewScores',tr(label)+'  '+live.quality_psnr.toFixed(2)+' dB  ·  SSIM '+live.quality_ssim?.toFixed(3));
  }
}
function paint(){
  presentPage();
  if(home){review.sync();return}
  updateScene();
  const busy=modeBusy(job), off=online&&['offline','previous'].includes(live.variant);
  const m=off?{...live,reproj_px:live.offline_reproj,sfm_stages_s:live.offline_stages}:metrics();
  const count=m.active_inputs??m.received, registered=m.registered??m.cameras;
  $('gaussian').disabled=!m.gaussians||!dataReady();$('sparse').disabled=!dataReady();
  taskActions();
  const hasMetrics=dataReady()||(online?occupied()||!!live.received:busy);
  show('metrics',hasMetrics);
  $('inspector').classList.toggle('setup',!hasMetrics);
  $('inspector').classList.toggle('results',!online&&!!dataReady());
  $('inspector').classList.toggle('running',!online&&busy&&!dataReady());
  $('history').disabled=busy||pending;
  if($('run').dataset.busy!==String(busy)){
    $('run').dataset.busy=String(busy);
    one('#run i').innerHTML=icon(busy?'x':'play');
  }
  show('record',streaming());
  if(online)streamPanel();
  else{show('versions',false);show('viewScores',false)}
  const low=memoryFailure();
  const free=live.gpu_free_bytes,capacity=live.gpu_total_bytes;
  show('gpuMemory',online&&(low||Number.isFinite(free)&&capacity>0));
  text('memory',Number.isFinite(free)&&capacity>0?(free/2**30).toFixed(1)+' / '+(capacity/2**30).toFixed(1)+' GiB':'–');
  text('memoryLimit',Number.isFinite(free)&&live.offline_required_min_bytes>free?tr('lowMemory'):'');
  const prior=hasPlanes()&&m.zipdepth;
  show('zipReport',!!prior);
  if(prior){
    const method=prior.backend?.startsWith('tensorrt')?'TensorRT':'PyTorch';
    text('zipRuntime',method+' FP16 · '+(lang?'Weight ':'权重 ')+prior.weight+(prior.patch?' · Patch '+prior.patch:''));
    text('zipCount',(lang?'Aligned ':'已对齐 ')+num(prior.aligned_views)+' / '+num(prior.train_views));
    text('zipSeconds',(lang?'Inference ':'推理 ')+secs(prior.infer_s));
  }
  const status=online?liveState():job.state;
  show('state',!online||streaming());
  const model=hasPlanes()?'InstantPGSR'+(m.pgsr?.preset?' · '+m.pgsr.preset.toUpperCase():''):m.gaussians?'InstantGS':'';
  text('modelNote',[!online&&job.name,m.width&&m.height?m.width+' × '+m.height:'',model].filter(Boolean).join('   ·   '));
  text('state',tr(status));
  $('state').dataset.state=status;
  $('run').classList.toggle('cancel',busy);
  show('activity',!online&&busy);
  if(!online&&busy){
    text('stage',job.detail==='ZipDepth'?'ZipDepth':tr(job.stage==='quality'?'calculating':job.stage||job.state));text('elapsed',secs(job.elapsed_s));$('progress').value=job.fraction??0;
  }
  // A new capture can report its image count before publishing its camera list.
  const registeredNow=online&&count!=null&&registered>count?undefined:registered;
  $('registered').replaceChildren(document.createTextNode(num(registeredNow)),tag('small',' / '+num(count)));
  const error=Number.isFinite(m.reproj_px);
  text('labelB',tr(error?'reproj':'rate'));
  if(error||count&&registeredNow!=null){
    $('valB').replaceChildren(document.createTextNode(error?m.reproj_px.toFixed(2):(100*registered/count).toFixed(1)),tag('small',error?' px':'%'));
  }else text('valB','–');
  text('points',num(m.points??(off?m.offline_points||sparseCount:undefined)));text('gaussians',num(m.gaussians||undefined));
  const sfm=online?off?m.offline_sfm_s:m.sfm_ms/1000:m.sfm_s,gs=online?off?m.offline_gs_s:m.gs_ms/1000:m.gs_s;
  const rows=[['SfM',sfm]];
  if(online||m.mode!=='sfm')rows.push([hasPlanes()?'InstantPGSR':'3DGS',gs]);
  if(prior)rows.push(['ZipDepth',prior.total_s]);
  if(!online&&m.mode==='gs')rows.push(['pose',Math.max(0,(m.prep_s||0)-(prior?.total_s||0))+(m.pose_s||0)]);
  if(!online&&m.wall_s)rows.push(['prep',(m.sample_s||0)+(m.export_s||0)]);
  if(online&&!off&&m.render_ms)rows.push(['Render',m.render_ms/1000]);
  lines('bars',rows);
  text('timeHead',tr(online?(off?(m.stop_to_view_s?'untilView':'wall'):'perFrame'):'total'));
  text('total',secs(online?(off?(m.stop_to_view_s??m.offline_s):m.latency_ms/1000):m.total_s));
  const parts=Object.entries(m.sfm_stages_s||{}).filter(([k])=>k!=='total');
  if(off){
    if(m.stop_to_worker_s)parts.push(['stopTail',m.stop_to_worker_s]);
    if(m.offline_startup_s)parts.push(['workerWait',m.offline_startup_s]);
    if(m.offline_prep_s)parts.push(['prepareGS',Math.max(0,m.offline_prep_s-(prior?.total_s||0))]);
    if(m.offline_export_s)parts.push(['writeGS',m.offline_export_s]);
    if(m.offline_load_s)parts.push([m.offline_handoff==='resident'?'residentGS':'reloadGS',m.offline_load_s]);
  }
  if(m.retry_s)parts.push(['retry',m.retry_s]);
  if(m.wall_s)parts.push(['wall',m.wall_s]);
  show('stages',parts.length>0);
  lines('parts',parts);
  show('saveBox',online?live.variant==='offline'&&!occupied():job.state==='ready');
  one('#save span').textContent=tr(!online&&job.path?'saveAs':'save');
  $('save').disabled=busy||pending||rerunPending;
  show('replaceOptions',!online&&job.state==='ready'&&!job.path);
  const path=(online?(exported?.key===key()?exported.path:''):job.path)||'';
  const directory=path.length>36?'…/'+path.split('/').filter(Boolean).slice(-2).join('/'):path;
  text('savePath',directory||(online?'':tr('unsaved')));
  show('saveFolder',!!path||!online);
  $('savePath').title=path;
  $('savePath').classList.toggle('saved',!!path);review.sync();
  placeholder();
}

function dialog(title,type){
  modalMode=type;modal.dataset.mode=type;text('modalTitle',title);
  const body=$('body');body.replaceChildren();
  if(!modal.open)modal.showModal();
  return body;
}
function action(label,callback,style='primary'){
  const b=tag('button',label,style);
  b.onclick=async()=>{b.disabled=true;try{await callback()}catch(e){warn(e);b.title=e.message}finally{b.disabled=false}};
  return b;
}
function row(parent,iconName,title,extra,fn){
  const b=action('',fn,'');const i=tag('i');i.innerHTML=icon(iconName);
  b.append(i,tag('span',title),tag('small',extra));parent.append(b);
  return b;
}
act('close',()=>modal.close());
modal.addEventListener('close',()=>{++browseSeq;modalMode='';activeQR=null;$('body').replaceChildren()});
function updateSource(path,count){
  ++browseSeq;
  const input=$('source');
  if(path!==input.dataset.path||count!=null)input.dataset.count=count||'';
  input.dataset.path=path;input.title=path;
  if(document.activeElement!==input){
    const parts=path.split(/[\\/]/).filter(Boolean);
    input.value=path.length>30?'…/'+parts.slice(-2).join('/'):path;
  }
  const movie=/\.(mov|mp4|avi|mkv|webm|m4v)$/i.test(path);
  if(movie)$('video').checked=true;
  else if($('video').disabled)$('video').checked=false;
  if(movie&&!$('video').disabled)$('moreOptions').open=true;
  $('video').disabled=movie;show('videoSettings',movie);
  if(!online&&!home){taskActions();placeholder()}
}
$('source').oninput=e=>updateSource(e.target.value);
$('source').onchange=()=>review.sourceChanged();
$('source').onfocus=e=>{
  e.target.value=e.target.dataset.path||'';
  e.target.select();
};
$('source').onblur=e=>updateSource(e.target.dataset.path||'');
$('persist').onchange=e=>show('location',e.target.checked);
function browseRoots(){return browse(cat.roots?.length===1?cat.roots[0]:'')}
function useSource(path,count){
  modal.close();view(false);updateSource(path,count);review.sourceChanged();
  $('inspector').scrollTop=dataReady()?$('batch').offsetTop-$('inspector').offsetTop:0;
  if(dataReady())$('source').scrollIntoView({block:'nearest'});
}
async function browse(path){
  const seq=++browseSeq;
  const folder=await api.call('browse',{path});
  if(seq!==browseSeq||modal.open&&modalMode!=='browse')return;
  const body=dialog(tr('server'),'browse');
  body.append(tag('small',folder.path||tr('roots'),'pathText'));
  const list=tag('div',null,'list');body.append(list);
  if(folder.parent!=null)row(list,'upDir','..','',()=>browse(folder.parent));
  for(const e of folder.entries){
    row(list,e.kind==='video'?'cam':'folder',e.name,e.kind==='video'?'Video':'›',()=>{
      if(e.kind!=='video')return browse(e.path);
      useSource(e.path);
    });
  }
  if(!folder.entries.length&&!folder.count)list.append(tag('p',tr('noItems')));
  if(folder.path){
    if(!folder.count&&folder.entries.length)body.append(tag('p',tr('missingFiles')));
    const choose=action(tr('choose')+' · '+folder.count+' '+tr('images'),()=>useSource(folder.path,folder.count));
    choose.disabled=!folder.count;body.append(choose);
  }
}
act('browse',browseRoots);
// Keep the name and the unconfirmed location separate while browsing.
function setLocation(button,path){
  button.dataset.path=path;button.title=path;
  const parts=path.split('/').filter(Boolean);
  button.querySelector('span').textContent=button.id==='outPath'&&path.length>30?'…/'+parts.slice(-2).join('/'):path;
}
const folders=$('folders'),folderPath=$('folderPath');
let locationButton,folder,folderRequest=0;
function fitPath(){
  folderPath.style.height='auto';
  folderPath.style.height=folderPath.scrollHeight+'px';
}
function showFolder(next){
  folder=next;
  const list=$('folderList');list.replaceChildren();
  show('folderError',false);show('makeFolder',false);
  folderPath.value=folder.path;fitPath();
  $('newFolder').disabled=!folder.writable;
  $('useFolder').disabled=!folder.writable;
  if(folder.parent)row(list,'upDir',tr('parentFolder'),'',()=>visit(folder.parent));
  for(const e of folder.entries){
    const b=row(list,'folder',e.name,e.path===cat.output?tr('defaultFolder'):'›',()=>visit(e.path));
    if(e.kind==='root')b.classList.add('rootItem');
  }
  if(!folder.entries.length&&folder.writable)list.append(tag('p',tr('noFolders')));
  if(folder.path&&!folder.writable)list.append(tag('p',tr('readOnlyFolder')));
  list.scrollTop=0;
}
async function visit(path,createName){
  const request=++folderRequest;
  $('useFolder').disabled=$('newFolder').disabled=true;
  show('folderError',false);
  try{
    const next=await (createName?api.call('mkdir_output',{directory:path,name:createName}):api.call('browse_output',{path}));
    if(request===folderRequest&&folders.open)showFolder(next);
  }catch(e){
    if(request!==folderRequest||!folders.open)return;
    $('newFolder').disabled=!folder?.writable||folderPath.value!==folder?.path;
    $('useFolder').disabled=!$('makeFolder').hidden||!folder?.writable||folderPath.value!==folder?.path;
    warn(e);
  }
}
function pickLocation(button){
  locationButton=button;
  folders.showModal();
  showFolder({path:'',entries:cat.outputs.map(path=>({path,name:path,kind:'root'}))});
  return visit(button.dataset.path||cat.output);
}
act('outPath',()=>pickLocation($('outPath')));
act('endBrowse',()=>folders.close());
act('allLocations',()=>visit(''));
act('newFolder',()=>{
  const expand=$('makeFolder').hidden;
  show('makeFolder',expand);show('folderError',false);
  $('useFolder').disabled=expand;
  if(expand){$('folderName').value='';$('folderName').focus()}
});
folderPath.oninput=()=>{
  fitPath();
  $('newFolder').disabled=$('useFolder').disabled=folderPath.value!==folder.path||!folder.writable;
  show('makeFolder',false);
};
folderPath.onkeydown=e=>{
  if(e.key==='Enter'&&!e.isComposing){e.preventDefault();$('goFolder').requestSubmit()}
};
$('goFolder').onsubmit=e=>{e.preventDefault();visit(folderPath.value.trim())};
$('makeFolder').onsubmit=e=>{
  e.preventDefault();
  const name=$('folderName').value.trim();
  if(!name)return warn(tr('badName'));
  visit(folder.path,name);
};
act('useFolder',()=>{
  setLocation(locationButton,folder.path);
  $('modalError')?.remove();
  folders.close();
});
// Only actual replacements of a temporary desktop result can discard it.
function replaceable(){return job.state!=='ready'||job.path||!$('warnReplace').checked||confirm(tr('newWarn'))}
act('history',historyList);
const library=createLibrary({
  tr,tag,icon,action,modal,dialog,toast,catalog:()=>cat,call:(type,args)=>api.call(type,args),
  openResult:async item=>{
    if(!replaceable())return;
    ++jobRevision;
    const next=await api.call('open',{name:item.name,directory:item.directory,expected_serial:job.serial});
    setJob(next);
    if(modalMode==='history'&&modal.open){modal.close();view(false)}
  },
  removed:(result,report)=>{
    if(exported?.path===report.path)exported=null;
    if(result.closes_preview){
      ++jobRevision;
      if(!online)clearScene();
      setJob(result.job);
    }else paint();
  }
});
function historyList(){++browseSeq;return library.show()}
act('startStorage',()=>library.show('paths'));

let chosenBackend;
function trainerHelp(gs,planes){
  // Only display commands shipped with this client. An older server may
  // support training without advertising installation diagnostics.
  const build='python3 scripts/build_instantpgsr.py';
  const setup={missing:['pgsrInstall',build],broken:['pgsrRepair',build],v1:['pgsrUpgrade',build]};
  const zip={
    native:['zipdepthUpgrade',build],
    files:['zipdepthInstall','python3 scripts/setup_zipdepth.py'],
    engine:['zipdepthEngine','python3 scripts/build_zipdepth_trt.py --install-deps'],
    setting:['zipdepthSetting','export INSTANTMAP_ZIPDEPTH_BACKEND=auto']
  };
  const hint=gs&&(planes||!cat.backends?.includes('instantpgsr'))&&
    (setup[cat.pgsr_version]||(planes&&zip[cat.zipdepth_status]));
  show('trainerHelp',!!hint);
  if(!hint)return;
  const [key,command]=hint,refresh=key==='zipdepthInstall'?'trainerReload':'trainerRefresh';
  if($('trainerCommand').textContent!==command)$('trainerHelp').open=false;
  for(const [id,label] of [['trainerHelpTitle',key],['trainerRefresh',refresh]]){
    $(id).dataset.t=label;text(id,tr(label));
  }
  text('trainerCommand',command);
}
function setMode(gs){
  train=gs;modeHints();active('both',gs);active('simple',!gs);
  const selectable=gs&&cat.backends?.includes('instantpgsr');
  const planes=selectable&&$('backend').value==='instantpgsr';
  show('trainerSettings',selectable);
  trainerHelp(gs,planes);
  show('planeHint',planes);
  show('planeSettings',planes&&!!cat.pgsr_presets?.length);
  show('distortionField',planes&&hasDistortion());
  const zip=planes&&cat.zipdepth_available===true;
  show('zipdepthSettings',zip);
  $('zipdepth').disabled=!zip;
  $('zipdepthWeight').disabled=!zip||!$('zipdepth').checked;
  show('zipdepthField',!$('zipdepthWeight').disabled);
  $('geometry').disabled=!gs||planes||cat.backends?.length===0;
  show('geometryLabel',!$('geometry').disabled);
}
function configureTrainers(){
  for(const id of ['pgsrDistortion','refitDistortion'])$(id).placeholder=String(cat.pgsr_distortion_default??.4);
  for(const id of ['zipdepthWeight','refitWeight'])$(id).max=String(cat.zipdepth_weight_max??1);
  if(!cat.backends?.includes(chosenBackend))chosenBackend=null;
  $('backend').value=chosenBackend||cat.default_backend||'instantgs';
  setMode(train);
}
$('backend').onchange=()=>{chosenBackend=$('backend').value;setMode(train)};
$('zipdepth').onchange=()=>setMode(train);
act('simple',()=>setMode(false));act('both',()=>setMode(true));
const stamp=()=>new Date().toISOString().slice(0,19).replace(/\D/g,'');
function resetInputs(){
  $('moreOptions').open=false;updateSource('');$('output').value='';$('fps').value=5;$('width').value=0;
  if(cat.output)setLocation($('outPath'),cat.output);
  $('video').checked=false;$('geometry').checked=false;$('persist').checked=false;show('location',false);
  $('zipdepth').checked=false;$('zipdepthWeight').value=$('zipdepthWeight').defaultValue;
  $('pgsrDistortion').value='';
  chosenBackend=null;$('planePreset').value='fast';train=true;configureTrainers();
}
function clearScene(){
  play(false);queued=false;inspection=null;context='';ids=[];frame=-1;
  hasCloud=false;renderChannel='rgb';releaseImage();keepLatest=true;renderer.select(-1,{notify:false});
  viewer.load(new Uint32Array([0x31504d49,0,0,0]).buffer);
  viewer.setOptions({cameras:true,path:true,grid:true});active('grid',true);active('cameras',true);
  show('patch',false);show('gs',false);show('cloud',false);$('stages').open=false;
}
function requestReset(isLive){
  const ref=isLive?{run_id:live.run_id}:{state:job.state,serial:job.serial};
  const body=dialog(tr('clearScene')+' · '+tr(isLive?'live':'offline'),'clear');
  const temporary=job.state==='ready'&&!job.path;
  body.append(tag('p',tr(isLive?'discardOnline':modeBusy(job)?'discardRunning':temporary?'discardPreview':'discardOffline')));
  const row=tag('div',null,'actions');
  row.append(action(tr('cancelReset'),()=>modal.close(),''),action(tr('confirmReset'),async()=>{
    if(!isLive)++jobRevision;
    const result=await (isLive?phone:api).call('reset',ref);
    if(isLive)live={state:'stopped',run_id:result.run_id,phone_paired:result.paired,phone_connected:result.paired&&live.phone_connected,phone_refit:live.phone_refit};
    else{job=result;resetInputs()}
    if(online===isLive)clearScene();
    modal.close();paint();toast(tr('clearDone'));
  },'confirmClear'));
  body.append(row);
}
function setJob(next){
  if(next.blank&&!job.blank)resetInputs();
  if(!home&&!online&&next.state!==job.state)$('inspector').scrollTop=0;
  if(next.state==='failed'&&job.state!=='failed')toast(next.memory_error?tr('outOfMemory'):next.error);
  if(next.exclude_error&&next.exclude_error!==job.exclude_error)
    warn(next.memory_error?tr('outOfMemory')+(lang?'. ':'。')+tr('freeGPU'):next.exclude_error);
  if(next.save_error&&next.save_error!==job.save_error)warn(next.save_error);
  job=next;paint();
}
async function run(){
  if(modeBusy(job)){
    if(job.state==='running'){++jobRevision;setJob(await api.call('cancel'))}
    return;
  }
  if(!($('source').dataset.path||'').trim())return warn(tr('filename'));
  if(occupied())return warn(tr('noGPU'));
  const opts={expected_serial:job.serial,geometry:!$('geometry').disabled&&$('geometry').checked,input:($('source').dataset.path||'').trim(),mode:train?'gs':'sfm',video:$('video').checked,
     save:$('persist').checked,directory:$('outPath').dataset.path,name:$('output').value.trim()||'scene-'+stamp(),fps:+$('fps').value,width:+$('width').value};
  if(train&&!$('trainerSettings').hidden)opts.backend=$('backend').value;
  if(opts.backend==='instantpgsr'&&!$('planeSettings').hidden)opts.pgsr_preset=$('planePreset').value;
  if(opts.backend==='instantpgsr'&&hasDistortion())opts.pgsr_distortion=lossWeight($('pgsrDistortion'),true);
  if(opts.backend==='instantpgsr'&&cat.zipdepth_available===true&&$('zipdepth').checked){
    Object.assign(opts,depthOptions($('zipdepthWeight')));
  }
  if(!replaceable())return;
  ++jobRevision;
  pending=true;paint();
  try{
    setJob(await api.call('run',opts));
  }finally{pending=false;paint()}
}
act('run',run);
async function rebuildPhone(retry){
  if(!online||!phone.connected||rerunPending||refitPending||occupied()||modeBusy(job))return;
  if(retry!==retryAvailable()||(!retry&&!live.can_rerun))return;
  const request={run_id:live.run_id,round:live.resume_round??0,...refitOptions()};
  const started=retry?(live.retry_reload?'loading':'retryStarted'):'rerunStarted';
  if(retry&&live.retry_id!=null)request.retry_id=live.retry_id;
  rerunPending=true;paint();
  try{
    await phone.call(retry?'retry_offline':'rerun',request);
    if(online&&live.run_id===request.run_id&&(live.resume_round??0)===request.round)toast(tr(started));
  }finally{rerunPending=false;paint()}
}
act('retryOffline',()=>rebuildPhone(true));
act('rerun',()=>rebuildPhone(false));
act('save',()=>{
  const capture=online;
  const scene=key();
  const snapshot=capture?{isolate:true,run_id:live.run_id,round:live.resume_round}:{expected_serial:job.serial};
  const body=dialog(tr(!capture&&job.path?'saveAs':'save'),'save'),input=tag('input');
  const location=$('outPath').cloneNode(true);
  location.id='saveTo';location.onclick=()=>pickLocation(location);
  setLocation(location,!capture&&job.path?job.path.slice(0,job.path.lastIndexOf('/'))||'/':cat.output);
  input.id='resultName';input.maxLength=128;input.spellcheck=false;
  input.placeholder=tr('name');input.value=(capture?'phone':job.metrics.input_name||'scene')+'-'+stamp();
  for(const [control,key] of [[location,'saveLocation'],[input,'name']]){
    const field=tag('div',null,'field'),label=tag('label',tr(key));label.htmlFor=control.id;
    field.append(label,control);body.append(field);
  }
  const exportKey=hasPlanes()?'planeExport':'exportNote';
  body.append(tag('p',!capture&&job.metrics.mode==='sfm'?'COLMAP · sparse/0':tr(exportKey),'exportNote'));
  const save=action(tr('save'),async()=>{
    if(!input.value.trim())throw Error(tr('badName'));
    if(scene!==key())throw Error(tr('unknown'));
    if(!capture)++jobRevision;
    const result=await api.call(capture?'export_phone':'save',{name:input.value.trim(),directory:location.dataset.path,...snapshot});
    if(modalMode==='save'&&input.isConnected)modal.close();
    if(capture){exported={key:scene,path:result.path};toast(tr('saved')+' · '+result.name);paint()}
    else setJob(result);
  });
  input.onkeydown=e=>{if(e.key==='Enter')save.click()};
  body.append(save);input.select();
});
let activeQR=null,refreshingMobile=false;
function updateQR(code,result){
  code.ticket=result.ticket;
  code.address.textContent=new URL(result.url).origin;
  code.image.src=result.qr;
  code.image.hidden=false;
}
async function refreshMobile(manual=true){
  if(refreshingMobile)return;
  const code=activeQR,previous=live.mobile;
  const visible=()=>code&&activeQR===code&&modal.open&&modalMode==='qr';
  refreshingMobile=$('refreshMobile').disabled=true;
  if(code)code.button.disabled=true;
  try{
    if(manual&&live.mobile_managed){
      const result=await phone.call('refresh_mobile');
      if(result.mobile_check>=(live.mobile_check??0)){
        live.mobile=result.mobile;live.mobile_check=result.mobile_check;
        mobile=!!result.mobile;
        if(online)streamPanel();
      }
    }
    if(!code){
      if(manual)toast(tr(previous===live.mobile?'addressChecked':'addressUpdated'));
      return;
    }
    if(!visible()||live.phone_connected||occupied())return;
    // Redraw the same pending offer. Re-pairing here would evict a connected phone.
    if(code.address.textContent!==live.mobile)code.image.hidden=true;
    const result=await phone.call('refresh_qr',{ticket:code.ticket});
    if(!visible())return;
    updateQR(code,result);
    $('modalError')?.remove();
    code.note.textContent=tr('qrUpdated');
  }catch(error){
    if(!code||visible())warn(error);
  }finally{
    refreshingMobile=$('refreshMobile').disabled=false;
    if(code)code.button.disabled=false;
  }
}
act('refreshMobile',()=>refreshMobile());
async function pairing(resume=false,replace=false){
  if(retryAvailable())return;
  if(modeBusy(job)||occupied())return warn(tr('noGPU'));
  const args={lang:lang?'en':'zh'};
  if(resume)Object.assign(args,{mode:'resume',reuse:!!live.phone_reusable&&!replace,round:live.resume_round,run_id:live.run_id,frame:ids.includes(frame)?frame:live.frame_ids[0]});
  const referenceNumber=ids.indexOf(args.frame)+1;
  const result=await phone.call('pair',args);
  if(result.reused){
    const index=ids.indexOf(result.reference_frame);
    return toast(tr('sentRef')+(index>=0?' · #'+(index+1):''));
  }
  const body=dialog(tr(resume?'extend':'pair'),'qr');
  const qr=tag('img',null,'qr');qr.alt=tr('pair');
  body.append(qr,tag('p',tr('scan')));
  if(resume)body.append(tag('p',tr('ref')+' #'+referenceNumber+' · '+tr('hintAdd')));
  const line=tag('div',null,'row phoneEndpoint'),address=tag('small');
  line.append(address);body.append(line);
  if(!result.ticket){
    qr.src=result.qr;address.textContent=new URL(result.url).origin;
    return;
  }
  const button=tag('button',null,'link'),i=tag('i'),note=tag('small');
  i.innerHTML=icon('refresh');button.append(i,tag('span',tr('refreshQR')));
  button.onclick=()=>refreshMobile();
  note.setAttribute('role','status');
  line.append(button);body.append(note);
  activeQR={image:qr,address,button,note};
  updateQR(activeQR,result);
}
act('pair',()=>pairing());act('fresh',()=>requestReset(true));act('resetBatch',()=>requestReset(false));act('extend',()=>live.phone_reusable&&pairing(true));
act('finish',()=>phone.send('finish'));
act('otherDevice',()=>pairing(live.offline_state==='ready',true));act('unpair',()=>phone.send('unpair'));
$('version').onchange=e=>{
  const variant=e.target.value;
  phone.send('variant',{variant,run_id:live.run_id});
  pendingVariant={variant,until:performance.now()+2500};
};
function onState(m){
  if(m.type!=='stats')return;
  const was=occupied(),oldMobile=live.mobile,priorChannels=hasChannels();
  if(m.run_id===live.run_id&&m.variant===live.variant&&m.resume_round===live.resume_round&&!m.frame_ids)m.frame_ids=live.frame_ids;
  if(pendingVariant&&(m.variant===pendingVariant.variant||m.run_id!==live.run_id||performance.now()>pendingVariant.until))pendingVariant=null;
  if(live.rerunning&&m.resume_state==='failed')toast(tr(m.resume_memory_error?'outOfMemory':'rerunFailed'));
  live=m;
  if(typeof m.mobile==='string')mobile=!!m.mobile;
  if((occupied()||live.phone_connected)&&modalMode==='qr')modal.close();
  else if(activeQR&&m.mobile&&m.mobile!==oldMobile&&activeQR.address.textContent!==m.mobile)refreshMobile(false);
  if(home)renderHome();
  else if(online||was!==occupied()||priorChannels!==hasChannels())paint();
}
let initialized=false;
async function initialize(){
  const revision=++jobRevision;
  try{
    cat=await api.call('catalog');
    configureTrainers();
    $('chip').classList.add('up');
    text('device',cat.gpu.replace(/^NVIDIA /,'').split('-')[0]+'  ·  GPU '+cat.device);
    $('device').title=cat.gpu;
    setLocation($('outPath'),$('outPath').dataset.path||cat.output);
    $('outPath').disabled=!cat.outputs;
    if(revision!==jobRevision)return;
    // A fresh tab starts with explicit choices. Reconnecting never changes tabs.
    if(!initialized&&!navigated&&cat.job.state!=='idle')home=false;
    initialized=true;
    setJob(cat.job);
  }catch(e){warn(e)}
}
const api=new Channel('jobs',initialize);
const phone=new Channel('view',null,onState);
let polling=false;
setInterval(async()=>{
  if(polling||pending||!api.connected||!cat.roots)return;
  if(!modeBusy(job)&&performance.now()-lastPoll<3000)return;
  polling=true;lastPoll=performance.now();
  const revision=jobRevision;
  try{
    const state=await api.call('info');
    if(revision!==jobRevision)return;
    if(modeBusy(job)||state.serial!==job.serial||state.state!==job.state)setJob(state);
  }catch(e){warn(e)}finally{polling=false}
},350);
let lastPoll=performance.now();
fetch('/health').then(r=>r.json()).then(d=>{mobile=!!(live.mobile??d.mobile);if(online)paint()}).catch(()=>{});
paint();
