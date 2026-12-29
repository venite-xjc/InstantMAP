"""Checked hooks for the private, pinned InstantGS renderer.

These hooks adapt Apache-2.0 InstantGS source fragments for plane rendering.
The build starts from an upstream copy every time. All substitutions are
version-checked, so a changed upstream layout fails at build time.
"""


def apply(src, patch, include):
    def change(file, start, stop, new):
        data=(src/file).read_text()
        left=data.index(start)
        right=data.index(stop,left+len(start))
        patch(file,data[left:right],new)

    patch('training/execution.h', 'const std::vector<at::Tensor>* pg_targets = nullptr;',
          'const std::vector<at::Tensor>* pg_targets = nullptr;\n    at::Tensor geometry;')
    # uid follows the shuffled training split across pyramid levels. The
    # upstream image_indices field is intentionally empty for batch size 1.
    patch('training/execution.h','struct TrainingDrawArgs\n{',
          'struct TrainingDrawArgs\n{\n    CameraImageIndices pg_uids{};')
    patch('training/training.cpp','targets.push_back(viewpoint_cam.target);',
          'arguments.pg_uids.index[targets.size()]=viewpoint_cam.uid;\n    targets.push_back(viewpoint_cam.target);')
    include('tensors.cpp','zipdepth_bind.h')
    include('tensors.cpp','fusion.h')
    patch('tensors.cpp','const auto result = Rasterizer::forward(','''pgsr::Scope scope;
    at::Tensor geometry;
    const auto& cfg=pgsr::options;
    const int step_offset=int(call.bind.step)-cfg.start;
    if (P && (cfg.normal>0 || cfg.distortion>0 || pgsr::zip_source.weight>0) && step_offset>=0 && step_offset%cfg.interval==0) {
        geometry=at::empty({pgsr::space(B,P,W,H)},s.means3D.options().dtype(at::kFloat));
        pgsr::setup(geometry.data_ptr<float>(),B,P,W,H,execution.depth_scale,cams.tan_fovx,cams.tan_fovy,call.bind.step);
        if (!replay) ++pgsr::options.draws;
    }
    const auto result = Rasterizer::forward(''')
    patch('tensors.cpp','&call.loss_targets}, std::move(projected_grads)',
          '&call.loss_targets, std::move(geometry)}, std::move(projected_grads)')
    change('tensors.cpp','    const int offset=int(update.adam_step)','    Rasterizer::backward(cams, scene, image,','''    pgsr::Scope scope;
    if (P>0 && pg.flatten>0)
        update.pg_flat=pg.flatten*B/(P*std::max(0.0001f,execution.depth_scale));
    if (c.geometry.defined()){
        update.pg_buffer=c.geometry.data_ptr<float>();
        pgsr::setup(update.pg_buffer,B,P,W,H,execution.depth_scale,cams.tan_fovx,cams.tan_fovy,update.adam_step);
        update.pg_view=pgsr::active.select;
        update.pg_normal=pgsr::active.inv_scale;
        for(int j=0;j<B;++j)
            pgsr::active.targets[j]=c.pg_targets->at(j).data_ptr<uint8_t>();
        auto zip=pgsr::zip_source.select(d.pg_uids,B,s.means3D.get_device());
        pgsr::loss(B,W,H,pg.normal,stream,graph ? &chain : nullptr,zip);
    }
''')
    include('rasterizer/rasterizer.cpp','fusion.h')
    f='rasterizer/rasterizer.cpp'
    # One owner per tile. An ordered (N,D) prefix at each RGB bucket
    # boundary is sufficient to recover the suffix during reverse traversal.
    patch(f,'const TileSplitBound tile_split_bound = tileSplitBound(sort_capacity, image_rule, capacity);',
          '''const bool fused = !RENDER && pgsr::active.plane;
    const TileSplitBound tile_split_bound = fused ? TileSplitBound{0,0}
        : tileSplitBound(sort_capacity, image_rule, capacity);''')
    patch(f,'+ required<TileSplitState>(tile_split_bound.cap)))',
          '+ required<TileSplitState>(tile_split_bound.cap) + (fused ? pgsr::prefix_bytes(bucket_sum) : 0)))')
    patch(f,'const TileSplitState tileSplitState = TileSplitState::fromChunk(sample_chunkptr, tile_split_bound.cap);',
          '''const TileSplitState tileSplitState = TileSplitState::fromChunk(sample_chunkptr, tile_split_bound.cap);
    if(fused) pgsr::bind_prefix(sampleState.sampled_T_ar,bucket_sum);''')
    patch(f,'const BACKWARD::BucketQueue buckets = bucketQueue(imgState, sampleState, total_tiles, bucket_cap);',
          '''const BACKWARD::BucketQueue buckets = bucketQueue(imgState, sampleState, total_tiles, bucket_cap);
    if(step.pg_buffer) pgsr::bind_prefix(sampleState.sampled_T_ar,bucket_cap);''')
    change(f,'    if (step.pg_buffer)\n        pgsr::run(', '    BACKWARD::preprocessAndStep(B,','')
    include('interface/render.cpp','c10/cuda/CUDAStream.h')
    include('interface/render.cpp','zipdepth_bind.h')
    include('interface/render.cpp','fusion.h')
    patch('interface/render.cpp','  raster.def("pg_draws",', '''  raster.def("pg_zip_align", [](at::Tensor maps,const at::Tensor& ids,const at::Tensor& xyz,
                                  const at::Tensor& poses,float fx,float fy,float extent){
      for (const auto* t : std::array<const at::Tensor*,4>{&maps,&ids,&xyz,&poses})
          if (!t->is_cuda() || t->get_device()!=c10::cuda::current_device() ||
              !t->is_contiguous() || !t->numel() || t->numel()>2147483647LL)
              throw py::value_error("Expected nonempty contiguous CUDA tensors");
      if (maps.dim()!=3 || maps.scalar_type()!=at::kHalf || maps.size(0)>65535 ||
          maps.size(1)<2 || maps.size(2)<2 || maps.size(1)>384 || maps.size(2)>576 ||
          ids.dim()!=2 || ids.size(0)!=maps.size(0) || ids.scalar_type()!=at::kInt ||
          xyz.dim()!=2 || xyz.size(1)!=3 || xyz.scalar_type()!=at::kFloat ||
          poses.dim()!=3 || poses.size(0)!=maps.size(0) || poses.size(1)!=3 ||
          poses.size(2)!=4 || poses.scalar_type()!=at::kFloat || !(fx>0 && fy>0 && extent>0))
          throw py::value_error("Invalid ZipDepth camera data");
      auto opts=maps.options().dtype(at::kFloat);
      auto pairs=at::empty({ids.size(0),ids.size(1),2},opts);
      auto ab=at::empty({ids.size(0),2},opts);
      pgsr::zip_align(maps.data_ptr(),maps.size(0),maps.size(2),maps.size(1),ids.data_ptr<int>(),
          ids.size(1),xyz.data_ptr<float>(),xyz.size(0),poses.data_ptr<float>(),fx,fy,extent,
          pairs.data_ptr(),ab.data_ptr(),c10::cuda::getCurrentCUDAStream().stream());
      return ab;
  });
  raster.def("pg_zip_input", [](const at::Tensor& src, int h,int w){
      if (!src.is_cuda() || src.scalar_type()!=at::kByte || src.dim()!=4 || !src.is_contiguous() ||
          src.size(1)!=3 || src.size(0)<1 || src.size(0)>8 || src.size(2)<1 || src.size(3)<1 ||
          src.size(2)>32767 || src.size(3)>32767 || h<2 || w<2 || h>384 || w>576 ||
          src.get_device()!=c10::cuda::current_device())
          throw py::value_error("Expected a CUDA batch of up to 8 RGB images");
      auto tensor=at::empty({8,3,384,576},src.options().dtype(at::kHalf));
      pgsr::zip_input(src.data_ptr<uint8_t>(),tensor.data_ptr(),src.size(0),src.size(2),src.size(3),h,w,
                      c10::cuda::getCurrentCUDAStream().stream());
      return tensor;
  });
  raster.def("pg_loss_weight_max", [] {return 10.f;});
  raster.def("pg_zipdepth", [](const at::Tensor& maps, float weight){
      if (!maps.is_cuda() || maps.scalar_type()!=at::kHalf || maps.dim()!=3 ||
          !maps.is_contiguous() || maps.size(0)<1 || maps.size(1)<2 || maps.size(2)<2 ||
          maps.size(1)>8192 || maps.size(2)>8192 || !(weight>0.f && weight<=10.f))
          throw py::value_error("Expected contiguous CUDA FP16 [N,H,W] ZipDepth maps and weight in (0,10]");
      pgsr::zip_source={maps,weight,0,0.f};
  });
  raster.def("pg_zip_patch", [](float fraction){
      if (!(fraction>=0.f && fraction<=1.f))
          throw py::value_error("ZipDepth patch fraction must be in [0,1]");
      pgsr::zip_source.patch=fraction;
  });
  raster.def("pg_zip_multiscale", [](float local, float plane, float coarse){
      if (!(local>0.f && local<=1.f && plane>=0.f && plane<=5.f && coarse>=0.f && coarse<=1.f))
          throw py::value_error("Invalid ZipDepth multiscale weights");
      auto& s=pgsr::zip_source;
      s.local=local; s.plane=plane; s.coarse=coarse;
  });
  raster.def("pg_zipdepth_clear", [] {pgsr::zip_source={};});
  raster.def("pg_zipdepth_draws", [] {return pgsr::zip_source.draws;});
  raster.def("pg_fused", [] {return true;});
  raster.def("pg_one_view", [](bool enabled){pgsr::one_view=enabled;});
  raster.def("pg_distortion", [](float weight){
      if (!(weight>=0.f && weight<=10.f)) throw py::value_error("Distortion weight must be in [0,10]");
      pgsr::options.distortion=weight;
  });
  raster.def("pg_draws",''')
    # The projection owns one set of adjoints per camera. Sum contributions
    # in the optimizer without another kernel or atomic pass over the points.
    f='rasterizer/backward_step.cu'
    change(f,'if (update && visible_any && (step.pg_buffer || step.pg_flat>0))', '    float* scale_warp =', '''if(update && visible_any) {
        if(step.pg_flat>0) {
            int axis=pgsr::shortest(activations.scale);
            grad_scale[axis]+=step.pg_flat*activations.scale[axis];
        }
        if(step.pg_buffer) {
            for(int j=0;j<B;++j) if((step.pg_view<0 || step.pg_view==j) && viewVisible(visible_views,j))
                pgsr::planeStep(idx+j*P,mean,activations.scale,R,activations.rotation,activations.rotation_inv_norm,
                    activations.rotation_clamped,viewmatrix+16*image_indices.index[j],
                    step,result.mean_gradient,grad_scale,grad_rotation);
        }
    }
''')
    patch('plane_axis.cuh','    gs[k]+=step.pg_flat*scale[k];','    // Flatness is applied once per batch by the fused optimizer.')
    patch('plane_axis.cuh','const float4 g=reinterpret_cast<const float4*>(step.pg_buffer)[i];',
          'float4 g=reinterpret_cast<const float4*>(step.pg_buffer)[i]; g.w*=step.pg_normal;')
    patch('z_planes.cu','#include "pgsr.h"', '#include "fusion.h"')
    patch('z_planes.cu','__global__ void consistency(Frame f) {','__device__ __forceinline__ void stencil(Frame f,int lo,int hi) {')
    patch('z_planes.cu','-f.edges[0])/max(1,f.edges[1]-f.edges[0])','-lo)/max(1,hi-lo)')
    patch('z_planes.cu','void run(const Raster::Cameras& cams,','__global__ void consistency(Frame f) {stencil(f,f.edges[0],f.edges[1]);}\nvoid run(const Raster::Cameras& cams,')
    with (src/'z_planes.cu').open('a') as f:
        f.write('\n#include "pg_loss.cuh"\n')
    forward(patch,include)
    backward(src,patch,include,change)


def forward(patch,include):
    f='rasterizer/forward.cu'
    include(f,'distortion.cuh')
    include(f,'plane_axis.cuh')
    include(f,'fusion.h')
    patch(f,'Divisor views;','''Divisor views;
    float4* pg_plane;
    float4* pg_grad;
    float pg_scale;
    int pg_select;''')
    patch(f,'out.counted_large_cap, divisor(B)};', '''out.counted_large_cap, divisor(B),
        pgsr::active.plane, pgsr::active.grad, pgsr::active.inv_scale, pgsr::active.select};''')
    patch(f,'if (a.cov2D_depth != nullptr)', '''if (a.pg_plane && (a.pg_select<0 || a.pg_select==cam)) {
        const mat3 axes=quatToRotation(rotation);
        float4 h=pgsr::plane(p_orig,pgsr::axis(axes,pgsr::shortest(scale)),view);
        h.w*=a.pg_scale;
        a.pg_plane[splat]=h;
        a.pg_grad[splat]={0,0,0,0};
    }
    if (a.cov2D_depth != nullptr)''')
    patch(f,'uint32_t last_contributor;', '''uint32_t last_contributor;
    float4 nd;
    float3 moments;
    float2 ray;
    const float4* attrs;''')
    patch(f,'Splat2RGB* rgb;', '''Splat2RGB* rgb;
    float4* attrs;
    const float4* planes;
    uint2* pg_prefix;
    float3* moment_prefix;''')
    patch(f,'storeAppearance(collected, block.thread_rank(), appearance);','''storeAppearance(collected, block.thread_rank(), appearance);
        if (COLOR && collected.planes)
            collected.attrs[block.thread_rank()]=collected.planes[coll_id];''')
    # The extra four channels consume exactly the RGB weights. The value is
    # kept in float during the walk because depth differences use adjacent rays.
    # 0 RGB only, 1 plane supervision, 2 planes with per-ray distortion.
    patch(f,'__device__ __forceinline__ void blendAlpha(','''template<int GEOMETRY>
__device__ __forceinline__ void blendAlpha(''')
    patch(f,'const uint32_t contributor)\n{\n\tif (skip)', 'const uint32_t contributor, const int slot)\n{\n\tif (skip)')
    patch(f,'const __half weight = __hmul(px.T(), alpha);','''const __half weight = __hmul(px.T(), alpha);
    if constexpr(GEOMETRY!=0) {
        const float4 a=px.attrs[slot];
        const float w=__half2float(weight)*kHalfColorInvScale;
        px.nd.x+=a.x*w; px.nd.y+=a.y*w; px.nd.z+=a.z*w; px.nd.w+=a.w*w;
        if constexpr(GEOMETRY==2) pgsr::accumulate(px.moments,a,px.ray,w);
    }''')
    patch(f,'__device__ __forceinline__ bool blendSplat2(PixelBlend& px, const Splat2 splats, const uint32_t member)',
          '''template<int GEOMETRY>
__device__ __forceinline__ bool blendSplat2(PixelBlend& px, const Splat2 splats, const uint32_t member, int j)''')
    for n in (0,1):
        patch(f,f'blendAlpha(px, skip{n}',f'blendAlpha<GEOMETRY>(px, skip{n}')
        patch(f,f'member + {n+1}u);',f'member + {n+1}u,j+{n});')
    patch(f,'template <bool CONTRIBUTORS, bool NO_TILE_SPLIT>','template <bool CONTRIBUTORS, bool NO_TILE_SPLIT, int GEOMETRY>')
    patch(f,'blendSplat2(px, splats, member + (uint32_t)q);','blendSplat2<GEOMETRY>(px, splats, member + (uint32_t)q, j_begin+q);')
    patch(f,'blendSplat2(px, splat2(collected, j, row), member + (uint32_t)(j - j_begin));',
          'blendSplat2<GEOMETRY>(px, splat2(collected, j, row), member + (uint32_t)(j - j_begin),j);')
    patch(f,'template <bool SCALED, bool CHECKPOINTS>','template <bool SCALED, bool CHECKPOINTS, int GEOMETRY=0>')
    patch(f,'blendChunk<CHECKPOINTS, !SCALED>','blendChunk<CHECKPOINTS, !SCALED, GEOMETRY>')
    patch(f,'storeBucketState(sampled_T_ar, bucket_slot++, local_pixel_id,\n','''{
                        if constexpr(GEOMETRY!=0){
                            const auto index=bucketStateIndex(bucket_slot*BLOCK_SIZE+local_pixel_id);
                            __half2* prefix=(__half2*)(collected.pg_prefix+index);
                            prefix[0]=__floats2half2_rn(px.nd.x,px.nd.y);
                            prefix[1]=__floats2half2_rn(px.nd.z,px.nd.w);
                            if constexpr(GEOMETRY==2) collected.moment_prefix[index]=px.moments;
                        }
                        storeBucketState(sampled_T_ar, bucket_slot++, local_pixel_id,\n''')
    patch(f,'? __float2half_rn(T_start * __half2float(px.T())) : px.T(), exit);',
          '? __float2half_rn(T_start * __half2float(px.T())) : px.T(), exit); }')
    patch(f,'template <ForwardVariant VARIANT>\n__device__ __forceinline__ void renderTile(',
          'template <ForwardVariant VARIANT, int GEOMETRY>\n__device__ __forceinline__ void renderTile(const pgsr::Fusion& pg,')
    patch(f,'renderWalk<false, TRAINING>(block, range.x,','''const int pg_cam=CAMERA_BATCH?tile_id/(horizontalTiles(W)*verticalTiles(H)):0;
    const bool use_plane=GEOMETRY && (pg.select<0 || pg.select==pg_cam);
    if constexpr(GEOMETRY!=0) {
        px.attrs=collected.attrs;
        if constexpr(GEOMETRY==2) {
            const float2 k=pg.focal[pg_cam];
            px.ray={(pixf.x+.5f-.5f*W)*k.x,(pixf.y+.5f-.5f*H)*k.y};
        }
        if (block.group_index().x==0 && local_pixel_id<2u*kMaxBatchViews)
            pg.edges[local_pixel_id]=0;
    }
    if (GEOMETRY && !use_plane) {
        CollectedSplats plain=collected;
        plain.planes=nullptr;
        renderWalk<false,TRAINING,false>(block,range.x,(int)(range.y-range.x),point_list,
            means2D_conic_opacity,rgb_opacity,plain,pixf,local_pixel_id,bucket_mask,sampled_T_ar,
            done,0u,px,bucket_slot);
    } else renderWalk<false, TRAINING, GEOMETRY>(block, range.x,''')
    patch(f,'const float3 color = blendedColor<false>(px, 1.0f);','''if constexpr(GEOMETRY!=0){
        if(inside && use_plane){
            const int v=pg.select<0?pg_cam:0;
            const int i=v*W*(2*pixel2Rows(H))+int(pixf.y)*W+int(pixf.x);
            const float2 k=pg.focal[pg_cam];
            float q=-(px.nd.x*((pixf.x+.5f-.5f*W)*k.x)+px.nd.y*((pixf.y+.5f-.5f*H)*k.y)+px.nd.z);
            pg.pixel[i]=px.nd;
            if constexpr(GEOMETRY==2) pg.moments[i]=px.moments;
            pg.alpha[i]=1.f-__half2float(px.T())*kHalfColorInvScale;
            pg.depth[i]=q>1.e-5f && px.nd.w>0 ? px.nd.w/q : 0;
        }
    }
    const float3 color = blendedColor<false>(px, 1.0f);''')
    patch(f,'template <ForwardVariant VARIANT>\n__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)',
          'template <ForwardVariant VARIANT, int GEOMETRY=0>\n__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)')
    patch(f,'const __grid_constant__ FORWARD::TileOrderTable tile_order)','const __grid_constant__ FORWARD::TileOrderTable tile_order, const __grid_constant__ pgsr::Fusion pg)')
    patch(f,'const CollectedSplats collected = {collected_rows, collected_slope, collected_rgb};','''__shared__ float4 attr[GEOMETRY ? BLOCK_SIZE : 1];
    const CollectedSplats collected={collected_rows,collected_slope,collected_rgb,attr,
        GEOMETRY?pg.plane:nullptr,pg.prefix,pg.moment_prefix};''')
    patch(f,'renderTile<VARIANT>(block, orderedTile(', 'renderTile<VARIANT, GEOMETRY>(pg,block, orderedTile(')
    patch(f,'const uint32_t tile_splits = min(*tile_split.tile_split_count, tile_split.tile_split_cap);',
          'if constexpr(GEOMETRY!=0) return;\n\t\tconst uint32_t tile_splits = min(*tile_split.tile_split_count, tile_split.tile_split_cap);')
    patch(f,'bg_color, pixels, tile_order);','bg_color, pixels, tile_order, pgsr::active);')
    for name in ('kTraining','kTrainingBatch'):
        kernel='renderCUDA<Variant::'+name
        patch(f,'launch('+kernel+'>,','launch(pgsr::active.moments ? '+kernel+',2> : pgsr::active.plane ? '+kernel+',1> : '+kernel+'>,')



def backward(src,patch,include,change):
    f='rasterizer/backward.cu'
    include(f,'fusion.h')
    include(f,'distortion.cuh')
    patch(f,'__half2 grad_color[NUM_CHANNELS];','__half2 grad_color[NUM_CHANNELS+4];')
    patch(f,'template <bool ABS_GRAD, bool HAS_COV2D_MAXT>\n__device__ __forceinline__ void bucketReduceGaussian',
          'template <bool ABS_GRAD, bool HAS_COV2D_MAXT, bool PG>\n__device__ __forceinline__ void bucketReduceGaussian')
    # Odd columns of these MMA instructions sum all components of the
    # corresponding pixel pair. The normal+distance gradients occupy four
    # previously idle lanes in each 16-lane RGB gradient reduction.
    change(f,'const float s2 = laneSelect<1u>(lane, d1.y, conic_a);','float k0 = laneSelect<4u>', '''float s2 = laneSelect<1u>(lane, d1.y, conic_a);
    float s3 = laneSelect<1u>(lane, d3.w, conic_b);
    if constexpr(PG!=0){
        const float4 d5=mma1688(sums.grad_color[3],sums.grad_color[4],reduction.quad_weight);
        const float4 d6=mma1688(sums.grad_color[5],sums.grad_color[6],reduction.quad_weight);
        if((lane&3u)==1u){s2=d5.y; s1=d5.w; s3=d6.y;}
        if((lane&3u)==2u)s2=d6.w;
    }
    ''')
    patch(f,'template <bool ABS_GRAD, bool HAS_COV2D_MAXT, int P>', 'template <bool ABS_GRAD, bool HAS_COV2D_MAXT, int P, int PG>')
    patch(f,'BucketSums& sums, const uint32_t maxT_gate)',
          'BucketSums& sums, const uint32_t maxT_gate, float3 ray, float distortion)')
    patch(f,'for (int ch = 0; ch < NUM_CHANNELS; ++ch)\n\t\tsums.grad_color[ch]',
          'for (int ch = 0; ch < (PG?7:3); ++ch)\n\t\tsums.grad_color[ch]')
    patch(f,'const __half2 delta = pixelGradientDot(color_halves, dlp, __hneg2(rec));','''__half2 delta = pixelGradientDot(color_halves, dlp, __hneg2(rec));
    if constexpr(PG!=0) {
        #pragma unroll
        for(int c=3;c<7;++c)delta=__hfma2(color_halves[c],dlp[c],delta);
        if constexpr(PG==2) {
            const float base=ray.y+float(2*P)*ray.z;
            pgsr::distortPair(color_halves+3,dlp[7],__float2half2_rn(ray.x),
                __floats2half2_rn(base,base+ray.z),__float2half2_rn(distortion),
                dchannel_dcolor,delta,sums.grad_color+3);
        }
    }''')
    patch(f,'template <RenderVariant VARIANT, bool CAMERA_BATCH>\n__global__',
          'template <RenderVariant VARIANT, bool CAMERA_BATCH, int PG=0>\n__global__')
    patch(f,'const uint32_t maxT_gate, const float pair_inv_scale)\n{','const uint32_t maxT_gate, const float pair_inv_scale, const __grid_constant__ pgsr::Fusion pg)\n{')
    patch(f,'constexpr uint32_t C = NUM_CHANNELS;', '''constexpr uint32_t C = NUM_CHANNELS;
    constexpr uint32_t G = PG==2 ? 8u : PG ? 7u : 3u;
    __shared__ uint2 geom_slot[PG ? (2*kBucketWarpsPerBlock*(1<<kMaxBucketShift)) : 1];''')
    patch(f,'BucketSlot* const own_slots =', '''if constexpr(PG!=0){
        const int c=lane%16;
        if(c==5||c==9||c==13||c==6){
            int channel=c==6 ? 3 : (c-5)/4;
            reduction.on=1;
            reduction.base=reinterpret_cast<char*>((float*)pg.grad+channel);
            reduction.stride_bytes=16;
            reduction.scale=kHalfColorInvScale*pair_inv_scale;
        }
    }
    BucketSlot* const own_slots =''')
    patch(f,'float x_pix = 0.0f, y_pix_base = 0.0f;', '''float x_pix = 0.0f, y_pix_base = 0.0f;
    float3 ray{};''')
    patch(f,'x_pix = (float)x;', '''x_pix = (float)x;
                        if constexpr(PG==2) {
                            float2 k=pg.focal[cam_id];
                            ray={(x+.5f-.5f*W)*k.x,(y_base+.5f-.5f*H)*k.y,k.y};
                        }''')
    patch(f,'const float partner_x =', '''if constexpr(PG==2) {
                    const float3 other={__shfl_xor_sync(kFullMask,ray.x,kHalfWarp),
                        __shfl_xor_sync(kFullMask,ray.y,kHalfWarp),__shfl_xor_sync(kFullMask,ray.z,kHalfWarp)};
                    if(exhausted) ray={other.x,other.y+(BLOCK_Y/2)*other.z,other.z};
                }
                const float partner_x =''')
    patch(f,'__half2 dlp[kBucketLanePixel2][C];','__half2 dlp[kBucketLanePixel2][G];')
    patch(f,'ch < C; ++ch)\n\t\t\tdlp[p][ch] = h_zero;', 'ch < G; ++ch)\n\t\t\tdlp[p][ch] = h_zero;')
    patch(f,'slots[s].gid = g;', '''slots[s].gid = g;
                                if constexpr(PG!=0){
                                    float4 h=(pg.select<0 || int(cam_id)==pg.select)?pg.plane[g]:make_float4(0,0,0,0);
                                    int index=int((reinterpret_cast<unsigned char*>(slots+s)-bucket_smem)/sizeof(BucketSlot));
                                    geom_slot[index]={half2Bits(__floats2half2_rn(h.x,h.y)),half2Bits(__floats2half2_rn(h.z,h.w))};
                                }''')
    patch(f,'uint32_t px2_state[3 + C];','uint32_t px2_state[3 + G];')
    # Each bucket starts from the transmittance after its last splat.
    # The suffix is (final - prefix) / T for non-final buckets, zero otherwise.
    patch(f,'const __half2 rec_px2 = pixelGradientDot(behind, dlp_px2, __float2half2_rn(-0.0f));','''__half2 rec_px2 = pixelGradientDot(behind, dlp_px2, __float2half2_rn(-0.0f));
                        if constexpr(PG!=0) {
                            const bool enabled=pg.select<0 || int(cam_id)==pg.select;
                            const uint32_t pair=(pg.select<0?cam_id:0)*px2_count+px2_id;
                            const uint4 gp=(enabled && inside_mask) ? ((const uint4*)pg.packed)[pair] : make_uint4(0,0,0,0);
                            const uint32_t words[4]={gp.x,gp.y,gp.z,gp.w};
                            #pragma unroll
                            for(int c=0;c<4;++c)px2_state[6+c]=words[c]&inside_mask;
                            if constexpr(PG==2) {
                                // Each half can terminate in a different bucket. Read only
                                // valid rows, including on an odd-height pyramid level.
                                float mu[2]={},tail[2]={};
                                #pragma unroll
                                for(int m=0;m<2;++m) {
                                    const uint32_t mask=m?kHighHalfMask:kLowHalfMask;
                                    if(enabled && (inside_mask&mask)) {
                                        const int index=(pg.select<0?state_base:0)+(y_base+2*p+m)*W+x;
                                        const float3 all=pg.moments[index];
                                        mu[m]=__half2float(__float2half_rn(pgsr::center(all)));
                                        if(behind_mask&mask) {
                                            const float3 pre=pg.moment_prefix[px2_state_index+m];
                                            tail[m]=pgsr::suffix(all,pre,mu[m])*pg.distortion
                                                *kHalfColorScale/__half2float(T_pix[m]);
                                        }
                                    }
                                }
                                px2_state[10]=half2Bits(__floats2half2_rn(mu[0],mu[1]));
                                rec_px2=__hadd2(rec_px2,__floats2half2_rn(tail[0],tail[1]));
                            }
                            if(enabled && px2_behind) {
                                const uint4 pp=*((const uint4*)(pg.prefix+px2_state_index));
                                const int index=(pg.select<0?state_base:0)+(y_base+2*p)*W+x;
                                const float4 n0=pg.pixel[index];
                                const float4 n1=pg.pixel[index+W];
                                const __half2 tail[4]={
                                    __floats2half2_rn(n0.x-__low2float(bitsHalf2(pp.x)),n1.x-__low2float(bitsHalf2(pp.z))),
                                    __floats2half2_rn(n0.y-__high2float(bitsHalf2(pp.x)),n1.y-__high2float(bitsHalf2(pp.z))),
                                    __floats2half2_rn(n0.z-__low2float(bitsHalf2(pp.y)),n1.z-__low2float(bitsHalf2(pp.w))),
                                    __floats2half2_rn(n0.w-__high2float(bitsHalf2(pp.y)),n1.w-__high2float(bitsHalf2(pp.w)))};
                                __half2 r=h_zero;
                                #pragma unroll
                                for(int c=0;c<4;++c)r=__hfma2(tail[c],bitsHalf2(px2_state[6+c]),r);
                                __half2 scale=__hmul2(inv_T,__float2half2_rn(kHalfColorScale));
                                rec_px2=__hadd2(rec_px2,half2Masked(__hmul2(r,scale),behind_mask));
                            }
                        }''')
    patch(f,'uint32_t helped[3 + C];','uint32_t helped[3 + G];')
    patch(f,'w < 3 + (int)C;', 'w < 3 + (int)G;')
    # The remaining arrays transfer full pixel adjoints between the two
    # half-warps, including when the queue runs out part way through a warp.
    path='rasterizer/backward.cu'
    # Avoid widening the RGB input loads and colour plane strides above.
    for a,b in [('if (owner)\n\t\t\t\t\t\t{\n\t\t\t\t\t\t\trec[p]', '__pipeline_wait_prior(0);'),
                ('const auto partner = []','const float partner_x'),
                ('__half2 color_halves[C];','++slot_index;')]:
        data=(src/path).read_text()
        snippet=data[data.index(a):data.index(b,data.index(a))]
        fixed=snippet.replace('ch < C;', 'ch < G;').replace('dlp_px2[C]', 'dlp_px2[G]').replace('color_halves[C]', 'color_halves[G]')
        fixed=fixed.replace('ch < G;', 'ch < (PG?7:3);') if a.startswith('__half2 color_halves') else fixed
        fixed=fixed.replace('rec[P], sums, maxT_gate);','rec[P], sums, maxT_gate, ray, pg.distortion);')
        fixed=fixed.replace('BucketSums sums;', '''if constexpr(PG!=0){
                const uint2 attr=geom_slot[slot_index];
                color_halves[3]=__low2half2(bitsHalf2(attr.x));
                color_halves[4]=__high2half2(bitsHalf2(attr.x));
                color_halves[5]=__low2half2(bitsHalf2(attr.y));
                color_halves[6]=__high2half2(bitsHalf2(attr.y));
            }
            BucketSums sums;''').replace('HAS_COV2D_MAXT, P>(', 'HAS_COV2D_MAXT, P, PG>(').replace('bucketReduceGaussian<ABS_GRAD, HAS_COV2D_MAXT>(', 'bucketReduceGaussian<ABS_GRAD, HAS_COV2D_MAXT, (PG!=0)>(')
        patch(f,snippet,fixed)
    data=(src/f).read_text()
    start=data.index('template <bool CAMERA_BATCH>\nstatic decltype(&renderCUDA')
    snippet=data[start:data.index('cudaError_t BACKWARD::queryBucketOccupancy',start)]
    patch(f,snippet,snippet.replace('template <bool CAMERA_BATCH>','template <bool CAMERA_BATCH, int PG=0>').replace(', CAMERA_BATCH>',', CAMERA_BATCH, PG>'))
    patch(f,'const auto kernel = B > 1 ? renderKernel<true>(variant) : renderKernel<false>(variant);\n\tlaunch_graph::launchOrRecord',
        '''const auto kernel = pgsr::active.moments
        ? (B>1 ? renderKernel<true,2>(variant) : renderKernel<false,2>(variant))
        : pgsr::active.plane
        ? (B>1 ? renderKernel<true,true>(variant) : renderKernel<false,true>(variant))
        : (B>1 ? renderKernel<true>(variant) : renderKernel<false>(variant));
    launch_graph::launchOrRecord''')
    patch(f,'freq_transmittance_gate, 1.0f / pixelGradientScale(H * W));',
          'freq_transmittance_gate, 1.0f / pixelGradientScale(H * W), pgsr::active);')
