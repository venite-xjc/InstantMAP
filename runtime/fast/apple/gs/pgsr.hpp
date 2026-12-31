// Included inside Engine. Only the optional InstantPGSR V2 configuration
// allocates geometric history or creates these pipeline states.
struct PlaneParams {
    int32_t selected;
    uint32_t enabled;
    float invExtent, normal, distortion, flatten;
} pg = {};
struct PlaneOptions {
    int32_t fast, start, interval;
    float normal, distortion, flatten;
} pgOptions = {};
static_assert(sizeof(PlaneParams) == 24 && sizeof(PlaneOptions) == 24);
uint32_t pgDraws = 0;
Pipeline pgFeatures = nil, pgDraw = nil, pgSetup = nil, pgNormal = nil;
Pipeline pgPack = nil, pgBack = nil, pgAdam = nil;
Buffer pgAttr = nil, pgGrad = nil, pgND = nil, pgDepth = nil, pgAdj = nil;
Buffer pgPrefix = nil, pgMoments = nil, pgMomentPrefix = nil;
Buffer pgEdges = nil, pgGZ = nil, pgResidual = nil;

struct ZipSettings {
    uint32_t w, h, count, side;
    float weight, patch, localMix, plane, coarse;
    uint32_t ids[4];
} zip = {};
static_assert(sizeof(ZipSettings) == 52);
Buffer zipMaps = nil;
Pipeline zipLoss = nil;
uint32_t zipDraws = 0, zipBatch = 0;
float zipWeight = 0;

void configureZip(const uint16_t *maps, const ZipSettings &cfg) {
    require(pgAdam && !zipMaps && maps && cfg.w>=2 && cfg.w<=8192 && cfg.h>=2 && cfg.h<=8192 &&
            cfg.count>0 && cfg.weight>0 && cfg.weight<=10 && cfg.patch>=0 && cfg.patch<=1 &&
            cfg.localMix>=0 && cfg.localMix<=1 && cfg.plane>=0 && cfg.plane<=5 &&
            cfg.coarse>=0 && cfg.coarse<=1, "Invalid ZipDepth configuration");
    zipLoss = pipeline(compile("zipdepth.metal"), "zipLoss");
    require(zipLoss.threadExecutionWidth==32 && zipLoss.maxTotalThreadsPerThreadgroup>=256,
            "ZipDepth requires 32-lane SIMD and groups of 256 threads");
    zip = cfg;
    zipWeight = cfg.weight;
    zipMaps = buffer(size_t(cfg.count)*cfg.w*cfg.h*2);
    memcpy(zipMaps.contents, maps, zipMaps.length);
}

void zipViews(const uint32_t *ids, uint32_t batch) {
    require(zipMaps && ids && batch>0 && batch<=4, "Missing ZipDepth maps or camera selection");
    for (uint32_t i=0; i<batch; ++i) {
        require(ids[i]<zip.count, "Missing ZipDepth training UID");
        zip.ids[i] = ids[i];
    }
    zipBatch = batch;
}

void zipGradient(Cmd c, const Params &p, uint32_t views) {
    for (uint32_t side=16; side <= (zip.localMix>0 ? 32u : 16u); side*=2) {
        zip.side = side;
        auto enc = kernel(c,zipLoss,{pgDepth, image, zipMaps, pgGZ});
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&pg length:sizeof(pg) atIndex:9];
        [enc setBytes:&zip length:sizeof(zip) atIndex:10];
        dispatch(enc, MTLSizeMake(divUp(p.w,side)*divUp(p.h,side),views,1),256);
    }
    ++zipDraws;
}

void configurePG(PlaneOptions options) {
    require(training && !online && !pgAdam, "Expected a new offline optimizer");
    require((options.fast == 0 || options.fast == 1) && options.start > 0 && options.interval > 0 &&
            std::isfinite(options.normal) && options.normal >= 0 &&
            std::isfinite(options.flatten) && options.flatten >= 0 &&
            options.distortion >= 0 && options.distortion <= 10, "Invalid PGSR settings");
    auto lib = compile("pgsr_train.metal");
    pgFeatures = pipeline(lib, "trainingPlanes");
    pgDraw = pipeline(lib, "draw");
    pgSetup = pipeline(lib, "setupPlaneLoss");
    pgNormal = pipeline(lib, "normalLoss");
    pgPack = pipeline(lib, "packPlaneLoss");
    pgBack = pipeline(lib, "backward");
    pgAdam = pipeline(lib, "optimize");
    pgOptions = options;
}

void runPG(Cmd c, Pipeline pipeline, const Params &p, std::initializer_list<Buffer> buffers,
           uint32_t count, unsigned threads = 128, std::initializer_list<Buffer> extra = {}, uint32_t rows = 1) {
    auto enc = kernel(c, pipeline, buffers);
    [enc setBytes:&p length:sizeof(p) atIndex:buffers.size()];
    [enc setBytes:&pg length:sizeof(pg) atIndex:9];
    uint32_t at = 10;
    for (auto buf : extra) {
        [enc setBuffer:buf offset:0 atIndex:at];
        ++at;
    }
    dispatch(enc, MTLSizeMake(divUp(count, threads), rows, 1), threads);
}

bool beginPG(Cmd c, const Params &p, uint32_t tiles, uint32_t pairs) {
    if (!pgAdam || !p.train) return false;
    const auto &cfg = pgOptions;
    const int offset = int(p.step) - cfg.start;
    const float scale = float(1u << std::max(0, 31-__builtin_clz(p.w*p.h)-8));
    const float multiplier = cfg.fast ? float(p.b) : 1.f;
    pg.selected = cfg.fast ? int((p.step-1)%p.b) : -1;
    pg.enabled = offset >= 0 && offset % cfg.interval == 0 &&
                 (cfg.normal > 0 || cfg.distortion > 0 || zipMaps);
    if (zipMaps) {
        require(zipBatch==p.b, "Missing ZipDepth UIDs for this batch");
        zipBatch=0;
        zip.weight=zipWeight*multiplier*scale/(p.w*p.h);
    }
    pg.invExtent = p.extent > .0001f ? 1.f/p.extent : 1.f;
    pg.flatten = cfg.flatten*p.b / (float(n)*std::max(.0001f,p.extent));
    pg.normal = cfg.normal*multiplier*scale/std::max(1,(int(p.w)-2)*(int(p.h)-2));
    pg.distortion = cfg.distortion*multiplier*scale/(p.w*p.h);
    if (!pg.enabled) {
        space(pgGrad, 16);
        return false;
    }
    const uint32_t views = cfg.fast ? 1 : p.b;
    const size_t pix = size_t(views)*p.w*p.h, states = size_t(pairs>>6)*128;
    space(pgAttr, views*n*16);
    space(pgGrad, views*n*16);
    space(pgND, pix*16);
    space(pgDepth, pix*4);
    space(pgGZ, pix*4);
    space(pgResidual, pix*16);
    space(pgAdj, pix*8);
    space(pgEdges, views*8);
    space(pgPrefix, states*8);
    space(pgMoments, pg.distortion > 0 ? pix*12 : 0);
    space(pgMomentPrefix, pg.distortion > 0 ? states*12 : 0);
    zero(c, pgEdges);
    runPG(c, pgFeatures, p, {G, projected, pgAttr, pgGrad}, views*p.n);
    runPG(c, pgDraw, p, {starts, keys, projected, image, checkpoints, last}, tiles*32, 32,
          {pgAttr, pgND, pgDepth, pgPrefix, pgMoments, pgMomentPrefix});
    ++pgDraws;
    return true;
}

// Densification allocates a second full copy of the parameters and
// optimizer state. All plane outputs are private to the completed draw.
void releasePlaneScratch() {
    pgAttr = pgGrad = pgND = pgDepth = pgAdj = nil;
    pgPrefix = pgMoments = pgMomentPrefix = nil;
    pgGZ = pgResidual = nil;
}

void backwardPG(Cmd c, const Params &p, uint32_t tiles) {
    const uint32_t views = pgOptions.fast ? 1 : p.b, pix = p.w*p.h*views;
    runPG(c, pgSetup, p, {target, pgEdges, pgGZ, pgResidual}, p.w*p.h, 256, {}, views);
    if (zipMaps) zipGradient(c, p, views);
    runPG(c, pgNormal, p, {target, pgEdges, pgND, pgDepth, image, pgGZ, pgResidual}, pix);
    runPG(c, pgPack, p, {pgND, pgDepth, pgGZ, pgResidual, pgAdj}, pix);
    runPG(c, pgBack, p, {starts, keys, projected, image, dl, gradients, checkpoints, last}, tiles*32, 32,
          {pgAttr, pgND, pgAdj, pgPrefix, pgMoments, pgMomentPrefix, pgGrad});
}
