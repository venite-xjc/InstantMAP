// Isolated Metal command stream. No global change to the Linux CUDA dispatch.
#include "../backend.hpp"
#include <dispatch/dispatch.h>

namespace instantmap {
struct alignas(16) Gaussian {
    float pos[4], logs[4], quat[4], sh[48];
};
struct alignas(16) Moment {
    float m[11], r[11], pad[2], rgb[64], ema[4];
};
struct Upper16 {
    uint16_t bits;
    operator float() const {
        uint32_t word = uint32_t(bits) << 16;
        float value;
        memcpy(&value, &word, sizeof(value));
        return value;
    }
};
struct alignas(16) PackedGaussian {
    float pos[4], logs[4], quat[4], dc[4];
    Upper16 sh[45];
};
struct alignas(16) PackedMoment {
    Upper16 m[11], r[11], pad[2], rgb[64];
    float ema[4];
};
static_assert(sizeof(PackedGaussian) == 160 && sizeof(PackedMoment) == 192);
struct Stats {
    float grad, absGrad;
    uint32_t count, ever, seen, high, low, start, k[3];
};
struct Probe {
    uint32_t counts[27];
    float loss[27];
};
struct View {
    float x[4], y[4], z[4], center[4];
};
struct Params {
    uint32_t n, w, h, b, tw, th, degree, step;
    float fx, fy, compact, lr, slr, rlr, entropy, reg, invBias1, invBias2, extent, ema;
    uint32_t freq, record, quantized, train;
    View views[4];
};
static_assert(sizeof(Gaussian) == 240 && sizeof(Moment) == 368 && sizeof(Params) == 352);
struct Engine : Device {
    Pipeline projection, scan, emit, sort, merge, render, lossGrad, back, adam, freq, reblock;
    Pipeline quality, bounds, cells;
    Pipeline combineTiles = nil;
    Params gradientParams{};
    Buffer tileBase = nil, tileWritten = nil, tileParts = nil;
    Cmd pending = nil;
    void drain() {
        if (!pending) return;
        Cmd prev = pending;
        pending = nil;
        [prev waitUntilCompleted];
        check(prev.status == MTLCommandBufferStatusCompleted, prev.error, "Metal training failed");
    }
    Pipeline planeFeatures = nil, planeBlend = nil;
    Buffer planes = nil, geometry = nil;
    Pipeline transport = nil, regularize = nil, votes = nil, coverage = nil;
    Buffer exponents = nil;
    Buffer partial = nil;
    uint32_t lastW = 0, lastH = 0, lastBatch = 0;
    Buffer G, M, S, P, features = nil;
    Buffer projected = nil, hist = nil, starts = nil, cursor = nil, keys = nil, tmp = nil, image = nil,
           target = nil;
    Buffer gradients = nil, dl = nil, checkpoints = nil, last = nil;
    size_t n = 0, peak = 0, base = 0, mapPixels = 0;
    uint32_t maxPairs = 0;
    bool training, online, packed;
    uint32_t degree = 0;
    bool quantized = false;
    explicit Engine(const char *dir, const float *data, int count, int mode)
        : Device(dir), n(count), training(mode != 0), online(mode == 2), packed(mode == 3) {
        require(data && count > 0 && count <= 8000000, "Invalid model");
        base = gpu.currentAllocatedSize;
        auto lib = compile(online ? "instantgs_live.metal" :
                           packed ? "instantgs_packed.metal" : "instantgs.metal");
        projection = pipeline(lib, "project");
        scan = pipeline(lib, "prefix");
        emit = pipeline(lib, "emitKeys");
        if (packed) combineTiles = pipeline(lib, "combineTiles");
        sort = pipeline(lib, "sortTiles");
        merge = pipeline(lib, "mergeTiles");
        render = pipeline(lib, "draw");
        G = buffer((packed ? sizeof(PackedGaussian) : sizeof(Gaussian)) * n);
        if (packed) {
            auto rows = static_cast<PackedGaussian *>(G.contents);
            for (size_t i = 0; i < n; i++) {
                memcpy(&rows[i], data + i * 60, 15 * sizeof(float));
                for (size_t j = 0; j < 45; j++) {
                    uint32_t word;
                    memcpy(&word, data + i * 60 + 15 + j, sizeof(word));
                    require(!(word & 65535u), "Packed training needs exactly representable initial SH");
                    rows[i].sh[j].bits = uint16_t(word >> 16);
                }
            }
        } else {
            memcpy(G.contents, data, G.length);
        }
        if (online) {
            transport = pipeline(lib, "liveWarp");
            regularize = pipeline(lib, "liveProject");
            votes = pipeline(lib, "liveVotes");
            coverage = pipeline(lib, "liveCoverage");
            reserveExponents(n);
        }
        if (training) {
            lossGrad = pipeline(lib, "lossGrad");
            quality = pipeline(lib, "quality");
            cells = pipeline(lib, "mobileCells");
            bounds = pipeline(lib, "projectBounds");
            back = pipeline(lib, "backward");
            adam = pipeline(lib, "optimize");
            reblock = pipeline(lib, "reblock");
            freq = pipeline(lib, "frequency");
            M = buffer((packed ? sizeof(PackedMoment) : sizeof(Moment)) * n);
            S = buffer(sizeof(Stats) * n);
            P = buffer(sizeof(Probe) * n);
            auto c = command();
            zero(c, M);
            zero(c, S);
            zero(c, P);
            finish(c);
        }
        measure();
    }
    // Stream append.cpp resets the optimizer block intersecting the tail,
    // without resetting its live SH attributes or density observations.
    void append(const Gaussian *rows, int count) {
        require(online && rows && count > 0 && n+count <= 4000000, "Invalid online append");
        size_t first=n, last=first+count, below=first/32*32;
        size_t capacity=std::min<size_t>(4000000,std::max(last,first+std::max<size_t>(256,first/4)));
        auto extend=[&](Buffer old,size_t stride) -> Buffer {
            if(old.length>=last*stride)return old;
            Buffer next=buffer(capacity*stride);
            memcpy(next.contents, old.contents, first*stride);
            return next;
        };
        Buffer g=extend(G,sizeof(Gaussian)), m=extend(M,sizeof(Moment));
        Buffer s=extend(S,sizeof(Stats)), p=extend(P,sizeof(Probe));
        memcpy(static_cast<Gaussian *>(g.contents)+first,rows,count*sizeof(Gaussian));
        memset(static_cast<Moment *>(m.contents)+below,0,(last-below)*sizeof(Moment));
        memset(static_cast<Stats *>(s.contents)+first,0,count*sizeof(Stats));
        memset(static_cast<Probe *>(p.contents)+first,0,count*sizeof(Probe));
        measure();
        reserveExponents(last);
        G=g;M=m;S=s;P=p;n=last;
    }
    void reserveExponents(size_t count) {
        size_t bytes = ((count+31)/32)*45;
        if (exponents.length >= bytes) return;
        auto out = buffer(bytes);
        memset(out.contents,0,bytes);
        if (exponents) memcpy(out.contents,exponents.contents,exponents.length);
        exponents=out;
    }
    void measure() {
        size_t bytes = gpu.currentAllocatedSize;
        peak = std::max(peak, bytes > base ? bytes - base : 0ul);
    }
    void space(Buffer __strong &v, size_t bytes) {
        if (!v || v.length < bytes) {
            v = nil;
            v = buffer(std::max<size_t>(bytes, 256));
        }
    }
    void run(Pipeline state, Cmd cmd, std::initializer_list<Buffer> args, const Params &p, uint32_t num,
             int threads = 256) {
        auto e = kernel(cmd, state, args);
        [e setBytes:&p length:sizeof(p) atIndex:args.size()];
        if (packed && state == emit)
            [e setBuffer:tileBase offset:0 atIndex:args.size()+1];
        if (packed && (state == back || state == freq || state == adam)) {
            [e setBuffer:tileBase offset:0 atIndex:args.size()+1];
            [e setBuffer:tileWritten offset:0 atIndex:args.size()+2];
        }
        if (online && (state == adam || state == reblock))
            [e setBuffer:exponents offset:0 atIndex:args.size()+1];
        dispatch(e, MTLSizeMake(divUp(num, threads), 1, 1), threads);
    }
    void regroup(uint32_t step) {
        if (!quantized) return;
        if (online) reserveExponents(n);
        Params p{};
        p.n = uint32_t(n);
        p.step = step;
        p.degree = degree;
        auto c = command();
        run(reblock, c, {G, M}, p, p.n);
        finish(c);
    }
    // Diagnostic readback still exposes the complete dense gradient, including
    // zeros for invalid splats. Training consumes the per-tile records directly.
    void materializeGradients() {
        const auto &p = gradientParams;
        if (!packed || !p.n) return;
        uint32_t views = p.n * p.b;
        space(gradients, size_t(views) * 48);
        auto c = command();
        run(combineTiles, c, {projected, tileBase, tileWritten, tileParts, gradients}, p, views);
        finish(c);
        measure();
        gradientParams = {};
    }
    void score(uint32_t slot, float *out) {
        require(out && slot < lastBatch, "No training image for that slot");
        uint32_t tilesX = divUp(lastW, 32), tilesY = divUp(lastH, 16);
        size_t count = size_t(tilesX) * tilesY * 3;
        space(partial, count * 2 * sizeof(float));
        auto c = command();
        auto e = kernel(c, quality, {image, target, partial});
        const uint32_t size[4] = {lastW, lastH, slot, 0};
        [e setBytes:size length:sizeof(size) atIndex:3];
        dispatch(e, MTLSizeMake(tilesX, tilesY, 3), 256);
        finish(c);
        measure();
        auto sums = static_cast<const float *>(partial.contents);
        double mse = 0, ssim = 0, samples = 3.0 * lastW * lastH;
        for (size_t i = 0; i < count; ++i) {
            mse += sums[2*i];
            ssim += sums[2*i+1];
        }
        require(std::isfinite(mse) && std::isfinite(ssim), "Nonfinite training quality");
        out[0] = mse > 0 ? std::min(99., -10. * std::log10(mse / samples)) : 99.;
        out[1] = ssim / samples;
    }
    #include "pgsr.hpp"
    void step(Params &p, const uint8_t *rgb, float *out, float *maps = nullptr,
              const uint32_t *indices = nullptr) {
        lastBatch = 0;
        gradientParams = {};
        require(p.n == n && p.b >= 1 && p.b <= 4 && p.w > 0 && p.h > 0 && p.w <= 16384 && p.h <= 16384 &&
                    p.w * p.h * p.b <= (1 << 26) && p.degree <= 3 && p.fx > 0 && p.fy > 0 && p.compact > 0 &&
                    p.compact <= 1,
                "Invalid render dimensions");
        require(!p.train || (training && rgb && p.step >= 1 && p.step < 1000), "Invalid optimizer inputs");
        require(!packed || (p.train && p.quantized), "Packed state requires quantized training");
        p.tw = divUp(p.w, 16);
        p.th = divUp(p.h, 8);
        uint32_t tiles = p.tw * p.th * p.b, views = p.n * p.b, pix = p.b * p.w * p.h;
        space(projected, size_t(views) * 32);
        space(hist, (tiles + 5) * 4);
        space(starts, (tiles + 2) * 4);
        space(cursor, tiles * 4);
        space(image, size_t(pix) * 16);
        auto c = command();
        zero(c, hist);
        if (packed) {
            space(tileBase, size_t(views) * 8);
            auto e = kernel(c, projection, {G, projected, hist});
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e setBuffer:tileBase offset:0 atIndex:4];
            dispatch(e, MTLSizeMake(divUp(p.n, 256), 1, 1), 256);
        } else run(projection, c, {G, projected, hist}, p, p.n);
        run(scan, c, {hist, starts, cursor}, p, 256);
        if (p.train) {
            degree = p.degree;
            quantized = p.quantized;
            space(target, size_t(pix) * 3);
            space(dl, size_t(pix) * 16);
            if (!packed) {
                space(gradients, size_t(views) * 48);
                auto clear = [c blitCommandEncoder];
                [clear fillBuffer:gradients range:NSMakeRange(0, size_t(views) * 48) value:0];
                [clear endEncoding];
            }
        }
        [c commit];
        // The previous Adam dispatch precedes this projection on the same
        // queue. Its target is safe to overwrite only after it completes.
        if (pending) drain();
        if (indices) {
            size_t bytes = size_t(p.w) * p.h * 3;
            auto dst = static_cast<uint8_t *>(target.contents);
            for (uint32_t i=0; i<p.b; ++i)
                memcpy(dst + bytes*i, rgb + bytes*indices[i], bytes);
        } else if (p.train) memcpy(target.contents, rgb, size_t(pix) * 3);
        [c waitUntilCompleted];
        check(c.status == MTLCommandBufferStatusCompleted, c.error, "Projection failed");
        auto offsets = static_cast<const uint32_t *>(starts.contents);
        const uint32_t pairs = offsets[tiles], maxCount = offsets[tiles + 1];
        maxPairs = std::max(maxPairs, pairs);
        require(pairs <= (1u << 26) && maxCount <= p.n, "Tile pair budget exceeded");
        // Only boundaries between groups require a checkpoint. For a tile
        // [a,b), floor(b/64)-floor(a/64) always covers floor((b-a-1)/64).
        space(checkpoints, p.train ? size_t(pairs >> 6) * 128 * 8 : 0);
        space(last, p.train ? size_t(pix) * 4 : 0);
        space(keys, 8ul * (pairs + pairs / 6));
        c = command();
        if (packed) {
            uint32_t pieces = static_cast<const uint32_t *>(hist.contents)[tiles];
            require(pieces == pairs, "Invalid gradient slot count");
            space(tileWritten, 4ul * divUp(pairs, 4));
            space(tileParts, 48ul * pairs);
            zero(c, tileWritten);
        }
        run(emit, c, {projected, cursor, keys}, p, views);
        if (maxCount > 1) {
            space(tmp, maxCount > 1024 ? keys.length : 0);
            auto e = kernel(c, sort, {starts, keys, tmp});
            dispatch(e, MTLSizeMake(tiles, divUp(maxCount, 1024), 1), 128);
        }
        for (uint width = 1024; width < maxCount; width *= 2) {
            auto e = kernel(c, merge, {starts, keys, tmp});
            [e setBytes:&width length:4 atIndex:3];
            dispatch(e, MTLSizeMake(tiles, 1, 1), 256);
        }
        bool fused = beginPG(c, p, tiles, pairs);
        if (!fused) run(render, c, {starts, keys, projected, image, checkpoints, last}, p, tiles * 32, 32);
        if (maps) {
            if (!planeBlend) {
                auto lib = compile("instantpgsr.metal");
                planeFeatures = pipeline(lib, "planeFeatures");
                planeBlend = pipeline(lib, "planeBlend");
            }
            space(planes, n * 16);
            space(geometry, size_t(pix) * 24);
            run(planeFeatures, c, {G, projected, planes}, p, p.n);
            run(planeBlend, c, {starts, keys, projected, planes, geometry}, p, tiles * 128, 128);
        }
        if (p.train) {
            auto lossEncoder = kernel(c, lossGrad, {image, target, dl});
            [lossEncoder setBytes:&p length:sizeof(p) atIndex:3];
            if (packed)
                dispatch(lossEncoder, MTLSizeMake(divUp(p.w, 28), divUp(p.h, 32), p.b), 32);
            else
                dispatch(lossEncoder, MTLSizeMake(divUp(p.w, 16), divUp(p.h, 16), p.b), 256);
            // Packed backward, frequency statistics and Adam share the same
            // per-tile records. Other modes use their original atomic buffer.
            Buffer grad = packed ? tileParts : gradients;
            if (fused) backwardPG(c, p, tiles);
            else {
                uint32_t splits = packed && tiles <= 2048 ? 8 : 1;
                run(back, c, {starts, keys, projected, image, dl, grad, checkpoints, last}, p, tiles * splits * 32, 32);
            }
            if (p.freq) {
                require(features && mapPixels == pix && P.length >= n * sizeof(Probe),
                        "Structure pyramid missing");
                run(freq, c, {G, projected, grad, S, P, features, dl}, p, p.n);
                mapPixels = 0;
            }
            if (pgAdam) runPG(c, pgAdam, p, {G, M, S, projected, gradients, hist}, p.n, 256, {pgGrad});
            else run(adam, c, {G, M, S, projected, grad, hist}, p, p.n);
        }
        measure();
        if (indices && !out) {
            pending = c;
            [c commit];
        } else finish(c);
        if (packed) gradientParams = p;
        if (out) memcpy(out, image.contents, size_t(pix) * 16);
        if (maps) memcpy(maps, geometry.contents, size_t(pix) * 24);
        lastW = p.w;
        lastH = p.h;
        lastBatch = p.train ? p.b : 0;
    }
};
#include "density.hpp"
} // namespace instantmap
using namespace instantmap;
extern "C" {
const char *gs_error() { return error_text.c_str(); }
int gs_create(const char *folder, const float *data, int count, int train, Engine **engine) {
    return protect([&] { *engine = new Engine(folder, data, count, train); });
}
void gs_destroy(Engine *e) {
    @autoreleasepool {
        if (e && e->pending) [e->pending waitUntilCompleted];
        delete e;
    }
}
int gs_maps(Engine *e, const void *data, size_t pixels) {
    return protect([&] {
        require(data && pixels > 0 && pixels <= (1ul << 26), "Invalid structure maps");
        e->space(e->features, pixels * 2);
        memcpy(e->features.contents, data, pixels * 2);
        e->mapPixels = pixels;
    });
}
const char *gs_name(Engine *e) { return e->gpu.name.UTF8String; }
int gs_run(Engine *e, Params *p, const uint8_t *rgb, float *out) {
    return protect([&] { e->step(*p, rgb, out); });
}
int gs_run_indexed(Engine *e, Params *p, const uint8_t *rgb, uint32_t count,
                   const uint32_t *indices, float *out) {
    return protect([&] {
        require(e->packed && p->b <= 4 && indices, "Expected packed training inputs");
        for (uint32_t i=0; i<p->b; ++i)
            require(indices[i] < count, "Invalid training image index");
        e->step(*p, rgb, out, nullptr, indices);
    });
}
int gs_drain(Engine *e) {
    return protect([&] { e->drain(); });
}
int gs_configure_pg(Engine *e, const Engine::PlaneOptions *options) {
    return protect([&] {
        require(!e->packed, "Plane training requires the full state layout");
        e->configurePG(*options);
    });
}
int gs_zip_init(Engine *e, const uint16_t *maps, const Engine::ZipSettings *settings) {
    return protect([&] { e->configureZip(maps,*settings); });
}
int gs_zip_views(Engine *e, const uint32_t *indices, uint32_t count) {
    return protect([&] { e->zipViews(indices,count); });
}
uint32_t gs_zip_draws(Engine *e) { return e->zipDraws; }
uint32_t gs_pg_draws(Engine *e) { return e->pgDraws; }
int gs_planes(Engine *e, Params *p, float *out, float *maps) {
    return protect([&] {
        require(e && p && out && maps && !p->train && p->b == 1, "Expected a single plane render");
        e->step(*p, nullptr, out, maps);
    });
}
int gs_append(Engine *e, const Gaussian *rows, int count) {
    return protect([&] { e->append(rows,count); });
}
int gs_begin_pickup(Engine *e) {
    return protect([&] {
        require(e->online && !e->quantized, "Invalid pickup state");
        e->degree=3;
        e->quantized=true;
        e->regroup(0);
    });
}
int gs_transport(Engine *e, int m, const float *views, const float *lens) {
    return protect([&] {
        require(e->online && m>=0 && m<=4096 && views && lens, "Invalid transport");
        auto table = e->buffer((m+1)*32*sizeof(float));
        memcpy(table.contents,views,table.length);
        uint32_t shape[2]={uint32_t(e->n),uint32_t(m)};
        auto c=e->command();
        auto pass=e->kernel(c,e->transport,{e->G,table});
        [pass setBytes:shape length:sizeof(shape) atIndex:2];
        [pass setBytes:lens length:5*sizeof(float) atIndex:3];
        e->dispatch(pass,MTLSizeMake(divUp(shape[0],128),1,1),128);
        e->finish(c);
        e->measure();
    });
}
int gs_project_live(Engine *e, float strength) {
    return protect([&] {
        require(e->online && strength>=0 && strength<=1,"Invalid live projection");
        uint32_t n=uint32_t(e->n);
        auto c=e->command();
        auto pass=e->kernel(c,e->regularize,{e->G,e->exponents});
        [pass setBytes:&n length:sizeof(n) atIndex:2];
        [pass setBytes:&strength length:sizeof(strength) atIndex:3];
        e->dispatch(pass,MTLSizeMake(divUp(n,128),1,1),128);
        e->finish(c);
    });
}
int gs_coverage(Engine *e, const int *shape, const float *lens, const float *xyz,
                const float *pose, const uint8_t *img, const uint8_t *pred, float *out) {
    return protect([&] {
        require(e->online && shape && lens && xyz && pose && img && pred && out, "Invalid coverage");
        int w=shape[0],h=shape[1],n=shape[2];
        require(w>0 && w<=16384 && h>0 && h<=16384 && n>=3 && n<=65536 && shape[3]>=0 &&
                shape[3]<4096 && lens[0]>0 && lens[1]>0, "Invalid coverage dimensions");
        auto copy=[&](const void *data,size_t bytes) -> Buffer {
            auto b=e->buffer(bytes);
            memcpy(b.contents,data,bytes);
            return b;
        };
        uint32_t cells=divUp(w,10)*divUp(h,10);
        auto result=e->buffer(cells*15*sizeof(float));
        auto c=e->command();
        e->zero(c,result);
        auto a=e->kernel(c,e->coverage,{copy(xyz,12*n),copy(pose,48),copy(img,3*w*h),
                                        copy(pred,3*w*h),result});
        [a setBytes:shape length:16 atIndex:5];
        [a setBytes:lens length:8 atIndex:6];
        e->dispatch(a,MTLSizeMake(divUp(cells,128),1,1),128);
        e->measure();
        e->finish(c);
        memcpy(out,result.contents,result.length);
    });
}
int gs_score(Engine *e, uint32_t slot, float *out) {
    return protect([&] { e->score(slot, out); });
}
int gs_cells(Engine *e, uint32_t slot, float *out) {
    return protect([&] {
        require(out && slot<e->lastBatch && e->lastW==1280 && e->lastH==720, "Invalid phone score target");
        e->space(e->partial,192*sizeof(float));
        auto c=e->command();
        auto a=e->kernel(c,e->cells,{e->image,e->target,e->partial});
        [a setBytes:&slot length:sizeof(slot) atIndex:3];
        e->dispatch(a,MTLSizeMake(192,1,1),256);
        e->finish(c);
        memcpy(out,e->partial.contents,192*sizeof(float));
    });
}
int gs_constrain(Engine *e, const uint32_t *shape, const float *values, const float *poses,
                 const float *depth, uint32_t *result) {
    return protect([&] {
        require(e->training && shape && values && poses && depth && result && shape[0] == e->n,
                "Invalid constraint arguments");
        size_t m = shape[1], w = shape[2], h = shape[3];
        bool live = values[3]!=0;
        require((!live || e->online) && m >= (live ? 3 : 4) && m <= 64 && w && w <= 16384 && h && h <= 16384,
                "Invalid depth grid dimensions");
        Buffer views = e->buffer(12 * m * sizeof(float));
        Buffer grid = e->buffer(m * divUp(w, 32) * divUp(h, 32) * sizeof(float));
        Buffer counts = e->buffer(3 * sizeof(uint32_t));
        memcpy(views.contents, poses, views.length);
        memcpy(grid.contents, depth, grid.length);
        memset(counts.contents, 0, counts.length);
        auto c = e->command();
        auto a = e->kernel(c, live ? e->votes : e->bounds, {e->G, views, grid, counts});
        [a setBytes:shape length:16 atIndex:4];
        [a setBytes:values length:16 atIndex:5];
        e->dispatch(a, MTLSizeMake(divUp(e->n, 128), 1, 1), 128);
        e->measure();
        e->finish(c);
        memcpy(result, counts.contents, counts.length);
    });
}
void gs_metrics(Engine *e, uint64_t *out) {
    out[0] = e->n;
    out[1] = e->peak;
    out[2] = e->maxPairs;
}
void *gs_address(Engine *e, int which) {
    if (e->pending && protect([&] { e->drain(); })) return nullptr;
    switch (which) {
    case 0:
        return e->G.contents;
    case 1:
        return e->M.contents;
    case 2:
        return e->S.contents;
    case 3:
        return e->P.length >= e->n * sizeof(Probe) ? e->P.contents : nullptr;
    case 4:
        return e->dl.contents;
    case 5:
        if (e->packed && protect([&] { e->materializeGradients(); })) return nullptr;
        return e->gradients.contents;
    case 6:
        return e->pgND.contents;
    case 7:
        return e->pgDepth.contents;
    case 8:
        return e->pgGrad.contents;
    case 9:
        return e->pgAdj.contents;
    case 10:
        return e->pgMoments.contents;
    case 11:
        return e->pgGZ.contents;
    default:
        return nullptr;
    }
}
}
