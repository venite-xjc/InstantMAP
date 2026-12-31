// Host control for the infrequent density events in training/densification.
// Read the shared statistics only at an event, build a stable Morton order,
// then copy the selected rows directly between Metal shared buffers.
struct Birth {
    uint32_t id;
    bool fresh;
    uint8_t section; // CUDA slot order: original rows, appended clones, grid children.
    float xyz[3], logs[3], raw;
};
static float logistic(float x) { return 1.f / (1.f + std::exp(-x)); }
static float logit(float x) { return std::log(x / (1.f - x)); }
template <class Gaussian>
static Birth child(const Gaussian &g, uint32_t i, float x, float y, float z) {
    const float *q = g.quat;
    float w = q[0], a = q[1], b = q[2], c = q[3];
    float r = 2.f / std::max(1.e-20f, w * w + a * a + b * b + c * c);
    Birth t{i,
            true,
            2,
            {g.pos[0] + x + r * (-(b * b + c * c) * x + (a * b - w * c) * y + (a * c + w * b) * z),
             g.pos[1] + y + r * ((a * b + w * c) * x - (a * a + c * c) * y + (b * c - w * a) * z),
             g.pos[2] + z + r * ((a * c - w * b) * x + (b * c + w * a) * y - (a * a + b * b) * z)},
            {g.logs[0], g.logs[1], g.logs[2]},
            g.pos[3]};
    return t;
}
static uint64_t spread(uint64_t v) {
    v = (v | (v << 32)) & 0x1f00000000ffffull;
    v = (v | (v << 16)) & 0x1f0000ff0000ffull;
    v = (v | (v << 8)) & 0x100f00f00f00f00full;
    v = (v | (v << 4)) & 0x10c30c30c30c30c3ull;
    return (v | (v << 2)) & 0x1249249249249249ull;
}
static uint32_t probeBits(const Probe &q) {
    // CUDA probeKeepBits<8> sums cells by lane, then exchanges at offsets 4, 2, 1.
    float sum[8] = {}, average[27] = {};
    int cells = 0;
    uint32_t bits = 0;
    for (int i = 0; i < 27; i++) {
        uint32_t n = q.counts[i] & 65535, h = q.counts[i] >> 16;
        if (n) {
            float inv = 1.f / n;
            average[i] = q.loss[i] * inv;
            sum[i & 7] += average[i];
            if (float(h) * inv > .6f) bits |= 1u << i;
            cells++;
        }
    }
    if (!bits) return 0;
    for (int stride = 4; stride; stride >>= 1)
        for (int lane = 0; lane < stride; lane++) sum[lane] += sum[lane + stride];
    float mean = sum[0] * (1.f / cells);
    if (!(mean > 1.e-12f)) return bits;
    float invMean = 1.f / mean;
    for (int i = 0; i < 27; i++)
        if (!(average[i] * invMean >= .7f)) bits &= ~(1u << i);
    return bits;
}
static int cell(int i, int count) { return i < count / 2 ? 0 : i < (count + 1) / 2 ? 1 : 2; }
template <class Gaussian, class Moment>
static void remap(Engine &e, const std::vector<Birth> &rows, uint32_t step, bool structure) {
    if (e.pgAdam && step >= 600) e.releasePlaneScratch();
    size_t n = rows.size();
    require(n > 0 && n <= 4000000, "Unsupported Gaussian count after densification");
    auto oldG = static_cast<const Gaussian *>(e.G.contents);
    auto oldM = static_cast<const Moment *>(e.M.contents);
    auto oldS = static_cast<const Stats *>(e.S.contents);
    auto oldP = static_cast<const Probe *>(e.P.contents);
    std::array<float, 3> lo{}, hi{};
    std::copy_n(rows[0].xyz, 3, lo.begin());
    hi = lo;
    for (const auto &row : rows)
        for (int j = 0; j < 3; j++) {
            float t = row.xyz[j];
            require(std::isfinite(t), "Nonfinite Gaussian center");
            lo[j] = std::min(lo[j], t);
            hi[j] = std::max(hi[j], t);
        }
    std::vector<std::pair<uint64_t, uint32_t>> order(n);
    // The two stable CUDA radix passes preserve slot order for equal Morton
    // codes. Our rows are interleaved by parent, so sort ties by section first.
    // The 4M row limit above leaves the top two index bits free.
    constexpr uint32_t sectionShift = 30, rowMask = (1u << sectionShift) - 1;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t code = 0;
        for (int j = 0; j < 3; j++) {
            float x = (rows[i].xyz[j] - lo[j]) * (2097151.f / std::max(1.e-12f, hi[j] - lo[j]));
            code |= spread(uint32_t(std::clamp(x, 0.f, 2097151.f))) << j;
        }
        order[i] = {code, (uint32_t(rows[i].section) << sectionShift) | i};
    }
    std::sort(order.begin(), order.end());
    Buffer G = e.buffer(n * sizeof(Gaussian)), M = e.buffer(n * sizeof(Moment)),
           S = e.buffer(n * sizeof(Stats));
    const bool retainProbes=e.online || step<600;
    Buffer P = e.buffer(retainProbes ? n * sizeof(Probe) : sizeof(Probe));
    e.measure();
    auto g = static_cast<Gaussian *>(G.contents);
    auto m = static_cast<Moment *>(M.contents);
    auto s = static_cast<Stats *>(S.contents);
    auto p = static_cast<Probe *>(P.contents);
    auto row = rows.data();
    auto sorted = order.data();
    dispatch_apply((n + 1023) / 1024, DISPATCH_APPLY_AUTO, ^(size_t block) {
      for (size_t i = block * 1024; i < std::min(n, block * 1024 + 1024); i++) {
          const Birth &t = row[sorted[i].second & rowMask];
          auto j = t.id;
          g[i] = oldG[j];
          for (int a = 0; a < 3; a++) {
              g[i].pos[a] = t.xyz[a];
              g[i].logs[a] = t.logs[a];
          }
          g[i].pos[3] = structure ? std::min(t.raw, 1.38629436112f) : t.raw;
          if (structure || t.fresh) {
              m[i] = Moment{};
              s[i] = Stats{};
              s[i].start = step;
              if (retainProbes) p[i] = Probe{};
          } else {
              m[i] = oldM[j];
              s[i] = oldS[j];
              s[i].grad = 0;
              s[i].absGrad = 0;
              s[i].count = 0;
              if (retainProbes) p[i] = oldP[j];
          }
      }
    });
    e.G = G;
    e.M = M;
    e.S = S;
    e.P = P;
    e.n = n;
    e.regroup(step);
}
template <class Gaussian, class Moment>
static void density(Engine &e, uint32_t step, float extent, uint32_t *counts) {
    require(e.training && step >= 1 && step <= 1000 && counts, "Invalid density event");
    auto g = static_cast<Gaussian *>(e.G.contents);
    auto m = static_cast<Moment *>(e.M.contents);
    auto stats = static_cast<Stats *>(e.S.contents);
    auto probe = static_cast<Probe *>(e.P.contents);
    uint32_t n = uint32_t(e.n);
    if (step == 1000) {
        require(!e.online,"No EMA in online mode");
        if (e.pgAdam) e.releasePlaneScratch();
        const float weight = float(std::pow(double(.98f), 249));
        for (uint32_t i = 0; i < n; i++) {
            for (int j = 0; j < 3; j++)
                g[i].logs[j] = std::fma(weight, m[i].ema[j], g[i].logs[j]);
            g[i].pos[3] = std::fma(weight, m[i].ema[3], g[i].pos[3]);
        }
        return;
    }
    if (!e.online && (step == 250 || step == 450 || step == 650)) {
        for (uint32_t i = 0; i < n; i++) {
            g[i].pos[3] = logit(.9f * logistic(g[i].pos[3]));
            stats[i].start = step;
        }
        memset(m, 0, sizeof(Moment) * n);
        return;
    }
    bool structure = e.online ? step % 256 == 0 : step == 200 || step == 400 || step == 600;
    bool axis = !structure && (e.online ? (step % 64 == 0 && step < 960)
                                         : (step % 40 == 0 && step >= 80 && step <= 680));
    bool gate = e.online ? step == 160 || step == 416 || step == 672 || step == 928
                         : step == 500 || step == 750;
    const float minOpacity = e.online ? .025f : .05f;
    require(axis || structure || gate, "Unexpected density event");
    if (e.online || step <= 600) require(e.P.length >= n * sizeof(Probe), "Probe cache already released");
    std::vector<Birth> rows;
    rows.reserve(n * 2);
    std::vector<std::pair<float, uint32_t>> eligible;
    std::vector<uint8_t> prune(n);
    uint32_t parents = 0, births = 0, clones = 0;
    for (uint32_t i = 0; i < n; i++) {
        auto &a = stats[i];
        auto &x = g[i];
        float grad = a.count ? a.grad / a.count : 0, ab = a.count ? a.absGrad / a.count : 0;
        float op = logistic(x.pos[3]);
        require(std::isfinite(op) && std::isfinite(grad) && std::isfinite(ab),
                "Nonfinite density statistics");
        auto copy = [&](bool fresh) {
            rows.push_back(
                {i, fresh, uint8_t(fresh), {x.pos[0], x.pos[1], x.pos[2]}, {x.logs[0], x.logs[1], x.logs[2]}, x.pos[3]});
        };
        if (axis) {
            float w = 1 - std::clamp((grad + 1.e-8f) / (ab + 1.e-8f), 0.f, 1.f);
            float w2 = w * w, w4 = w2 * w2, w8 = w4 * w4;
            if (ab * (.8f + 25 * ((w8 * w4) * (w2 * w))) >= .00075f) {
                parents++;
                if (op * .8f < .005f) continue;
                int j = int(std::max_element(x.logs, x.logs + 3) - x.logs);
                float d[3] = {};
                d[j] = std::exp(x.logs[j]);
                for (float side : {1.f, -1.f}) {
                    auto b = child(x, i, d[0] * side, d[1] * side, d[2] * side);
                    b.section = side < 0.f; // + stays in place, - is appended.
                    for (int a = 0; a < 3; a++)
                        b.logs[a] += a == j ? std::log(.55f) : .5f * std::log(1 - .45f * .45f);
                    b.raw = logit(op * .8f);
                    rows.push_back(b);
                }
                births += 2;
            } else if (op >= .005f)
                copy(false);
            continue;
        }
        if (!structure) {
            if (op >= minOpacity) copy(false);
            continue;
        }
        bool high = a.seen && float(a.high) / a.seen > .8f && grad >= 1.e-5f;
        bool big = std::exp(*std::max_element(x.logs, x.logs + 3)) > .001f * extent;
        bool clone = a.seen && !big && (high || grad >= .0002f);
        bool split = a.seen && big && (high || ab >= .0002f);
        bool skip = (a.seen && float(a.low) / a.seen > .8f) || !a.ever;
        if (op < minOpacity) continue;
        if (!skip && !high && !clone && !split && m[i].r[3] > 0) {
            float root = m[i].r[3];
            float v = root * root / (1 - std::pow(e.online ? .998f : .9985f,
                float(std::max(1, int(step) - int(a.start)))));
            eligible.emplace_back(v / std::max((1 - op) * (1 - op), 1.e-6f), i);
        }
        if (clone) {
            copy(true);
            clones++;
        }
        bool made = false;
        if (split) {
            uint32_t bits = probeBits(probe[i]);
            if (bits) {
                int l[3];
                for (int a1 = 0; a1 < 3; a1++)
                    l[a1] = int(std::max(1u, a.k[a1]));
                require(int64_t(l[0]) * l[1] * l[2] < 4000000, "Split lattice exceeds workspace");
                for (int j = 0; j < l[0]; j++)
                    for (int k = 0; k < l[1]; k++)
                        for (int t = 0; t < l[2]; t++) {
                            int bit = 9 * cell(j, l[0]) + 3 * cell(k, l[1]) + cell(t, l[2]);
                            if (!(bits & (1u << bit))) continue;
                            float v[3] = {float(j), float(k), float(t)};
                            for (int r = 0; r < 3; r++)
                                v[r] =
                                    3.46410161514f * (v[r] - (l[r] - 1) * .5f) * std::exp(x.logs[r]) / l[r];
                            auto b = child(x, i, v[0], v[1], v[2]);
                            for (int r = 0; r < 3; r++)
                                b.logs[r] -= std::log(float(l[r]));
                            require(rows.size() < 4000000, "Exceeded Gaussian allocation limit");
                            rows.push_back(b);
                            made = true;
                            births++;
                        }
            }
        }
        if (made)
            parents++;
        else if (!skip)
            copy(false);
    }
    uint32_t removed = std::min(uint32_t(eligible.size()), e.online ? uint32_t(n*.08) : n / 4);
    if (removed) {
        std::sort(eligible.begin(), eligible.end());
        for (uint32_t i = 0; i < removed; i++)
            prune[eligible[i].second] = 1;
        rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const Birth &t) { return prune[t.id] != 0; }),
                   rows.end());
    }
    counts[0] = parents;
    counts[1] = births;
    counts[2] = clones;
    counts[3] = removed;
    remap<Gaussian, Moment>(e, rows, step, structure);
}
extern "C" int gs_event(Engine *e, int step, float extent, uint32_t *counts) {
    return protect([&] {
        if (e->packed) density<PackedGaussian, PackedMoment>(*e, step, extent, counts);
        else density<Gaussian, Moment>(*e, step, extent, counts);
    });
}
