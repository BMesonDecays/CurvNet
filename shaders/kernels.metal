// kernels.metal — curvature-aware product-manifold layers for Apple Metal.
//
// Params.h is textually prepended to this source by MetalContext at run time.
#include <metal_stdlib>
using namespace metal;

constant uint TGSIZE = 256;

// Threadgroup sum reduction over TGSIZE lanes. `scratch` must be TGSIZE floats
// and must not be reused until every lane has left the function.
inline float tgSum(threadgroup float* scratch, uint tid, float v) {
    scratch[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = TGSIZE / 2; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] += scratch[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return scratch[0];
}

// ---------------------------------------------------------------------------
// Elementwise utilities
// ---------------------------------------------------------------------------

kernel void fill(device float* a [[buffer(0)]],
                 constant EltP& p [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    if (i < p.n) a[i] = p.a;
}

// ---------------------------------------------------------------------------
// Dense layer over a row-range of a shared weight matrix
// ---------------------------------------------------------------------------

kernel void linear_fwd(device const float* X    [[buffer(0)]],
                       device const float* W    [[buffer(1)]],
                       device const float* bias [[buffer(2)]],
                       device float*       Y    [[buffer(3)]],
                       constant LinP&      p    [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const uint o = gid.x, b = gid.y;
    if (o >= p.Out || b >= p.B) return;

    device const float* xr = X + b * p.ldX;
    device const float* wr = W + (p.offW + o) * p.In;
    float acc = 0.0f;
    for (uint i = 0; i < p.In; ++i) acc += xr[i] * wr[i];
    if (p.useBias != 0u) acc += bias[p.offY + o];

    const uint idx = b * p.ldY + p.offY + o;
    Y[idx] = (p.accumulate != 0u) ? (Y[idx] + acc) : acc;
}

// dX[b,i] = sum_o dY[b, offY+o] * W[(offW+o), i]
kernel void linear_bwd_dx(device const float* dY [[buffer(0)]],
                          device const float* W  [[buffer(1)]],
                          device float*       dX [[buffer(2)]],
                          constant LinP&      p  [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, b = gid.y;
    if (i >= p.In || b >= p.B) return;

    float acc = 0.0f;
    for (uint o = 0; o < p.Out; ++o)
        acc += dY[b * p.ldY + p.offY + o] * W[(p.offW + o) * p.In + i];

    const uint idx = b * p.ldX + i;
    dX[idx] = (p.accumulate != 0u) ? (dX[idx] + acc) : acc;
}

// dW[(offW+o), i] = sum_b dY[b, offY+o] * X[b, i]   (one threadgroup per (i,o))
kernel void linear_bwd_dw(device const float* dY [[buffer(0)]],
                          device const float* X  [[buffer(1)]],
                          device float*       dW [[buffer(2)]],
                          constant LinP&      p  [[buffer(3)]],
                          uint2 gpos [[threadgroup_position_in_grid]],
                          uint2 tpos [[thread_position_in_threadgroup]]) {
    threadgroup float scratch[TGSIZE];
    const uint i = gpos.x, o = gpos.y;
    const uint tid = tpos.x;

    float acc = 0.0f;
    for (uint b = tid; b < p.B; b += TGSIZE)
        acc += dY[b * p.ldY + p.offY + o] * X[b * p.ldX + i];

    const float s = tgSum(scratch, tid, acc);
    if (tid == 0) {
        const uint idx = (p.offW + o) * p.In + i;
        dW[idx] = (p.accumulate != 0u) ? (dW[idx] + s) : s;
    }
}

// db[offY+o] = sum_b dY[b, offY+o]
kernel void bias_bwd(device const float* dY [[buffer(0)]],
                     device float*       db [[buffer(1)]],
                     constant LinP&      p  [[buffer(2)]],
                     uint gpos [[threadgroup_position_in_grid]],
                     uint tid  [[thread_position_in_threadgroup]]) {
    threadgroup float scratch[TGSIZE];
    const uint o = gpos;
    float acc = 0.0f;
    for (uint b = tid; b < p.B; b += TGSIZE)
        acc += dY[b * p.ldY + p.offY + o];
    const float s = tgSum(scratch, tid, acc);
    if (tid == 0) {
        const uint idx = p.offY + o;
        db[idx] = (p.accumulate != 0u) ? (db[idx] + s) : s;
    }
}

// ---------------------------------------------------------------------------
// Batch normalisation
// ---------------------------------------------------------------------------

kernel void bn_stats(device const float* Z     [[buffer(0)]],
                     device float*       mean  [[buffer(1)]],
                     device float*       var   [[buffer(2)]],
                     device float*       rmean [[buffer(3)]],
                     device float*       rvar  [[buffer(4)]],
                     constant BNP&       p     [[buffer(5)]],
                     uint gpos [[threadgroup_position_in_grid]],
                     uint tid  [[thread_position_in_threadgroup]]) {
    threadgroup float sa[TGSIZE];
    threadgroup float sb[TGSIZE];
    const uint c = p.off + gpos;

    float s1 = 0.0f, s2 = 0.0f;
    for (uint b = tid; b < p.B; b += TGSIZE) {
        const float x = Z[b * p.ld + c];
        s1 += x; s2 += x * x;
    }
    const float S1 = tgSum(sa, tid, s1);
    const float S2 = tgSum(sb, tid, s2);

    if (tid == 0) {
        const float invB = 1.0f / float(p.B);
        const float m = S1 * invB;
        const float v = max(S2 * invB - m * m, 0.0f);
        mean[c] = m; var[c] = v;
        rmean[c] = (1.0f - p.momentum) * rmean[c] + p.momentum * m;
        rvar[c]  = (1.0f - p.momentum) * rvar[c]  + p.momentum * v;
    }
}

kernel void bn_apply(device const float* Z     [[buffer(0)]],
                     device float*       Y     [[buffer(1)]],
                     device const float* mean  [[buffer(2)]],
                     device const float* var   [[buffer(3)]],
                     device const float* gamma [[buffer(4)]],
                     device const float* beta  [[buffer(5)]],
                     constant BNP&       p     [[buffer(6)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, b = gid.y;
    if (j >= p.dim || b >= p.B) return;
    const uint c   = p.off + j;
    const uint idx = b * p.ld + c;
    const float xh = (Z[idx] - mean[c]) * rsqrt(var[c] + p.eps);
    Y[idx] = gamma[c] * xh + beta[c];
}

// dgamma[c] = sum_b dY*xhat ; dbeta[c] = sum_b dY
kernel void bn_bwd_stats(device const float* dY     [[buffer(0)]],
                         device const float* Z      [[buffer(1)]],
                         device const float* mean   [[buffer(2)]],
                         device const float* var    [[buffer(3)]],
                         device float*       dgamma [[buffer(4)]],
                         device float*       dbeta  [[buffer(5)]],
                         constant BNP&       p      [[buffer(6)]],
                         uint gpos [[threadgroup_position_in_grid]],
                         uint tid  [[thread_position_in_threadgroup]]) {
    threadgroup float sa[TGSIZE];
    threadgroup float sb[TGSIZE];
    const uint c = p.off + gpos;
    const float inv = rsqrt(var[c] + p.eps);
    const float mu  = mean[c];

    float g1 = 0.0f, g2 = 0.0f;
    for (uint b = tid; b < p.B; b += TGSIZE) {
        const uint idx = b * p.ld + c;
        const float d  = dY[idx];
        g1 += d;
        g2 += d * (Z[idx] - mu) * inv;
    }
    const float B1 = tgSum(sa, tid, g1);
    const float G1 = tgSum(sb, tid, g2);
    if (tid == 0) { dbeta[c] = B1; dgamma[c] = G1; }
}

// dZ = gamma/sqrt(var+eps) * ( dY - dbeta/B - xhat*dgamma/B )
kernel void bn_bwd_apply(device const float* dY     [[buffer(0)]],
                         device const float* Z      [[buffer(1)]],
                         device const float* mean   [[buffer(2)]],
                         device const float* var    [[buffer(3)]],
                         device const float* gamma  [[buffer(4)]],
                         device const float* dgamma [[buffer(5)]],
                         device const float* dbeta  [[buffer(6)]],
                         device float*       dZ     [[buffer(7)]],
                         constant BNP&       p      [[buffer(8)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, b = gid.y;
    if (j >= p.dim || b >= p.B) return;
    const uint c    = p.off + j;
    const uint idx  = b * p.ld + c;
    const float inv = rsqrt(var[c] + p.eps);
    const float xh  = (Z[idx] - mean[c]) * inv;
    const float invB = 1.0f / float(p.B);
    dZ[idx] = gamma[c] * inv * (dY[idx] - dbeta[c] * invB - xh * dgamma[c] * invB);
}

// ---------------------------------------------------------------------------
// Manifold projections
//
//   hyperbolic : P(z) = tanh(2|z|/s) * s * z/|z|,  s = 1/sqrt(|kappa|) - eps
//   spherical  : P(z) = z / |z|
// ---------------------------------------------------------------------------

kernel void hyp_fwd(device const float* Zin  [[buffer(0)]],
                    device float*       A    [[buffer(1)]],
                    device float*       rout [[buffer(2)]],
                    constant ProjP&     p    [[buffer(3)]],
                    uint b [[thread_position_in_grid]]) {
    if (b >= p.B) return;
    device const float* z = Zin + b * p.ld + p.off;
    device float*       a = A   + b * p.ld + p.off;

    float r2 = 0.0f;
    for (uint i = 0; i < p.dim; ++i) r2 += z[i] * z[i];
    const float r = sqrt(r2);
    rout[b] = r;

    // phi(r) = s*tanh(2r/s)/r, continuous at r -> 0 with limit 2.
    const float phi = (r > 1e-12f) ? (precise::tanh(2.0f * r / p.maxNorm) * p.maxNorm / r) : 2.0f;
    for (uint i = 0; i < p.dim; ++i) a[i] = phi * z[i];
}

kernel void hyp_bwd(device const float* dA  [[buffer(0)]],
                    device const float* Zin [[buffer(1)]],
                    device const float* rin [[buffer(2)]],
                    device float*       dZ  [[buffer(3)]],
                    constant ProjP&     p   [[buffer(4)]],
                    uint b [[thread_position_in_grid]]) {
    if (b >= p.B) return;
    device const float* g = dA  + b * p.ld + p.off;
    device const float* z = Zin + b * p.ld + p.off;
    device float*       o = dZ  + b * p.ld + p.off;

    const float r = rin[b];
    if (r <= 1e-12f) {
        for (uint i = 0; i < p.dim; ++i) o[i] = 2.0f * g[i];
        return;
    }
    const float u     = 2.0f * r / p.maxNorm;
    const float th    = precise::tanh(u);
    const float sech2 = 1.0f - th * th;
    const float phi   = th * p.maxNorm / r;
    // phi'(r) = [2r*sech^2(2r/s) - s*tanh(2r/s)] / r^2
    const float phip  = (2.0f * r * sech2 - p.maxNorm * th) / (r * r);

    float gz = 0.0f;
    for (uint i = 0; i < p.dim; ++i) gz += g[i] * z[i];
    const float k = phip * gz / r;

    for (uint i = 0; i < p.dim; ++i) o[i] = phi * g[i] + k * z[i];
}

kernel void sph_fwd(device const float* Zin  [[buffer(0)]],
                    device float*       A    [[buffer(1)]],
                    device float*       rout [[buffer(2)]],
                    constant ProjP&     p    [[buffer(3)]],
                    uint b [[thread_position_in_grid]]) {
    if (b >= p.B) return;
    device const float* z = Zin + b * p.ld + p.off;
    device float*       a = A   + b * p.ld + p.off;

    float r2 = 0.0f;
    for (uint i = 0; i < p.dim; ++i) r2 += z[i] * z[i];
    const float r = max(sqrt(r2), p.eps);
    rout[b] = r;
    const float inv = 1.0f / r;
    for (uint i = 0; i < p.dim; ++i) a[i] = z[i] * inv;
}

kernel void sph_bwd(device const float* dA  [[buffer(0)]],
                    device const float* Zin [[buffer(1)]],
                    device const float* rin [[buffer(2)]],
                    device float*       dZ  [[buffer(3)]],
                    constant ProjP&     p   [[buffer(4)]],
                    uint b [[thread_position_in_grid]]) {
    if (b >= p.B) return;
    device const float* g = dA  + b * p.ld + p.off;
    device const float* z = Zin + b * p.ld + p.off;
    device float*       o = dZ  + b * p.ld + p.off;

    const float r  = rin[b];
    const float ir = 1.0f / r;
    float gz = 0.0f;
    for (uint i = 0; i < p.dim; ++i) gz += g[i] * z[i];
    const float k = gz * ir * ir * ir;
    for (uint i = 0; i < p.dim; ++i) o[i] = g[i] * ir - k * z[i];
}

// ---------------------------------------------------------------------------
// ReLU / dropout (Euclidean block only — see README on geometric consistency)
// ---------------------------------------------------------------------------

kernel void relu_fwd(device const float* Z [[buffer(0)]],
                     device float*       A [[buffer(1)]],
                     constant ProjP&     p [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, b = gid.y;
    if (j >= p.dim || b >= p.B) return;
    const uint idx = b * p.ld + p.off + j;
    A[idx] = max(Z[idx], 0.0f);
}

kernel void relu_bwd(device const float* dA [[buffer(0)]],
                     device const float* Z  [[buffer(1)]],
                     device float*       dZ [[buffer(2)]],
                     constant ProjP&     p  [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, b = gid.y;
    if (j >= p.dim || b >= p.B) return;
    const uint idx = b * p.ld + p.off + j;
    dZ[idx] = (Z[idx] > 0.0f) ? dA[idx] : 0.0f;
}

inline float hashUnit(uint x, uint seed) {
    uint h = x * 747796405u + seed * 2891336453u;
    h ^= h >> 15; h *= 2246822519u;
    h ^= h >> 13; h *= 3266489917u;
    h ^= h >> 16;
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

kernel void dropout_fwd(device float*   A    [[buffer(0)]],
                        device float*   mask [[buffer(1)]],
                        constant DropP& p    [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, b = gid.y;
    if (j >= p.dim || b >= p.B) return;
    const uint idx = b * p.ld + p.off + j;
    const float m  = (hashUnit(b * p.dim + j, p.seed) >= p.p) ? p.scale : 0.0f;
    mask[b * p.dim + j] = m;
    A[idx] *= m;
}

kernel void dropout_bwd(device float*         dA   [[buffer(0)]],
                        device const float*   mask [[buffer(1)]],
                        constant DropP&       p    [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, b = gid.y;
    if (j >= p.dim || b >= p.B) return;
    dA[b * p.ld + p.off + j] *= mask[b * p.dim + j];
}

// ---------------------------------------------------------------------------
// Physics-inspired attention enhancement
//   Z[b,j] += tanh(T[b,j]) * lambda * scale(block j) * qenh[b]
// ---------------------------------------------------------------------------

kernel void enh_fwd(device float*       Z    [[buffer(0)]],
                    device float*       T    [[buffer(1)]],   // in: W_e x, out: tanh(W_e x)
                    device const float* qenh [[buffer(2)]],
                    constant EnhP&      p    [[buffer(3)]],
                    uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, b = gid.y;
    if (j >= p.ld || b >= p.B) return;
    const uint idx = b * p.ld + j;
    const float t  = precise::tanh(T[idx]);
    T[idx] = t;

    float sc = 0.0f;
    if      (j >= p.offH && j < p.offH + p.dimH) sc = p.scaleH;
    else if (j >= p.offS && j < p.offS + p.dimS) sc = p.scaleS;
    if (sc != 0.0f) Z[idx] += t * p.lam * sc * qenh[b];
}

// dT   = dZ * lambda*scale*qenh * (1 - t^2)
// dq[b] = sum_j dZ[b,j] * t[b,j] * lambda * scale
kernel void enh_bwd(device const float* dZ   [[buffer(0)]],
                    device const float* T    [[buffer(1)]],   // tanh values from the forward pass
                    device const float* qenh [[buffer(2)]],
                    device float*       dT   [[buffer(3)]],
                    device float*       dq   [[buffer(4)]],
                    constant EnhP&      p    [[buffer(5)]],
                    uint b [[thread_position_in_grid]]) {
    if (b >= p.B) return;
    const float q = qenh[b];
    float acc = 0.0f;
    for (uint j = 0; j < p.ld; ++j) {
        const uint idx = b * p.ld + j;
        float sc = 0.0f;
        if      (j >= p.offH && j < p.offH + p.dimH) sc = p.scaleH;
        else if (j >= p.offS && j < p.offS + p.dimS) sc = p.scaleS;
        if (sc == 0.0f) { dT[idx] = 0.0f; continue; }
        const float t = T[idx];
        const float c = p.lam * sc;
        dT[idx] = dZ[idx] * c * q * (1.0f - t * t);
        acc    += dZ[idx] * t * c;
    }
    dq[b] = acc;
}

// ---------------------------------------------------------------------------
// Loss and optimiser
// ---------------------------------------------------------------------------

kernel void bce_logits(device const float* logit [[buffer(0)]],
                       device const float* y     [[buffer(1)]],
                       device float*       dlog  [[buffer(2)]],
                       device float*       loss  [[buffer(3)]],
                       constant LossP&     p     [[buffer(4)]],
                       uint b [[thread_position_in_grid]]) {
    if (b >= p.B) return;
    const float z = logit[b];
    const float t = y[b];
    const float w = (t > 0.5f) ? p.wPos : p.wNeg;

    // Numerically stable: max(z,0) - z*t + log(1 + exp(-|z|))
    loss[b] = w * (max(z, 0.0f) - z * t + log(1.0f + exp(-fabs(z))));
    const float s = 1.0f / (1.0f + exp(-z));
    dlog[b] = w * (s - t) * p.norm;
}

kernel void sigmoid_out(device const float* logit [[buffer(0)]],
                        device float*       prob  [[buffer(1)]],
                        constant EltP&      p     [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    prob[i] = 1.0f / (1.0f + exp(-logit[i]));
}

kernel void adamw(device float*       prm [[buffer(0)]],
                  device const float* grd [[buffer(1)]],
                  device float*       m   [[buffer(2)]],
                  device float*       v   [[buffer(3)]],
                  constant AdamP&     p   [[buffer(4)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float g  = grd[i] * p.gscale;
    const float mm = p.b1 * m[i] + (1.0f - p.b1) * g;
    const float vv = p.b2 * v[i] + (1.0f - p.b2) * g * g;
    m[i] = mm; v[i] = vv;
    const float mh = mm / p.bc1;
    const float vh = vv / p.bc2;
    prm[i] -= p.lr * (mh / (sqrt(vh) + p.eps) + p.wd * prm[i]);
}

// ---------------------------------------------------------------------------
// Histogram-based gradient-boosted decision trees
//
// Features are pre-binned to uint8 quantile bins, so the whole boosting loop is
// histogram arithmetic and never re-sorts the data.
// ---------------------------------------------------------------------------

// Logistic gradient and hessian, with the same class weights the network uses.
kernel void bdt_grad(device const float* F      [[buffer(0)]],
                     device const float* y      [[buffer(1)]],
                     device float*       g      [[buffer(2)]],
                     device float*       h      [[buffer(3)]],
                     constant LossP&     p      [[buffer(4)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= p.B) return;
    const float t = y[i];
    const float w = (t > 0.5f) ? p.wPos : p.wNeg;
    const float s = 1.0f / (1.0f + exp(-F[i]));
    g[i] = w * (s - t);
    h[i] = w * s * (1.0f - s);
}

// Per-(node, feature, bin) sums of gradient, hessian and count.
// Layout: ((node * D + f) * nBins + bin).
kernel void bdt_hist(device const uchar* X    [[buffer(0)]],
                     device const float* g    [[buffer(1)]],
                     device const float* h    [[buffer(2)]],
                     device const int*   node [[buffer(3)]],
                     device atomic_float* hg  [[buffer(4)]],
                     device atomic_float* hh  [[buffer(5)]],
                     device atomic_float* hc  [[buffer(6)]],
                     constant TreeP&     p    [[buffer(7)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint f = gid.x, i = gid.y;
    if (f >= p.D || i >= p.N) return;
    const int n = node[i];
    if (n < 0) return;

    const uint bin = uint(X[i * p.D + f]);
    const uint idx = ((uint(n) * p.D + f) * p.nBins) + bin;
    atomic_fetch_add_explicit(&hg[idx], g[i], memory_order_relaxed);
    atomic_fetch_add_explicit(&hh[idx], h[i], memory_order_relaxed);
    atomic_fetch_add_explicit(&hc[idx], 1.0f, memory_order_relaxed);
}

// Send every active event to its child: left if the split feature's bin is at or
// below the threshold. feat < 0 marks a node that could not be split, in which
// case everything goes left and the right child stays empty.
kernel void bdt_partition(device const uchar* X    [[buffer(0)]],
                          device int*         node [[buffer(1)]],
                          device const int*   feat [[buffer(2)]],
                          device const int*   thr  [[buffer(3)]],
                          constant TreeP&     p    [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.N) return;
    const int n = node[i];
    if (n < 0) return;
    const int f = feat[n];
    if (f < 0) { node[i] = 2 * n; return; }
    const uint bin = uint(X[i * p.D + uint(f)]);
    node[i] = 2 * n + (int(bin) > thr[n] ? 1 : 0);
}

// Add this tree's leaf contribution to the running score.
kernel void bdt_update(device float*       F    [[buffer(0)]],
                       device const int*   node [[buffer(1)]],
                       device const float* leaf [[buffer(2)]],
                       constant TreeP&     p    [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.N) return;
    const int n = node[i];
    if (n < 0) return;
    F[i] += leaf[n];
}

// Reset node assignment, optionally subsampling rows for this tree.
kernel void bdt_reset(device int*     node [[buffer(0)]],
                      constant TreeP& p    [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= p.N) return;
    if (p.bagFrac >= 1.0f) { node[i] = 0; return; }
    node[i] = (hashUnit(i, p.seed) < p.bagFrac) ? 0 : -1;
}

// Score an already-built forest. Trees are stored flat, level by level.
kernel void bdt_predict(device const uchar* X    [[buffer(0)]],
                        device float*       F    [[buffer(1)]],
                        device const int*   feat [[buffer(2)]],
                        device const int*   thr  [[buffer(3)]],
                        device const float* leaf [[buffer(4)]],
                        constant TreeP&     p    [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.N) return;
    float acc = p.base;
    for (uint t = 0; t < p.nTrees; ++t) {
        const uint fOff = t * p.nodesPerTree;
        const uint lOff = t * p.leavesPerTree;
        int n = 0;
        for (uint d = 0; d < p.depth; ++d) {
            const uint levelBase = (1u << d) - 1u;      // nodes before this level
            const int f = feat[fOff + levelBase + uint(n)];
            if (f < 0) { n = 2 * n; continue; }
            const uint bin = uint(X[i * p.D + uint(f)]);
            n = 2 * n + (int(bin) > thr[fOff + levelBase + uint(n)] ? 1 : 0);
        }
        acc += leaf[lOff + uint(n)];
    }
    F[i] = acc;
}
