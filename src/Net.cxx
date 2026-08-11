// Net.cxx — product-manifold network: construction, forward, backward, AdamW.
#include "Net.hpp"
#include "../shaders/Params.h"

#include <random>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <stdexcept>

namespace curvnet {

using gpu::Context;
using gpu::Buf;

namespace {
inline uint32_t u(int v) { return static_cast<uint32_t>(v); }
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

int Model::addParam(const std::string& name, int n, bool decay) {
    auto& C = Context::get();
    Param p;
    p.n = n; p.name = name; p.decay = decay;
    const size_t bytes = sizeof(float) * static_cast<size_t>(n);
    p.p = C.alloc(bytes, name.c_str());
    p.g = C.alloc(bytes);
    p.m = C.alloc(bytes);
    p.v = C.alloc(bytes);
    params_.push_back(p);
    return static_cast<int>(params_.size()) - 1;
}

Model::Model(const Config& cfg, int inputDim) : cfg_(cfg), D_(inputDim) {
    auto& C = Context::get();
    L_ = static_cast<int>(cfg.model.layers.size());
    maxNorm_ = 1.0f / std::sqrt(std::fabs(cfg.model.kappaH)) - cfg.model.eps;

    std::mt19937 rng(static_cast<uint32_t>(cfg.train.seed));

    st_.resize(L_);
    rmean_.resize(L_); rvar_.resize(L_);

    int In = D_;
    for (int l = 0; l < L_; ++l) {
        const auto& sp = cfg.model.layers[l];
        LayerState& s = st_[l];
        s.In = In;
        s.dE = sp.dE; s.dH = sp.dH; s.dS = sp.dS;
        s.ld = sp.total();
        s.offE = 0; s.offH = sp.dE; s.offS = sp.dE + sp.dH;
        s.lambda = cfg.model.lambdaVBF * std::pow(cfg.model.lambdaDecay, l);

        iW_.push_back(addParam("W" + std::to_string(l), s.ld * In, true));
        iB_.push_back(addParam("b" + std::to_string(l), s.ld, false));
        iGam_.push_back(addParam("gamma" + std::to_string(l), s.ld, false));
        iBet_.push_back(addParam("beta" + std::to_string(l), s.ld, false));
        iWe_.push_back(addParam("We" + std::to_string(l), s.ld * In, true));

        rmean_[l] = C.alloc(sizeof(float) * s.ld);
        rvar_[l]  = C.alloc(sizeof(float) * s.ld);

        // --- initialisation ---------------------------------------------------
        float* w = C.host(params_[iW_[l]].p);
        // He scaling for the ReLU (Euclidean) rows; Xavier for the curved blocks,
        // whose projections are norm-contracting rather than rectifying.
        const float sHe  = std::sqrt(2.0f / In);
        const float sXav = std::sqrt(1.0f / In);
        std::normal_distribution<float> gauss(0.f, 1.f);
        for (int o = 0; o < s.ld; ++o) {
            const float sc = (o < s.dE) ? sHe : sXav;
            for (int i = 0; i < In; ++i) w[o * In + i] = gauss(rng) * sc;
        }
        float* we = C.host(params_[iWe_[l]].p);
        for (int k = 0; k < s.ld * In; ++k) we[k] = gauss(rng) * 0.01f;

        float* gam = C.host(params_[iGam_[l]].p);
        for (int k = 0; k < s.ld; ++k) gam[k] = 1.0f;
        float* rv = C.host(rvar_[l]);
        for (int k = 0; k < s.ld; ++k) rv[k] = 1.0f;

        In = s.ld;
    }
    ldLast_ = In;

    iWo_ = addParam("Wout", ldLast_, true);
    iBo_ = addParam("bout", 1, false);
    iTheta_ = addParam("theta", kNQI, false);

    // Small-variance output layer, as in the reference study.
    {
        float* wo = C.host(params_[iWo_].p);
        std::normal_distribution<float> gauss(0.f, cfg.model.outInitScale);
        for (int k = 0; k < ldLast_; ++k) wo[k] = gauss(rng);
    }
    // theta = 0 => uniform attention over the five physics-inspired features.
    std::memset(C.host(params_[iTheta_].p), 0, sizeof(float) * kNQI);
}

Model::~Model() = default;

void Model::allocate(int maxBatch) {
    auto& C = Context::get();
    maxB_ = maxBatch;
    const size_t B = static_cast<size_t>(maxBatch);

    X_      = C.alloc(sizeof(float) * B * D_, "X");
    Y_      = C.alloc(sizeof(float) * B, "y");
    Qraw_   = C.alloc(sizeof(float) * B * kNQI, "Qraw");
    qenh_   = C.alloc(sizeof(float) * B, "qenh");
    logit_  = C.alloc(sizeof(float) * B, "logit");
    dlogit_ = C.alloc(sizeof(float) * B);
    loss_   = C.alloc(sizeof(float) * B);
    prob_   = C.alloc(sizeof(float) * B, "prob");
    dX_     = C.alloc(sizeof(float) * B * D_);

    for (int l = 0; l < L_; ++l) {
        LayerState& s = st_[l];
        const size_t n = B * static_cast<size_t>(s.ld);
        s.Zlin = C.alloc(sizeof(float) * n);
        s.Zbn  = C.alloc(sizeof(float) * n);
        s.A    = C.alloc(sizeof(float) * n);
        s.T    = C.alloc(sizeof(float) * n);
        s.dA    = C.alloc(sizeof(float) * n);
        s.dZbn  = C.alloc(sizeof(float) * n);
        s.dZlin = C.alloc(sizeof(float) * n);
        s.dT    = C.alloc(sizeof(float) * n);
        s.rH   = C.alloc(sizeof(float) * B);
        s.rS   = C.alloc(sizeof(float) * B);
        s.dq   = C.alloc(sizeof(float) * B);
        s.mask = C.alloc(sizeof(float) * B * static_cast<size_t>(std::max(1, s.dE)));
        s.mean = C.alloc(sizeof(float) * s.ld);
        s.var  = C.alloc(sizeof(float) * s.ld);
    }
}

float* Model::inputPtr() { return Context::get().host(X_); }
float* Model::labelPtr() { return Context::get().host(Y_); }
float* Model::qrawPtr()  { return Context::get().host(Qraw_); }
const float* Model::probPtr() { return Context::get().host(prob_); }

// ---------------------------------------------------------------------------
// Attention head (5 parameters; kept on the CPU)
// ---------------------------------------------------------------------------

void Model::refreshEnhancement(int B) {
    auto& C = Context::get();
    const float* th = C.host(params_[iTheta_].p);

    float mx = th[0] * 0.5f;
    for (int i = 1; i < kNQI; ++i) mx = std::max(mx, th[i] * 0.5f);
    float sum = 0.f;
    for (int i = 0; i < kNQI; ++i) { alpha_[i] = std::exp(th[i] * 0.5f - mx); sum += alpha_[i]; }
    for (int i = 0; i < kNQI; ++i) alpha_[i] /= sum;

    const float* q = C.host(Qraw_);
    float* out = C.host(qenh_);
    for (int b = 0; b < B; ++b) {
        float acc = 0.f;
        for (int i = 0; i < kNQI; ++i) acc += alpha_[i] * cfg_.model.gates[i] * q[b * kNQI + i];
        out[b] = acc;
    }
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

void Model::forwardLayer(int l, Buf Aprev, int ldPrev, int B, bool training, uint32_t seed) {
    auto& C = Context::get();
    LayerState& s = st_[l];
    const bool enh = (s.lambda != 0.f);

    auto lin = [&](int outDim, int off) {
        LinP p{};
        p.B = u(B); p.In = u(s.In); p.Out = u(outDim);
        p.ldX = u(ldPrev); p.ldY = u(s.ld);
        p.offW = u(off); p.offY = u(off);
        p.useBias = 1; p.accumulate = 0;
        return p;
    };

    // The three manifold branches are data-independent and write disjoint
    // column ranges, so they are free to overlap on the GPU.
    const LinP pE = lin(s.dE, s.offE);
    const LinP pH = lin(s.dH, s.offH);
    const LinP pS = lin(s.dS, s.offS);
    C.openConcurrent();
    C.dispatch2D("linear_fwd", u(s.dE), u(B), {Aprev, params_[iW_[l]].p, params_[iB_[l]].p, s.Zlin, pE});
    C.dispatch2D("linear_fwd", u(s.dH), u(B), {Aprev, params_[iW_[l]].p, params_[iB_[l]].p, s.Zlin, pH});
    C.dispatch2D("linear_fwd", u(s.dS), u(B), {Aprev, params_[iW_[l]].p, params_[iB_[l]].p, s.Zlin, pS});
    C.closeEncoder();

    C.openSerial();

    LinP pT{};
    EnhP pe{};
    if (enh) {
        pT.B = u(B); pT.In = u(s.In); pT.Out = u(s.ld);
        pT.ldX = u(ldPrev); pT.ldY = u(s.ld);
        pT.offW = 0; pT.offY = 0; pT.useBias = 0; pT.accumulate = 0;
        C.dispatch2D("linear_fwd", u(s.ld), u(B),
                     {Aprev, params_[iWe_[l]].p, params_[iWe_[l]].p, s.T, pT});

        pe.B = u(B); pe.ld = u(s.ld);
        pe.offH = u(s.offH); pe.dimH = u(s.dH);
        pe.offS = u(s.offS); pe.dimS = u(s.dS);
        pe.lam = s.lambda;
        pe.scaleH = cfg_.model.enhHyperbolic;
        pe.scaleS = cfg_.model.enhSpherical;
        C.dispatch2D("enh_fwd", u(s.ld), u(B), {s.Zlin, s.T, qenh_, pe});
    }

    BNP pb{};
    pb.B = u(B); pb.ld = u(s.ld); pb.off = 0; pb.dim = u(s.ld);
    pb.eps = 1e-5f; pb.momentum = 0.1f; pb.training = training ? 1u : 0u;

    if (training && cfg_.model.useBatchNorm) {
        C.dispatchGroups("bn_stats", u(s.ld), 1,
                         {s.Zlin, s.mean, s.var, rmean_[l], rvar_[l], pb});
        C.dispatch2D("bn_apply", u(s.ld), u(B),
                     {s.Zlin, s.Zbn, s.mean, s.var,
                      params_[iGam_[l]].p, params_[iBet_[l]].p, pb});
    } else {
        C.dispatch2D("bn_apply", u(s.ld), u(B),
                     {s.Zlin, s.Zbn, rmean_[l], rvar_[l],
                      params_[iGam_[l]].p, params_[iBet_[l]].p, pb});
    }
    C.closeEncoder();

    // Geometric activation: rectification on the flat block, and the manifold
    // maps themselves on the curved blocks.
    ProjP prE{}, prH{}, prS{};
    prE.B = u(B); prE.ld = u(s.ld); prE.off = u(s.offE); prE.dim = u(s.dE);
    prH = prE; prH.off = u(s.offH); prH.dim = u(s.dH); prH.maxNorm = maxNorm_; prH.eps = cfg_.model.eps;
    prS = prE; prS.off = u(s.offS); prS.dim = u(s.dS); prS.eps = 1e-6f;

    C.openConcurrent();
    if (s.dE > 0) C.dispatch2D("relu_fwd", u(s.dE), u(B), {s.Zbn, s.A, prE});
    if (s.dH > 0) C.dispatch1D("hyp_fwd", u(B), {s.Zbn, s.A, s.rH, prH});
    if (s.dS > 0) C.dispatch1D("sph_fwd", u(B), {s.Zbn, s.A, s.rS, prS});
    C.closeEncoder();

    if (training && cfg_.model.dropout > 0.f && s.dE > 0) {
        DropP pd{};
        pd.B = u(B); pd.ld = u(s.ld); pd.off = u(s.offE); pd.dim = u(s.dE);
        pd.p = cfg_.model.dropout;
        pd.scale = 1.0f / (1.0f - cfg_.model.dropout);
        pd.seed = seed + static_cast<uint32_t>(l) * 7919u;
        C.openSerial();
        C.dispatch2D("dropout_fwd", u(s.dE), u(B), {s.A, s.mask, pd});
        C.closeEncoder();
    }
}

float Model::lossFromDevice(int B) {
    const float* lv = Context::get().host(loss_);
    double acc = 0.0;
    for (int b = 0; b < B; ++b) acc += lv[b];
    return static_cast<float>(acc / B);
}

float Model::forward(int B, bool training, uint32_t dropoutSeed) {
    auto& C = Context::get();
    refreshEnhancement(B);

    C.begin();
    Buf prev = X_;
    int ldPrev = D_;
    for (int l = 0; l < L_; ++l) {
        forwardLayer(l, prev, ldPrev, B, training, dropoutSeed);
        prev = st_[l].A;
        ldPrev = st_[l].ld;
    }

    LinP po{};
    po.B = u(B); po.In = u(ldLast_); po.Out = 1;
    po.ldX = u(ldLast_); po.ldY = 1; po.offW = 0; po.offY = 0;
    po.useBias = 1; po.accumulate = 0;

    LossP pl{};
    pl.B = u(B); pl.wPos = wPos_; pl.wNeg = wNeg_; pl.norm = 1.0f / static_cast<float>(B);

    C.openSerial();
    C.dispatch2D("linear_fwd", 1, u(B), {prev, params_[iWo_].p, params_[iBo_].p, logit_, po});
    C.dispatch1D("bce_logits", u(B), {logit_, Y_, dlogit_, loss_, pl});
    C.closeEncoder();
    C.commitAndWait();

    return lossFromDevice(B);
}

void Model::predict(int B) {
    auto& C = Context::get();
    forward(B, /*training=*/false, 0u);
    EltP pe{}; pe.n = u(B);
    C.begin();
    C.openSerial();
    C.dispatch1D("sigmoid_out", u(B), {logit_, prob_, pe});
    C.closeEncoder();
    C.commitAndWait();
}

// ---------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------

void Model::backwardLayer(int l, Buf Aprev, int ldPrev, Buf dAprev, int B) {
    auto& C = Context::get();
    LayerState& s = st_[l];
    const bool enh = (s.lambda != 0.f);

    if (cfg_.model.dropout > 0.f && s.dE > 0) {
        DropP pd{};
        pd.B = u(B); pd.ld = u(s.ld); pd.off = u(s.offE); pd.dim = u(s.dE);
        pd.p = cfg_.model.dropout; pd.scale = 1.0f / (1.0f - cfg_.model.dropout);
        C.openSerial();
        C.dispatch2D("dropout_bwd", u(s.dE), u(B), {s.dA, s.mask, pd});
        C.closeEncoder();
    }

    ProjP prE{}, prH{}, prS{};
    prE.B = u(B); prE.ld = u(s.ld); prE.off = u(s.offE); prE.dim = u(s.dE);
    prH = prE; prH.off = u(s.offH); prH.dim = u(s.dH); prH.maxNorm = maxNorm_; prH.eps = cfg_.model.eps;
    prS = prE; prS.off = u(s.offS); prS.dim = u(s.dS); prS.eps = 1e-6f;

    C.openConcurrent();
    if (s.dE > 0) C.dispatch2D("relu_bwd", u(s.dE), u(B), {s.dA, s.Zbn, s.dZbn, prE});
    if (s.dH > 0) C.dispatch1D("hyp_bwd", u(B), {s.dA, s.Zbn, s.rH, s.dZbn, prH});
    if (s.dS > 0) C.dispatch1D("sph_bwd", u(B), {s.dA, s.Zbn, s.rS, s.dZbn, prS});
    C.closeEncoder();

    BNP pb{};
    pb.B = u(B); pb.ld = u(s.ld); pb.off = 0; pb.dim = u(s.ld);
    pb.eps = 1e-5f; pb.momentum = 0.1f; pb.training = 1;

    C.openSerial();
    if (cfg_.model.useBatchNorm) {
        C.dispatchGroups("bn_bwd_stats", u(s.ld), 1,
                         {s.dZbn, s.Zlin, s.mean, s.var,
                          params_[iGam_[l]].g, params_[iBet_[l]].g, pb});
        C.dispatch2D("bn_bwd_apply", u(s.ld), u(B),
                     {s.dZbn, s.Zlin, s.mean, s.var, params_[iGam_[l]].p,
                      params_[iGam_[l]].g, params_[iBet_[l]].g, s.dZlin, pb});
    } else {
        C.dispatchGroups("bn_bwd_stats", u(s.ld), 1,
                         {s.dZbn, s.Zlin, rmean_[l], rvar_[l],
                          params_[iGam_[l]].g, params_[iBet_[l]].g, pb});
        C.dispatch2D("bn_bwd_apply", u(s.ld), u(B),
                     {s.dZbn, s.Zlin, rmean_[l], rvar_[l], params_[iGam_[l]].p,
                      params_[iGam_[l]].g, params_[iBet_[l]].g, s.dZlin, pb});
    }
    C.closeEncoder();

    LinP pw{};
    pw.B = u(B); pw.In = u(s.In); pw.Out = u(s.ld);
    pw.ldX = u(ldPrev); pw.ldY = u(s.ld);
    pw.offW = 0; pw.offY = 0; pw.useBias = 1; pw.accumulate = 0;

    C.openSerial();
    bool dxWritten = false;

    if (enh) {
        EnhP pe{};
        pe.B = u(B); pe.ld = u(s.ld);
        pe.offH = u(s.offH); pe.dimH = u(s.dH);
        pe.offS = u(s.offS); pe.dimS = u(s.dS);
        pe.lam = s.lambda;
        pe.scaleH = cfg_.model.enhHyperbolic;
        pe.scaleS = cfg_.model.enhSpherical;
        C.dispatch1D("enh_bwd", u(B), {s.dZlin, s.T, qenh_, s.dT, s.dq, pe});

        LinP pe2 = pw;
        C.dispatchGroups("linear_bwd_dw", u(s.In), u(s.ld),
                         {s.dT, Aprev, params_[iWe_[l]].g, pe2});
        if (dAprev.valid()) {
            C.dispatch2D("linear_bwd_dx", u(s.In), u(B),
                         {s.dT, params_[iWe_[l]].p, dAprev, pe2});
            dxWritten = true;
        }
    }

    C.dispatchGroups("linear_bwd_dw", u(s.In), u(s.ld),
                     {s.dZlin, Aprev, params_[iW_[l]].g, pw});
    C.dispatchGroups("bias_bwd", u(s.ld), 1, {s.dZlin, params_[iB_[l]].g, pw});

    if (dAprev.valid()) {
        LinP px = pw;
        px.accumulate = dxWritten ? 1u : 0u;
        C.dispatch2D("linear_bwd_dx", u(s.In), u(B),
                     {s.dZlin, params_[iW_[l]].p, dAprev, px});
    }
    C.closeEncoder();
}

void Model::backward(int B) {
    auto& C = Context::get();
    C.begin();

    Buf prev = (L_ > 0) ? st_[L_ - 1].A : X_;
    LinP po{};
    po.B = u(B); po.In = u(ldLast_); po.Out = 1;
    po.ldX = u(ldLast_); po.ldY = 1; po.offW = 0; po.offY = 0;
    po.useBias = 1; po.accumulate = 0;

    C.openSerial();
    C.dispatchGroups("linear_bwd_dw", u(ldLast_), 1, {dlogit_, prev, params_[iWo_].g, po});
    C.dispatchGroups("bias_bwd", 1, 1, {dlogit_, params_[iBo_].g, po});
    C.dispatch2D("linear_bwd_dx", u(ldLast_), u(B),
                 {dlogit_, params_[iWo_].p, (L_ > 0 ? st_[L_ - 1].dA : dX_), po});
    C.closeEncoder();

    for (int l = L_ - 1; l >= 0; --l) {
        Buf Aprev = (l == 0) ? X_ : st_[l - 1].A;
        int  ldPrev = (l == 0) ? D_ : st_[l - 1].ld;
        Buf dAprev = (l == 0) ? dX_ : st_[l - 1].dA;
        backwardLayer(l, Aprev, ldPrev, dAprev, B);
    }
    C.commitAndWait();

    // Attention parameters: dL/dtheta = 0.5 * J_softmax^T * dL/dalpha, with
    // dL/dalpha_i = sum_b dq[b] * gate_i * Qraw[b,i], summed over layers.
    float dAlpha[kNQI] = {0,0,0,0,0};
    const float* q = C.host(Qraw_);
    for (int l = 0; l < L_; ++l) {
        if (st_[l].lambda == 0.f) continue;
        const float* dq = C.host(st_[l].dq);
        for (int b = 0; b < B; ++b)
            for (int i = 0; i < kNQI; ++i)
                dAlpha[i] += dq[b] * cfg_.model.gates[i] * q[b * kNQI + i];
    }
    float dot = 0.f;
    for (int i = 0; i < kNQI; ++i) dot += dAlpha[i] * alpha_[i];
    float* gth = C.host(params_[iTheta_].g);
    for (int i = 0; i < kNQI; ++i) gth[i] = 0.5f * alpha_[i] * (dAlpha[i] - dot);
}

// ---------------------------------------------------------------------------
// AdamW
// ---------------------------------------------------------------------------

void Model::step(float lr) {
    auto& C = Context::get();
    ++stepCount_;

    // Global-norm clipping. Unified memory makes this a plain read of the
    // gradient buffers, with no device-to-host transfer.
    double sq = 0.0;
    for (const Param& p : params_) {
        const float* g = C.host(p.g);
        for (int i = 0; i < p.n; ++i) sq += static_cast<double>(g[i]) * g[i];
    }
    const double norm = std::sqrt(sq);
    float gscale = 1.0f;
    if (cfg_.train.clipNorm > 0.f && norm > cfg_.train.clipNorm)
        gscale = static_cast<float>(cfg_.train.clipNorm / (norm + 1e-12));

    const float bc1 = 1.0f - std::pow(cfg_.train.beta1, static_cast<float>(stepCount_));
    const float bc2 = 1.0f - std::pow(cfg_.train.beta2, static_cast<float>(stepCount_));

    C.begin();
    C.openConcurrent();
    for (const Param& p : params_) {
        AdamP a{};
        a.n = u(p.n); a.lr = lr;
        a.b1 = cfg_.train.beta1; a.b2 = cfg_.train.beta2;
        a.eps = cfg_.train.adamEps;
        a.wd = p.decay ? cfg_.train.weightDecay : 0.f;
        a.bc1 = bc1; a.bc2 = bc2; a.gscale = gscale;
        C.dispatch1D("adamw", u(p.n), {p.p, p.g, p.m, p.v, a});
    }
    C.closeEncoder();
    C.commitAndWait();
}

// ---------------------------------------------------------------------------
// Bookkeeping
// ---------------------------------------------------------------------------

std::vector<Model::LayerView> Model::layerViews() const {
    auto& C = gpu::Context::get();
    std::vector<LayerView> v;
    for (int l = 0; l < L_; ++l) {
        const LayerState& s = st_[l];
        v.push_back({s.In, s.ld, s.dE, s.dH, s.dS, C.host(params_[iW_[l]].p)});
    }
    return v;
}

const float* Model::outputWeights() const {
    return gpu::Context::get().host(params_[iWo_].p);
}

int Model::paramCount() const {
    int n = 0;
    for (const Param& p : params_) n += p.n;
    return n;
}

void Model::describe() const {
    std::fprintf(stderr, "  device        : %s\n", Context::get().deviceName().c_str());
    std::fprintf(stderr, "  input dim     : %d\n", D_);
    for (int l = 0; l < L_; ++l) {
        const LayerState& s = st_[l];
        std::fprintf(stderr, "  layer %d       : %3d -> %3d  [E %d | H %d (k=%.2f) | S %d (k=%.2f)]  lambda=%.5f\n",
                     l, s.In, s.ld, s.dE, s.dH, cfg_.model.kappaH, s.dS, cfg_.model.kappaS, s.lambda);
    }
    std::fprintf(stderr, "  output        : %3d -> 1\n", ldLast_);
    std::fprintf(stderr, "  parameters    : %d\n", paramCount());
    std::fprintf(stderr, "  Poincare rmax : %.6f\n", maxNorm_);
}

bool Model::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    const uint32_t magic = 0x43564E31, np = static_cast<uint32_t>(params_.size());
    out.write(reinterpret_cast<const char*>(&magic), 4);
    out.write(reinterpret_cast<const char*>(&np), 4);
    auto& C = Context::get();
    for (const Param& p : params_) {
        const uint32_t n = static_cast<uint32_t>(p.n);
        out.write(reinterpret_cast<const char*>(&n), 4);
        out.write(reinterpret_cast<const char*>(C.host(p.p)), sizeof(float) * p.n);
    }
    for (int l = 0; l < L_; ++l) {
        out.write(reinterpret_cast<const char*>(C.host(rmean_[l])), sizeof(float) * st_[l].ld);
        out.write(reinterpret_cast<const char*>(C.host(rvar_[l])),  sizeof(float) * st_[l].ld);
    }
    return static_cast<bool>(out);
}

bool Model::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint32_t magic = 0, np = 0;
    in.read(reinterpret_cast<char*>(&magic), 4);
    in.read(reinterpret_cast<char*>(&np), 4);
    if (magic != 0x43564E31 || np != params_.size()) return false;
    auto& C = Context::get();
    for (Param& p : params_) {
        uint32_t n = 0;
        in.read(reinterpret_cast<char*>(&n), 4);
        if (static_cast<int>(n) != p.n) return false;
        in.read(reinterpret_cast<char*>(C.host(p.p)), sizeof(float) * p.n);
    }
    for (int l = 0; l < L_; ++l) {
        in.read(reinterpret_cast<char*>(C.host(rmean_[l])), sizeof(float) * st_[l].ld);
        in.read(reinterpret_cast<char*>(C.host(rvar_[l])),  sizeof(float) * st_[l].ld);
    }
    return static_cast<bool>(in);
}

// ---------------------------------------------------------------------------
// Gradient verification
// ---------------------------------------------------------------------------

double Model::gradCheck(int B, double h) {
    auto& C = Context::get();
    const uint32_t seed = 4242u;

    forward(B, true, seed);
    backward(B);

    // Snapshot the analytic gradients before the perturbation loop overwrites them.
    std::vector<std::vector<float>> analytic(params_.size());
    for (size_t k = 0; k < params_.size(); ++k) {
        analytic[k].assign(C.host(params_[k].g), C.host(params_[k].g) + params_[k].n);
    }

    // Differencing a float32 loss resolves changes no smaller than ~1e-7. Two
    // consequences are handled below: a coordinate whose gradient is negligible
    // against the model-wide scale is reported against that scale rather than
    // against itself, and the step size is widened per tensor so that the loss
    // actually moves by a measurable amount.
    double globalScale = 0.0;
    for (size_t k = 0; k < params_.size(); ++k)
        for (int i = 0; i < params_[k].n; ++i)
            globalScale = std::max(globalScale, std::fabs(static_cast<double>(analytic[k][i])));
    const double floorDen = std::max(1e-9, 1e-3 * globalScale);
    constexpr double kTargetDelta = 2e-4;   // desired |L(+h) - L(-h)|

    double worst = 0.0;

    for (size_t k = 0; k < params_.size(); ++k) {
        Param& p = params_[k];
        float* w = C.host(p.p);

        // Probe a handful of coordinates per tensor: an exhaustive sweep would
        // need two forward passes per parameter. Choose those carrying the
        // largest analytic gradient, since they are both the most consequential
        // and the only ones a differenced float32 loss can resolve.
        const int nProbe = std::min(p.n, 6);
        std::vector<int> idx(p.n);
        for (int i = 0; i < p.n; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + nProbe, idx.end(),
                          [&](int a, int b) {
                              return std::fabs(analytic[k][a]) > std::fabs(analytic[k][b]);
                          });

        double tensorScale = 0.0;
        for (int i = 0; i < p.n; ++i)
            tensorScale = std::max(tensorScale, std::fabs(static_cast<double>(analytic[k][i])));
        const double hk = std::min(0.1, std::max(h, kTargetDelta / (2.0 * std::max(tensorScale, 1e-12))));

        double tensorWorst = 0.0, wNum = 0.0, wAna = 0.0;
        for (int t = 0; t < nProbe; ++t) {
            const int i = idx[t];
            const float orig = w[i];

            w[i] = static_cast<float>(orig + hk);
            const double lp = forward(B, true, seed);
            w[i] = static_cast<float>(orig - hk);
            const double lm = forward(B, true, seed);
            w[i] = orig;

            const double num = (lp - lm) / (2.0 * hk);
            const double ana = analytic[k][i];
            const double den = std::max(floorDen, std::max(std::fabs(num), std::fabs(ana)));
            const double rel = std::fabs(num - ana) / den;
            if (rel > tensorWorst) { tensorWorst = rel; wNum = num; wAna = ana; }
        }
        std::fprintf(stderr, "    %-10s n=%6d  h=%.1e  worst rel. err = %.3e   (num %+.6e  ana %+.6e)\n",
                     p.name.c_str(), p.n, hk, tensorWorst, wNum, wAna);
        worst = std::max(worst, tensorWorst);
    }
    return worst;
}

} // namespace curvnet
