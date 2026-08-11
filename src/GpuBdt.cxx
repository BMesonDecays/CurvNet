// GpuBdt.cxx — histogram-based gradient boosting driven entirely by Metal kernels.
#include "GpuBdt.hpp"
#include "Metrics.hpp"
#include "../shaders/Params.h"

#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace curvnet {

using gpu::Context;
using gpu::Buf;

namespace {
inline uint32_t u(int v) { return static_cast<uint32_t>(v); }
}

// ---------------------------------------------------------------------------
// Quantile binning
// ---------------------------------------------------------------------------

void GpuBdt::buildBins(const Dataset& ds, const std::vector<long long>& train, int nBins) {
    D_ = ds.D;
    nBins_ = nBins;
    edges_.assign(D_, {});

    // Quantile edges from the training split only. Features with fewer distinct
    // values than bins simply get fewer effective bins, which is harmless.
    std::vector<float> col;
    col.reserve(train.size());
    for (int f = 0; f < D_; ++f) {
        col.clear();
        for (long long e : train) col.push_back(ds.X[static_cast<size_t>(e) * D_ + f]);
        std::sort(col.begin(), col.end());

        std::vector<float>& ed = edges_[f];
        ed.reserve(nBins - 1);
        for (int b = 1; b < nBins; ++b) {
            const size_t q = static_cast<size_t>(double(b) / nBins * (col.size() - 1));
            const float v = col[q];
            if (ed.empty() || v > ed.back()) ed.push_back(v);
        }
        if (ed.empty()) ed.push_back(col.empty() ? 0.f : col.front());
    }
}

std::vector<uint8_t> GpuBdt::binRows(const Dataset& ds,
                                     const std::vector<long long>& idx) const {
    std::vector<uint8_t> out(idx.size() * static_cast<size_t>(D_));
    for (size_t i = 0; i < idx.size(); ++i) {
        const float* x = &ds.X[static_cast<size_t>(idx[i]) * D_];
        uint8_t* row = &out[i * D_];
        for (int f = 0; f < D_; ++f) {
            const auto& ed = edges_[f];
            row[f] = static_cast<uint8_t>(
                std::upper_bound(ed.begin(), ed.end(), x[f]) - ed.begin());
        }
    }
    return out;
}

float GpuBdt::splitValue(int t, int n) const {
    const int f = splitFeature(t, n);
    if (f < 0) return 0.f;
    const int b = thr_[t * nodesPerTree() + n];
    const auto& ed = edges_[f];
    return (b >= 0 && b < static_cast<int>(ed.size())) ? ed[b] : 0.f;
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

std::vector<std::pair<int,double>> GpuBdt::train(const Dataset& ds,
                                                 const SplitIndices& sp,
                                                 const GpuBdtConfig& cfg,
                                                 float wPos, float wNeg) {
    auto& C = Context::get();
    depth_ = cfg.depth;
    nTrees_ = 0;
    buildBins(ds, sp.train, cfg.nBins);

    const int N = static_cast<int>(sp.train.size());
    const int nodesPT = nodesPerTree();
    const int leavesPT = leavesPerTree();
    const int maxNodes = leavesPT;                     // widest level we histogram

    std::fprintf(stderr, "  binning %d training events into %d quantile bins\n", N, nBins_);
    const std::vector<uint8_t> hostX = binRows(ds, sp.train);

    // --- device state -------------------------------------------------------
    Buf dX    = C.alloc(hostX.size(), "bdt_X");
    std::memcpy(C.host(dX), hostX.data(), hostX.size());

    Buf dY    = C.alloc(sizeof(float) * N);
    Buf dF    = C.alloc(sizeof(float) * N);
    Buf dG    = C.alloc(sizeof(float) * N);
    Buf dH    = C.alloc(sizeof(float) * N);
    Buf dNode = C.alloc(sizeof(int)   * N);
    Buf dFeat = C.alloc(sizeof(int)   * maxNodes);
    Buf dThr  = C.alloc(sizeof(int)   * maxNodes);
    Buf dLeaf = C.alloc(sizeof(float) * maxNodes);

    {
        float* y = C.host(dY);
        for (int i = 0; i < N; ++i) y[i] = ds.y[sp.train[i]];
    }

    const size_t histSz = static_cast<size_t>(maxNodes) * D_ * nBins_;
    Buf dHg = C.alloc(sizeof(float) * histSz);
    Buf dHh = C.alloc(sizeof(float) * histSz);
    Buf dHc = C.alloc(sizeof(float) * histSz);

    // Base score: the log-odds of the weighted class prior.
    {
        double sp_ = 0.0, sn = 0.0;
        for (long long e : sp.train) (ds.y[e] > 0.5f ? sp_ : sn) += 1.0;
        const double pw = sp_ * wPos, nw = sn * wNeg;
        base_ = static_cast<float>(std::log((pw + 1e-9) / (nw + 1e-9)));
        float* F = C.host(dF);
        for (int i = 0; i < N; ++i) F[i] = base_;
    }

    feat_.assign(static_cast<size_t>(cfg.nTrees) * nodesPT, -1);
    thr_.assign(static_cast<size_t>(cfg.nTrees) * nodesPT, 0);
    leaf_.assign(static_cast<size_t>(cfg.nTrees) * leavesPT, 0.f);
    importance_.assign(D_, 0.0);

    TreeP tp{};
    tp.N = u(N); tp.D = u(D_); tp.nBins = u(nBins_);
    tp.depth = u(depth_); tp.nTrees = 0;
    tp.nodesPerTree = u(nodesPT); tp.leavesPerTree = u(leavesPT);
    tp.bagFrac = cfg.bagFrac; tp.base = base_;

    LossP lp{};
    lp.B = u(N); lp.wPos = wPos; lp.wNeg = wNeg; lp.norm = 1.0f;

    std::vector<std::pair<int,double>> trace;
    double bestAuc = -1.0;
    int sinceImprove = 0, bestTrees = 0;

    std::vector<float> hg(histSz), hh(histSz), hc(histSz);

    for (int t = 0; t < cfg.nTrees; ++t) {
        tp.seed = static_cast<uint32_t>(cfg.seed + 7919u * t);

        C.begin();
        C.openSerial();
        C.dispatch1D("bdt_grad", u(N), {dF, dY, dG, dH, lp});
        C.dispatch1D("bdt_reset", u(N), {dNode, tp});
        C.closeEncoder();
        C.commitAndWait();

        int* hFeat = reinterpret_cast<int*>(C.host(dFeat));
        int* hThr  = reinterpret_cast<int*>(C.host(dThr));

        // ---- grow the tree level by level ---------------------------------
        for (int d = 0; d <= depth_; ++d) {
            const int nNodes = 1 << d;
            const size_t used = static_cast<size_t>(nNodes) * D_ * nBins_;

            C.begin();
            C.openSerial();
            EltP z{}; z.n = u(static_cast<int>(used)); z.a = 0.f;
            C.dispatch1D("fill", z.n, {dHg, z});
            C.dispatch1D("fill", z.n, {dHh, z});
            C.dispatch1D("fill", z.n, {dHc, z});
            C.closeEncoder();
            C.openSerial();
            C.dispatch2D("bdt_hist", u(D_), u(N), {dX, dG, dH, dNode, dHg, dHh, dHc, tp});
            C.closeEncoder();
            C.commitAndWait();

            std::memcpy(hg.data(), C.host(dHg), sizeof(float) * used);
            std::memcpy(hh.data(), C.host(dHh), sizeof(float) * used);
            std::memcpy(hc.data(), C.host(dHc), sizeof(float) * used);

            if (d == depth_) {
                // Final level: turn each node's totals into a leaf value.
                float* hLeaf = C.host(dLeaf);
                for (int n = 0; n < nNodes; ++n) {
                    double G = 0.0, H = 0.0;
                    const size_t o = (static_cast<size_t>(n) * D_ + 0) * nBins_;
                    for (int b = 0; b < nBins_; ++b) { G += hg[o + b]; H += hh[o + b]; }
                    const double v = -G / (H + cfg.lambda) * cfg.shrinkage;
                    hLeaf[n] = static_cast<float>(v);
                    leaf_[static_cast<size_t>(t) * leavesPT + n] = static_cast<float>(v);
                }
                C.begin();
                C.openSerial();
                C.dispatch1D("bdt_update", u(N), {dF, dNode, dLeaf, tp});
                C.closeEncoder();
                C.commitAndWait();
                break;
            }

            // ---- best split per node on this level -------------------------
            const int levelBase = (1 << d) - 1;
            for (int n = 0; n < nNodes; ++n) {
                double G = 0.0, H = 0.0, Cn = 0.0;
                {
                    const size_t o = (static_cast<size_t>(n) * D_ + 0) * nBins_;
                    for (int b = 0; b < nBins_; ++b) { G += hg[o+b]; H += hh[o+b]; Cn += hc[o+b]; }
                }
                const double parent = (H + cfg.lambda) > 0 ? G * G / (H + cfg.lambda) : 0.0;

                double bestGain = cfg.minGain;
                int bestF = -1, bestB = 0;

                if (Cn >= 2 * cfg.minChild) {
                    for (int f = 0; f < D_; ++f) {
                        const size_t o = (static_cast<size_t>(n) * D_ + f) * nBins_;
                        double GL = 0.0, HL = 0.0, CL = 0.0;
                        for (int b = 0; b < nBins_ - 1; ++b) {
                            GL += hg[o + b]; HL += hh[o + b]; CL += hc[o + b];
                            const double GR = G - GL, HR = H - HL, CR = Cn - CL;
                            if (CL < cfg.minChild || CR < cfg.minChild) continue;
                            const double gain = 0.5 * (GL * GL / (HL + cfg.lambda)
                                                     + GR * GR / (HR + cfg.lambda) - parent);
                            if (gain > bestGain) { bestGain = gain; bestF = f; bestB = b; }
                        }
                    }
                }
                hFeat[n] = bestF;
                hThr[n]  = bestB;
                feat_[static_cast<size_t>(t) * nodesPT + levelBase + n] = bestF;
                thr_ [static_cast<size_t>(t) * nodesPT + levelBase + n] = bestB;
                if (bestF >= 0) importance_[bestF] += bestGain;
            }

            C.begin();
            C.openSerial();
            C.dispatch1D("bdt_partition", u(N), {dX, dNode, dFeat, dThr, tp});
            C.closeEncoder();
            C.commitAndWait();
        }

        nTrees_ = t + 1;

        // ---- periodic validation ------------------------------------------
        if (((t + 1) % cfg.evalEvery == 0) || t + 1 == cfg.nTrees) {
            std::vector<float> vs = predict(ds, sp.val);
            std::vector<float> vy(sp.val.size());
            for (size_t i = 0; i < sp.val.size(); ++i) vy[i] = ds.y[sp.val[i]];
            const double auc = evaluate(vs, vy).auc;
            trace.emplace_back(nTrees_, auc);
            std::fprintf(stderr, "    trees %4d   val AUC %.4f\n", nTrees_, auc);

            if (auc > bestAuc) { bestAuc = auc; bestTrees = nTrees_; sinceImprove = 0; }
            else if (++sinceImprove >= cfg.patience) {
                std::fprintf(stderr, "    early stop: no validation gain for %d checks\n",
                             sinceImprove);
                break;
            }
        }
    }

    // Truncate the ensemble to the validation optimum.
    if (bestTrees > 0 && bestTrees < nTrees_) {
        std::fprintf(stderr, "    truncating %d -> %d trees (validation optimum)\n",
                     nTrees_, bestTrees);
        nTrees_ = bestTrees;
    }

    for (Buf b : {dX, dY, dF, dG, dH, dNode, dFeat, dThr, dLeaf, dHg, dHh, dHc}) C.release(b);
    return trace;
}

// ---------------------------------------------------------------------------
// Prediction
// ---------------------------------------------------------------------------

std::vector<float> GpuBdt::predict(const Dataset& ds,
                                   const std::vector<long long>& idx) const {
    auto& C = Context::get();
    const int n = static_cast<int>(idx.size());
    const std::vector<uint8_t> hostX = binRows(ds, idx);

    Buf dX = C.alloc(hostX.size());
    std::memcpy(C.host(dX), hostX.data(), hostX.size());
    Buf dF = C.alloc(sizeof(float) * n);

    const int nodesPT = nodesPerTree(), leavesPT = leavesPerTree();
    Buf dFeat = C.alloc(sizeof(int)   * static_cast<size_t>(nTrees_) * nodesPT);
    Buf dThr  = C.alloc(sizeof(int)   * static_cast<size_t>(nTrees_) * nodesPT);
    Buf dLeaf = C.alloc(sizeof(float) * static_cast<size_t>(nTrees_) * leavesPT);
    std::memcpy(C.host(dFeat), feat_.data(), sizeof(int) * static_cast<size_t>(nTrees_) * nodesPT);
    std::memcpy(C.host(dThr),  thr_.data(),  sizeof(int) * static_cast<size_t>(nTrees_) * nodesPT);
    std::memcpy(C.host(dLeaf), leaf_.data(), sizeof(float) * static_cast<size_t>(nTrees_) * leavesPT);

    TreeP tp{};
    tp.N = u(n); tp.D = u(D_); tp.nBins = u(nBins_);
    tp.depth = u(depth_); tp.nTrees = u(nTrees_);
    tp.nodesPerTree = u(nodesPT); tp.leavesPerTree = u(leavesPT);
    tp.bagFrac = 1.f; tp.base = base_;

    C.begin();
    C.openSerial();
    C.dispatch1D("bdt_predict", u(n), {dX, dF, dFeat, dThr, dLeaf, tp});
    C.closeEncoder();
    C.commitAndWait();

    std::vector<float> out(n);
    const float* F = C.host(dF);
    for (int i = 0; i < n; ++i) out[i] = 1.0f / (1.0f + std::exp(-F[i]));

    for (Buf b : {dX, dF, dFeat, dThr, dLeaf}) C.release(b);
    return out;
}

} // namespace curvnet
