// Net.hpp — the curvature-aware product-manifold network.
//
// Each hidden layer partitions its output into a Euclidean, a hyperbolic and a
// spherical block. The three blocks are independent up to the point where they
// are concatenated, so their matrix products and their manifold projections are
// encoded into concurrent Metal dispatches.
#pragma once
#include "Config.hpp"
#include "Metal.hpp"
#include <vector>
#include <string>

namespace curvnet {

// One optimisable tensor together with its AdamW moments.
struct Param {
    gpu::Buf p, g, m, v;
    int         n = 0;
    std::string name;
    bool        decay = true;   // biases / BN scales are excluded from weight decay
};

// Per-layer activations and their gradients, sized for the maximum batch.
struct LayerState {
    gpu::Buf Zlin, Zbn, A, T;        // pre-BN, post-BN, post-projection, tanh(W_e x)
    gpu::Buf rH, rS, mask;
    // dgamma/dbeta are written straight into the gamma/beta gradient buffers,
    // so only the forward batch statistics need per-layer storage here.
    gpu::Buf mean, var;
    gpu::Buf dA, dZbn, dZlin, dT, dq;
    int In = 0, ld = 0;
    int offE = 0, offH = 0, offS = 0;
    int dE = 0, dH = 0, dS = 0;
    float lambda = 0.f;              // layer-decayed enhancement strength
};

class Model {
public:
    Model(const Config& cfg, int inputDim);
    ~Model();

    void allocate(int maxBatch);

    // --- host-side batch staging (unified memory: these are plain pointers) --
    float* inputPtr();      // [maxBatch * D]
    float* labelPtr();      // [maxBatch]
    float* qrawPtr();       // [maxBatch * kNQI]
    const float* probPtr(); // [maxBatch], valid after predict()

    // Recompute the attention weights and the per-event enhancement scalar.
    // Cheap enough (5 parameters) that it stays on the CPU.
    void refreshEnhancement(int B);

    // Forward pass. `training` selects batch vs running normalisation statistics
    // and enables dropout. Returns the mean weighted loss if labels are set.
    float forward(int B, bool training, uint32_t dropoutSeed);
    void  backward(int B);
    void  step(float lr);          // AdamW with global-norm gradient clipping
    void  predict(int B);          // forward(eval) + sigmoid into probPtr()

    // Class weights used by the loss.
    void setClassWeights(float wPos, float wNeg) { wPos_ = wPos; wNeg_ = wNeg; }

    int  paramCount() const;
    void describe() const;

    bool save(const std::string& path) const;
    bool load(const std::string& path);

    // Gradient verification against central finite differences. Returns the
    // largest relative discrepancy found.
    double gradCheck(int B, double h = 1e-3);

    int inputDim() const { return D_; }

    // Read-only view of one hidden layer, for the architecture diagram.
    struct LayerView {
        int In = 0, ld = 0, dE = 0, dH = 0, dS = 0;
        const float* W = nullptr;   // [ld, In], row-major
    };
    std::vector<LayerView> layerViews() const;
    const float* outputWeights() const;
    int outputWidth() const { return ldLast_; }

private:
    void forwardLayer(int l, gpu::Buf Aprev, int ldPrev, int B, bool training, uint32_t seed);
    void backwardLayer(int l, gpu::Buf Aprev, int ldPrev, gpu::Buf dAprev, int B);
    float lossFromDevice(int B);

    Config cfg_;
    int D_ = 0, maxB_ = 0, L_ = 0, ldLast_ = 0;
    float maxNorm_ = 1.f;
    float wPos_ = 1.f, wNeg_ = 1.f;
    long long stepCount_ = 0;

    // Every optimisable tensor lives in `params_`; the vectors below hold
    // indices into it, so no pointer can dangle when the store grows.
    std::vector<Param> params_;
    std::vector<LayerState> st_;
    std::vector<int> iW_, iB_, iGam_, iBet_, iWe_;
    std::vector<gpu::Buf> rmean_, rvar_;
    int iWo_ = -1, iBo_ = -1, iTheta_ = -1;

    gpu::Buf X_, Y_, Qraw_, qenh_, logit_, dlogit_, loss_, prob_, dX_;

    int addParam(const std::string& name, int n, bool decay);

    // CPU mirrors for the attention head.
    float alpha_[kNQI] = {0,0,0,0,0};
};

} // namespace curvnet
