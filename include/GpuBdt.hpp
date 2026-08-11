// GpuBdt.hpp — histogram-based gradient-boosted decision trees on Metal.
//
// Trained on the same curvature-aware embedded features as the networks, so the
// tree ensemble is a comparison of *method* rather than of input representation.
#pragma once
#include "Config.hpp"
#include "Data.hpp"
#include "Metal.hpp"
#include <vector>

namespace curvnet {

struct GpuBdtConfig {
    int   nTrees     = 400;
    int   depth      = 4;
    int   nBins      = 64;
    float shrinkage  = 0.10f;
    float lambda     = 1.0f;    // L2 regularisation on leaf values
    float minGain    = 1e-6f;
    float minChild   = 50.f;    // minimum events in a child
    float bagFrac    = 0.5f;    // row subsampling per tree
    int   evalEvery  = 25;      // validation check cadence, in trees
    int   patience   = 4;       // stop after this many checks without gain
    uint64_t seed    = 1234;
};

class GpuBdt {
public:
    // Returns the validation AUC trace, one entry per evaluation point.
    std::vector<std::pair<int,double>> train(const Dataset& ds,
                                             const SplitIndices& sp,
                                             const GpuBdtConfig& cfg,
                                             float wPos, float wNeg);

    // Sigmoid of the ensemble score, so the output is directly comparable with
    // the networks' probability.
    std::vector<float> predict(const Dataset& ds,
                               const std::vector<long long>& idx) const;

    int  nTrees() const { return nTrees_; }
    int  depth()  const { return depth_; }
    int  nodesPerTree() const { return (1 << depth_) - 1; }
    int  leavesPerTree() const { return 1 << depth_; }

    // Split feature of node `n` in tree `t`, or -1 if that node does not split.
    int  splitFeature(int t, int n) const { return feat_[t * nodesPerTree() + n]; }
    float splitValue(int t, int n) const;   // in standardised feature units
    float leafValue(int t, int l) const { return leaf_[t * leavesPerTree() + l]; }

    // Total gain attributed to each feature, i.e. the usual tree importance.
    const std::vector<double>& featureImportance() const { return importance_; }

private:
    void buildBins(const Dataset& ds, const std::vector<long long>& train, int nBins);
    std::vector<uint8_t> binRows(const Dataset& ds,
                                 const std::vector<long long>& idx) const;

    int D_ = 0, depth_ = 0, nBins_ = 0, nTrees_ = 0;
    float base_ = 0.f;
    std::vector<std::vector<float>> edges_;   // D x (nBins-1) upper bin edges
    std::vector<int>   feat_, thr_;
    std::vector<float> leaf_;
    std::vector<double> importance_;
};

} // namespace curvnet
