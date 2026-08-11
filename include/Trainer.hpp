// Trainer.hpp — training loop with a concurrent batch-staging pipeline.
//
// A producer thread performs the random gather of the next batches into pinned
// host staging buffers while the GPU is still working on the current one, so the
// scattered reads through the design matrix never sit on the critical path.
#pragma once
#include "Config.hpp"
#include "Data.hpp"
#include "Net.hpp"
#include "Metrics.hpp"
#include <vector>

namespace curvnet {

struct EpochReport {
    int    epoch = 0;
    double trainLoss = 0.0;
    RocResult val;      // drives model selection
    RocResult test;     // evaluated once, on the selected model
    double seconds = 0.0;
};

// One row per epoch, for the learning-curve plots.
struct HistoryPoint {
    int    epoch = 0;
    double trainLoss = 0.0;
    double valLoss = 0.0;
    double valAuc = 0.0;
    double valAucPR = 0.0;
    double seconds = 0.0;
};

class Trainer {
public:
    Trainer(const Config& cfg, Dataset& ds, const SplitIndices& sp, Model& model);

    // Runs to `maxEpochs` or until early stopping fires. Returns the best epoch.
    EpochReport run();

    // Scores an arbitrary index set in evaluation mode.
    void score(const std::vector<long long>& idx,
               std::vector<float>& outScore,
               std::vector<float>& outLabel,
               std::vector<float>& outWeight) const;

    const std::vector<HistoryPoint>& history() const { return hist_; }

private:
    double runEpoch(uint32_t epochSeed);
    std::vector<HistoryPoint> hist_;
    float wPos_ = 1.f, wNeg_ = 1.f;

    const Config& cfg_;
    Dataset& ds_;
    const SplitIndices& sp_;
    Model& model_;
    std::vector<long long> trainIdx_;
};

} // namespace curvnet
