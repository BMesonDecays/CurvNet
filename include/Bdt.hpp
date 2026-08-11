// Bdt.hpp — gradient-boosted decision trees via TMVA, as a reference point for
// the neural architectures. Trained on exactly the same splits and features.
#pragma once
#include "Config.hpp"
#include "Data.hpp"
#include "Scores.hpp"

namespace curvnet {

struct BdtConfig {
    int    nTrees      = 400;
    int    maxDepth    = 3;
    double shrinkage   = 0.10;   // learning rate of the gradient boost
    double minNodeSize = 2.5;    // percent of the training sample
    int    nCuts       = 40;
    double baggedFraction = 0.5;
    std::string workDir = "tmva";
};

// Trains a GBDT on sp.train (TMVA's own overtraining monitor uses sp.val) and
// returns its output on sp.test, mapped to [0,1] so it is directly comparable
// with the network's sigmoid output.
ScoreSet trainBdt(const Config& cfg,
                  const BdtConfig& bcfg,
                  const Dataset& ds,
                  const SplitIndices& sp);

} // namespace curvnet
