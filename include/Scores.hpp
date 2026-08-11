// Scores.hpp — persistence of per-event classifier output, so that models
// trained in separate runs can be compared without retraining any of them.
#pragma once
#include <string>
#include <vector>

namespace curvnet {

struct ScoreSet {
    std::string label;              // human-readable model name, e.g. "QE-PM (Metal)"
    std::vector<float> score;       // classifier output, higher = more signal-like
    std::vector<float> y;           // truth label
    std::vector<float> w;           // generator weight
    std::vector<int>   proc;        // process index, -1 if unknown
};

// Writes a TTree named "scores" plus the model label.
bool writeScores(const ScoreSet& s, const std::string& path);
bool readScores(ScoreSet& s, const std::string& path);

} // namespace curvnet
