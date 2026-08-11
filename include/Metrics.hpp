// Metrics.hpp — classification metrics and discovery significance.
#pragma once
#include <vector>
#include <string>
#include <cstdint>

namespace curvnet {

struct RocResult {
    double auc = 0.0;
    double aucPR = 0.0;
    double bestThreshold = 0.5;   // maximises Youden's J
    double bestJ = 0.0;
    double tprAtBest = 0.0, fprAtBest = 0.0;
    double accuracy = 0.0, precision = 0.0, recall = 0.0;
};

// score/label vectors of equal length; labels are 0 or 1.
RocResult evaluate(const std::vector<float>& score, const std::vector<float>& label);

// Metrics at a fixed threshold.
void confusionAt(const std::vector<float>& score, const std::vector<float>& label,
                 double thr, long long& tp, long long& fp, long long& tn, long long& fn);

// ---------------------------------------------------------------------------
// Discovery significance
// ---------------------------------------------------------------------------

struct SigPoint {
    double threshold = 0.0;
    double s = 0.0, b = 0.0;      // expected weighted yields
    double Z = 0.0;               // Asimov significance
    double effS = 0.0, effB = 0.0;
};

// Asimov median discovery significance with a relative background systematic.
// sigmaB = 0 reduces to the familiar sqrt(2[(s+b)ln(1+s/b) - s]).
double asimovZ(double s, double b, double sigmaB);

// Scan the classifier output for the cut maximising Z. `weight` carries the
// per-event expected yield (generator weight x luminosity x scale).
std::vector<SigPoint> significanceScan(const std::vector<float>& score,
                                       const std::vector<float>& label,
                                       const std::vector<float>& weight,
                                       int nPoints, double sigmaB, double minBkg);

} // namespace curvnet
