// Metrics.cxx
#include "Metrics.hpp"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>

namespace curvnet {

RocResult evaluate(const std::vector<float>& score, const std::vector<float>& label) {
    const size_t n = score.size();
    if (n != label.size() || n == 0) throw std::runtime_error("evaluate: bad input");

    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });

    double P = 0.0, N = 0.0;
    for (float y : label) (y > 0.5f ? P : N) += 1.0;
    RocResult r;
    if (P == 0.0 || N == 0.0) return r;

    // Sweep the ranking once, accumulating the ROC area by trapezoid and the
    // precision-recall area by the interpolation-free step rule (average
    // precision), which is the appropriate estimator for a rare signal.
    double tp = 0.0, fp = 0.0, prevTp = 0.0, prevFp = 0.0;
    double auc = 0.0, ap = 0.0, prevRecall = 0.0;

    size_t i = 0;
    while (i < n) {
        const double s = score[order[i]];
        size_t j = i;
        while (j < n && static_cast<double>(score[order[j]]) == s) {
            (label[order[j]] > 0.5f ? tp : fp) += 1.0;
            ++j;
        }
        auc += (fp - prevFp) * (tp + prevTp) * 0.5;

        const double recall = tp / P;
        const double precision = (tp + fp > 0.0) ? tp / (tp + fp) : 1.0;
        ap += (recall - prevRecall) * precision;

        prevTp = tp; prevFp = fp; prevRecall = recall;
        i = j;
    }
    r.auc   = auc / (P * N);
    r.aucPR = ap;

    // Youden's J over the same ranking.
    tp = fp = 0.0;
    i = 0;
    double bestJ = -1.0;
    while (i < n) {
        const double s = score[order[i]];
        size_t j = i;
        while (j < n && static_cast<double>(score[order[j]]) == s) {
            (label[order[j]] > 0.5f ? tp : fp) += 1.0;
            ++j;
        }
        const double tpr = tp / P, fpr = fp / N;
        const double J = tpr - fpr;
        if (J > bestJ) {
            bestJ = J;
            r.bestJ = J; r.bestThreshold = s;
            r.tprAtBest = tpr; r.fprAtBest = fpr;
        }
        i = j;
    }

    long long TP, FP, TN, FN;
    confusionAt(score, label, r.bestThreshold, TP, FP, TN, FN);
    r.accuracy  = static_cast<double>(TP + TN) / static_cast<double>(n);
    r.precision = (TP + FP) ? static_cast<double>(TP) / (TP + FP) : 0.0;
    r.recall    = (TP + FN) ? static_cast<double>(TP) / (TP + FN) : 0.0;
    return r;
}

void confusionAt(const std::vector<float>& score, const std::vector<float>& label,
                 double thr, long long& tp, long long& fp, long long& tn, long long& fn) {
    tp = fp = tn = fn = 0;
    for (size_t i = 0; i < score.size(); ++i) {
        const bool pred = score[i] >= thr;
        const bool truth = label[i] > 0.5f;
        if (pred && truth) ++tp;
        else if (pred && !truth) ++fp;
        else if (!pred && truth) ++fn;
        else ++tn;
    }
}

// ---------------------------------------------------------------------------
// Significance
// ---------------------------------------------------------------------------

double asimovZ(double s, double b, double sigmaB) {
    if (b <= 0.0 || s <= 0.0) return 0.0;

    if (sigmaB <= 0.0) {
        const double v = 2.0 * ((s + b) * std::log1p(s / b) - s);
        return v > 0.0 ? std::sqrt(v) : 0.0;
    }
    // Cowan, Cranmer, Gross, Vitells (2011), Eq. 20: Asimov significance with a
    // Gaussian-constrained background nuisance parameter.
    const double sb2 = sigmaB * sigmaB * b * b;
    const double t1  = (s + b) * std::log((s + b) * (b + sb2) / (b * b + (s + b) * sb2));
    const double t2  = (sb2 > 0.0) ? (b * b / sb2) * std::log1p(sb2 * s / (b * (b + sb2))) : 0.0;
    const double v   = 2.0 * (t1 - t2);
    return v > 0.0 ? std::sqrt(v) : 0.0;
}

std::vector<SigPoint> significanceScan(const std::vector<float>& score,
                                       const std::vector<float>& label,
                                       const std::vector<float>& weight,
                                       int nPoints, double sigmaB, double minBkg) {
    const size_t n = score.size();
    if (n != label.size() || n != weight.size())
        throw std::runtime_error("significanceScan: size mismatch");

    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });

    double totS = 0.0, totB = 0.0;
    for (size_t i = 0; i < n; ++i)
        (label[i] > 0.5f ? totS : totB) += weight[i];

    std::vector<SigPoint> out;
    out.reserve(nPoints);

    // Walk down the ranking, emitting `nPoints` equally spaced cut positions.
    double s = 0.0, b = 0.0;
    const size_t stride = std::max<size_t>(1, n / static_cast<size_t>(nPoints));
    for (size_t i = 0; i < n; ++i) {
        const uint32_t e = order[i];
        (label[e] > 0.5f ? s : b) += weight[e];

        if ((i + 1) % stride != 0 && i + 1 != n) continue;
        if (b < minBkg) continue;

        SigPoint p;
        p.threshold = score[e];
        p.s = s; p.b = b;
        p.Z = asimovZ(s, b, sigmaB);
        p.effS = totS > 0.0 ? s / totS : 0.0;
        p.effB = totB > 0.0 ? b / totB : 0.0;
        out.push_back(p);
    }
    return out;
}

} // namespace curvnet
