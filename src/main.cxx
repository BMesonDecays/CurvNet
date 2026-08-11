// main.cxx — command-line driver.
#include "Config.hpp"
#include "Data.hpp"
#include "Net.hpp"
#include "Trainer.hpp"
#include "Metrics.hpp"
#include "Plots.hpp"
#include "Bdt.hpp"
#include "GpuBdt.hpp"
#include "Scores.hpp"
#include "Metal.hpp"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <random>
#include <cmath>
#include <chrono>
#include <stdexcept>
#include <algorithm>

using namespace curvnet;

namespace {

void usage() {
    std::printf(
        "curvnet — curvature-aware concurrent classifier on Apple Metal\n\n"
        "  curvnet gradcheck                 verify every analytic gradient against\n"
        "                                    central finite differences\n"
        "  curvnet features   [opts]         per-feature separation power and univariate AUC\n"
        "  curvnet train      [opts]         train the product-manifold classifier\n"
        "  curvnet significance [opts]       Asimov discovery-significance scan\n"
        "  curvnet bdt        [opts]         train gradient-boosted trees on the GPU\n"
        "  curvnet bdt-tmva   [opts]         same, using TMVA on the CPU (cross-check)\n"
        "  curvnet compare    [opts]         overlay saved models\n\n"
        "Data options\n"
        "  --data DIR         directory holding 4e/ and 4mu/   (default ..)\n"
        "  --channel NAME     4e | 4mu                          (default 4mu)\n"
        "  --with-tth         include the ttH sample (the reference study excludes it)\n"
        "  --sentinel MODE    indicator | raw                   (default indicator)\n"
        "  --max-events N     cap entries per process (smoke tests)\n"
        "  --threads N        ingestion threads                 (default: all cores)\n\n"
        "Ablation options\n"
        "  --arch NAME        qe-pm | pm | dnn | euclidean | flat  (default qe-pm)\n"
        "                     qe-pm:     shallow product manifold + physics attention\n"
        "                     pm:        shallow product manifold, attention off\n"
        "                     dnn:       deep product manifold, four layers\n"
        "                     euclidean: flat control, shallow widths (ablation)\n"
        "                     flat:      flat control, deep widths (ablation)\n"
        "                     (--arch presets --lambda; pass --lambda after it to override)\n"
        "  --layers SPEC      explicit widths, e.g. 128,64,32 or 24:28:16,16:16:16\n"
        "  --no-qi            drop the five engineered observables from the inputs\n\n"
        "Model / training options\n"
        "  --epochs N         maximum epochs                    (default 150)\n"
        "  --batch N          batch size                        (default 1024)\n"
        "  --lr X             AdamW learning rate               (default 2e-3)\n"
        "  --lambda X         physics-enhancement strength      (default 0.005; 0 = plain PM)\n"
        "  --dropout X        dropout on the Euclidean block    (default 0.2)\n"
        "  --seed N           RNG seed\n"
        "  --ckpt PATH        checkpoint file                   (default curvnet.bin)\n\n"
        "Significance options\n"
        "  --lumi-scale X     multiplies the stored generator weights (default 1)\n"
        "  --syst X           relative background systematic    (default 0.10)\n\n"
        "BDT options (mode: bdt)\n"
        "  --trees N          number of boosting steps            (default 400)\n"
        "  --depth N          maximum tree depth                  (default 3)\n"
        "  --shrinkage X      gradient-boost learning rate        (default 0.10)\n\n"
        "Output\n"
        "  --plots PREFIX     write PREFIX.pdf / .png / .root diagnostic plots\n"
        "  --scores PATH      save per-event test scores for later comparison\n"
        "  --label NAME       model name used in comparison legends\n"
        "  --compare PATH     add a saved score file to the comparison (repeatable)\n");
}

bool argEq(const char* a, const char* b) { return std::strcmp(a, b) == 0; }

// Parse a layer specification such as "128,64,32" (all-Euclidean) or
// "24:28:16,16:16:16" (explicit Euclidean:hyperbolic:spherical splits).
bool parseLayers(const std::string& spec, std::vector<ManifoldSplit>& out) {
    out.clear();
    size_t pos = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string tok = spec.substr(pos, comma == std::string::npos ? std::string::npos
                                                                            : comma - pos);
        if (tok.empty()) return false;
        ManifoldSplit m{};
        const size_t c1 = tok.find(':');
        if (c1 == std::string::npos) {
            m.dE = std::atoi(tok.c_str()); m.dH = 0; m.dS = 0;
        } else {
            const size_t c2 = tok.find(':', c1 + 1);
            if (c2 == std::string::npos) return false;
            m.dE = std::atoi(tok.substr(0, c1).c_str());
            m.dH = std::atoi(tok.substr(c1 + 1, c2 - c1 - 1).c_str());
            m.dS = std::atoi(tok.substr(c2 + 1).c_str());
        }
        if (m.total() <= 0) return false;
        out.push_back(m);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

// Returns false if the argument list is malformed.
bool parse(int argc, char** argv, int from, Config& c, double& lumiScale,
           std::string& plotPrefix, std::string& scorePath, std::string& modelLabel,
           std::vector<std::string>& compareList, BdtConfig& bcfg, GpuBdtConfig& gcfg) {
    for (int i = from; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + what);
            return argv[++i];
        };
        if      (argEq(a, "--data"))       c.data.dataRoot = next(a);
        else if (argEq(a, "--channel"))    c.data.channel = next(a);
        else if (argEq(a, "--with-tth"))   c.data.includeTTH = true;
        else if (argEq(a, "--sentinel")) {
            const std::string m = next(a);
            c.data.sentinel = (m == "raw") ? SentinelPolicy::Raw : SentinelPolicy::Indicator;
        }
        else if (argEq(a, "--no-qi")) { c.data.useQI = false; c.model.lambdaVBF = 0.f; }
        else if (argEq(a, "--arch")) {
            const std::string m = next(a);
            if (m == "euclidean") {
                // Same widths, all capacity in the flat block: the reference
                // Euclidean baseline.
                for (auto& s : c.model.layers) { s.dE = s.total(); s.dH = 0; s.dS = 0; }
                c.model.lambdaVBF = 0.f;
            } else if (m == "dnn") {
                // A deep curvature-aware network: four product-manifold layers,
                // each keeping roughly the Euclidean:hyperbolic:spherical
                // proportions of the shallow model.
                c.model.layers = { {48,56,32}, {32,36,20}, {24,24,16}, {12,12,8} };
            } else if (m == "flat") {
                // Ablation control only: the same widths with all capacity in
                // the Euclidean block, i.e. curvature switched off.
                c.model.layers = { {136,0,0}, {88,0,0}, {64,0,0}, {32,0,0} };
                c.model.lambdaVBF = 0.f;
            } else if (m == "pm") {
                c.model.lambdaVBF = 0.f;          // product manifold, no enhancement
            } else if (m != "qe-pm") {
                std::fprintf(stderr,
                             "unknown --arch: %s (euclidean | dnn | pm | qe-pm)\n", m.c_str());
                return false;
            }
        }
        else if (argEq(a, "--layers")) {
            if (!parseLayers(next(a), c.model.layers)) {
                std::fprintf(stderr, "bad --layers spec (use 128,64,32 or 24:28:16,16:16:16)\n");
                return false;
            }
        }
        else if (argEq(a, "--max-events")) c.data.maxEventsPerProcess = std::atoll(next(a));
        else if (argEq(a, "--threads"))    c.data.loaderThreads = std::atoi(next(a));
        else if (argEq(a, "--epochs"))     c.train.maxEpochs = std::atoi(next(a));
        else if (argEq(a, "--batch"))      c.train.batchSize = std::atoi(next(a));
        else if (argEq(a, "--lr"))         c.train.lr = std::atof(next(a));
        else if (argEq(a, "--lambda"))     c.model.lambdaVBF = std::atof(next(a));
        else if (argEq(a, "--dropout"))    c.model.dropout = std::atof(next(a));
        else if (argEq(a, "--seed"))       c.train.seed = std::atoll(next(a));
        else if (argEq(a, "--ckpt"))       c.train.checkpoint = next(a);
        else if (argEq(a, "--lumi-scale")) lumiScale = std::atof(next(a));
        else if (argEq(a, "--plots"))      plotPrefix = next(a);
        else if (argEq(a, "--scores"))     scorePath = next(a);
        else if (argEq(a, "--label"))      modelLabel = next(a);
        else if (argEq(a, "--compare"))    compareList.push_back(next(a));
        else if (argEq(a, "--trees"))     { const int v = std::atoi(next(a));
                                            bcfg.nTrees = v; gcfg.nTrees = v; }
        else if (argEq(a, "--depth"))     { const int v = std::atoi(next(a));
                                            bcfg.maxDepth = v; gcfg.depth = v; }
        else if (argEq(a, "--shrinkage")) { const double v = std::atof(next(a));
                                            bcfg.shrinkage = v; gcfg.shrinkage = v; }
        else if (argEq(a, "--bins"))       gcfg.nBins = std::atoi(next(a));
        else if (argEq(a, "--no-embed"))   c.data.embed = false;
        else if (argEq(a, "--syst"))       c.sig.bkgSyst = std::atof(next(a));
        else { std::fprintf(stderr, "unknown option: %s\n", a); return false; }
    }
    return true;
}

// ---------------------------------------------------------------------------

int runGradCheck() {
    std::fprintf(stderr, "Gradient verification (analytic vs central differences)\n");
    std::fprintf(stderr, "  device        : %s\n\n", gpu::Context::get().deviceName().c_str());

    Config c;
    // A small but structurally complete network: two product-manifold layers,
    // both curvatures active, enhancement on, batch norm on.
    c.model.layers = { {4, 5, 3}, {3, 3, 2} };
    c.model.dropout = 0.0f;          // keep the loss a smooth function of the weights
    c.model.lambdaVBF = 0.5f;        // exaggerated so the enhancement path is well conditioned
    // The production 0.01 output init leaves deep-layer gradients near 1e-6,
    // which differencing a float32 loss cannot resolve. Use a normal-scale head.
    c.model.outInitScale = 1.0f;
    c.train.seed = 99;

    const int D = 9, B = 32;
    Model m(c, D);
    m.allocate(B);
    m.setClassWeights(2.0f, 0.7f);

    std::mt19937 rng(5);
    std::normal_distribution<float> g(0.f, 1.f);
    std::uniform_real_distribution<float> uni(0.f, 1.f);

    float* x = m.inputPtr();
    for (int i = 0; i < B * D; ++i) x[i] = g(rng);
    float* q = m.qrawPtr();
    for (int i = 0; i < B * kNQI; ++i) q[i] = uni(rng);
    float* y = m.labelPtr();
    for (int i = 0; i < B; ++i) y[i] = (uni(rng) < 0.35f) ? 1.f : 0.f;

    m.describe();
    std::fprintf(stderr, "\n");

    const double worst = m.gradCheck(B, 1e-3);
    std::fprintf(stderr, "\n  worst relative error over all tensors: %.3e\n", worst);

    // Central differences on float32 activations bottom out around 1e-3.
    const bool ok = (worst < 1e-2);
    std::fprintf(stderr, "  %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------

int runFeatures(const Config& c) {
    Dataset ds = loadDataset(c);
    const int D = ds.D;

    // Separation power and univariate AUC, computed on the raw (unstandardised)
    // values so the numbers are directly comparable with the reference tables.
    std::vector<double> ms(D, 0), mb(D, 0), vs(D, 0), vb(D, 0);
    long long ns = 0, nb = 0;
    for (long long i = 0; i < ds.N; ++i) {
        const float* x = &ds.X[static_cast<size_t>(i) * D];
        const bool sig = ds.y[i] > 0.5f;
        (sig ? ns : nb)++;
        for (int j = 0; j < D; ++j) (sig ? ms : mb)[j] += x[j];
    }
    for (int j = 0; j < D; ++j) { ms[j] /= ns; mb[j] /= nb; }
    for (long long i = 0; i < ds.N; ++i) {
        const float* x = &ds.X[static_cast<size_t>(i) * D];
        const bool sig = ds.y[i] > 0.5f;
        for (int j = 0; j < D; ++j) {
            const double d = x[j] - (sig ? ms[j] : mb[j]);
            (sig ? vs : vb)[j] += d * d;
        }
    }
    for (int j = 0; j < D; ++j) { vs[j] /= ns; vb[j] /= nb; }

    std::vector<float> col(ds.N), lab(ds.N);
    for (long long i = 0; i < ds.N; ++i) lab[i] = ds.y[i];

    std::printf("\n%-12s %12s %12s %10s %10s\n",
                "feature", "mean(sig)", "mean(bkg)", "separation", "AUC");
    std::printf("%s\n", std::string(60, '-').c_str());
    for (int j = 0; j < D; ++j) {
        for (long long i = 0; i < ds.N; ++i) col[i] = ds.X[static_cast<size_t>(i) * D + j];
        const RocResult r = evaluate(col, lab);
        const double sep = std::fabs(ms[j] - mb[j]) / std::sqrt(0.5 * (vs[j] + vb[j]) + 1e-12);
        std::printf("%-12s %12.4f %12.4f %10.3f %10.4f\n",
                    ds.names[j].c_str(), ms[j], mb[j], sep, std::max(r.auc, 1.0 - r.auc));
    }
    return 0;
}

// ---------------------------------------------------------------------------

void reportSignificance(const Config& c,
                        const std::vector<float>& sc,
                        const std::vector<float>& lb,
                        const std::vector<float>& wt,
                        double lumiScale) {
    std::vector<float> w(wt.size());
    double rawS = 0.0, rawB = 0.0;
    for (size_t i = 0; i < wt.size(); ++i) {
        w[i] = static_cast<float>(wt[i] * lumiScale);
        (lb[i] > 0.5f ? rawS : rawB) += w[i];
    }
    std::printf("\nDiscovery significance (Asimov, %.0f%% background systematic)\n",
                100.0 * c.sig.bkgSyst);
    std::printf("  inclusive yields on the test split:  S = %.4g   B = %.4g\n", rawS, rawB);
    std::printf("  (weights are the stored generator weights x --lumi-scale = %g;\n"
                "   set --lumi-scale so that these correspond to your target luminosity)\n",
                lumiScale);
    std::printf("  inclusive Z = %.4f\n\n", asimovZ(rawS, rawB, c.sig.bkgSyst));

    const auto scan = significanceScan(sc, lb, w, c.sig.scanPoints, c.sig.bkgSyst, c.sig.minBkg);
    if (scan.empty()) { std::printf("  scan produced no valid working point\n"); return; }

    const SigPoint* best = &scan[0];
    for (const auto& p : scan) if (p.Z > best->Z) best = &p;

    std::printf("%12s %12s %12s %10s %10s %10s\n",
                "threshold", "S", "B", "eff(S)", "eff(B)", "Z");
    std::printf("%s\n", std::string(70, '-').c_str());
    const size_t stride = std::max<size_t>(1, scan.size() / 20);
    for (size_t i = 0; i < scan.size(); i += stride) {
        const auto& p = scan[i];
        std::printf("%12.5f %12.4g %12.4g %10.4f %10.5f %10.4f",
                    p.threshold, p.s, p.b, p.effS, p.effB, p.Z);
        std::printf("%s\n", (&p == best) ? "   <== best" : "");
    }
    std::printf("\n  best working point: cut %.5f -> S = %.4g, B = %.4g, Z = %.4f\n",
                best->threshold, best->s, best->b, best->Z);
    if (best == &scan.front())
        std::printf("  NOTE: Z is still rising where the scan stops (B < %.3g is not scanned),\n"
                    "        so this is the edge of the valid region, not an interior maximum.\n"
                    "        The Asimov approximation is unreliable at such small yields;\n"
                    "        lower --lumi-scale-adjusted statistics or raise --syst to explore.\n",
                    c.sig.minBkg);
    std::printf("  gain over the inclusive selection: %+.1f%%\n",
                100.0 * (best->Z / std::max(1e-9, asimovZ(rawS, rawB, c.sig.bkgSyst)) - 1.0));
}

int runTrain(Config c, double lumiScale, bool significanceOnly,
             const std::string& plotPrefix, const std::string& scorePath,
             const std::string& modelLabel) {
    const auto t0 = std::chrono::steady_clock::now();

    std::fprintf(stderr, "Loading %s channel from %s\n", c.data.channel.c_str(), c.data.dataRoot.c_str());
    Dataset ds = loadDataset(c);
    SplitIndices sp = splitAndStandardise(ds, c);

    const FeatureGeometry geo = featureGeometry(ds.names);
    if (c.data.embed) {
        std::fprintf(stderr, "\nCurvature-aware feature embedding\n%s", geo.describe().c_str());
        applyManifoldEmbedding(ds, geo, c.model.kappaH, c.model.kappaS, c.model.eps);
    }

    std::fprintf(stderr, "\nModel\n");
    Model model(c, ds.D);
    model.allocate(c.train.batchSize);
    model.describe();

    Trainer tr(c, ds, sp, model);
    int bestEpoch = 0;

    if (!plotPrefix.empty()) {
        std::fprintf(stderr, "\nInput features\n");
        makeFeaturePlots(c, ds, sp.train, plotPrefix);
    }

    if (significanceOnly) {
        if (!model.load(c.train.checkpoint)) {
            std::fprintf(stderr, "error: cannot load checkpoint %s\n", c.train.checkpoint.c_str());
            return 1;
        }
        std::fprintf(stderr, "  loaded %s\n", c.train.checkpoint.c_str());
    } else {
        std::fprintf(stderr, "\nTraining\n");
        const EpochReport best = tr.run();
        bestEpoch = best.epoch;
        std::printf("\nSelected on validation at epoch %d (val AUC %.4f)\n",
                    best.epoch, best.val.auc);
        std::printf("Held-out test performance\n");
        std::printf("  AUC-ROC   %.4f\n", best.test.auc);
        std::printf("  AUC-PR    %.4f\n", best.test.aucPR);
        std::printf("  accuracy  %.4f   precision %.4f   recall %.4f\n",
                    best.test.accuracy, best.test.precision, best.test.recall);
        std::printf("  Youden J  %.4f at threshold %.4f (TPR %.4f, FPR %.4f)\n",
                    best.test.bestJ, best.test.bestThreshold,
                    best.test.tprAtBest, best.test.fprAtBest);
    }

    std::vector<float> sc, lb, wt;
    tr.score(sp.test, sc, lb, wt);
    reportSignificance(c, sc, lb, wt, lumiScale);

    if (!scorePath.empty()) {
        ScoreSet out;
        out.label = modelLabel.empty() ? "curvature-aware DNN" : modelLabel;
        out.score = sc; out.y = lb; out.w = wt;
        out.proc.resize(sp.test.size());
        for (size_t i = 0; i < sp.test.size(); ++i) out.proc[i] = ds.proc[sp.test[i]];
        writeScores(out, scorePath);
    }

    if (!plotPrefix.empty()) {
        std::fprintf(stderr, "\nPlots\n");
        makePlots(c, ds, sp.test, sc, lumiScale, plotPrefix);
        makeNetworkPlot(c, model, ds.names, plotPrefix);
        if (c.data.embed) makeGeometryPlot(geo, c.model.kappaH, c.model.kappaS, plotPrefix);
        if (!tr.history().empty())
            makeHistoryPlots(tr.history(), bestEpoch, plotPrefix);
    }

    const double secs = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "\nTotal wall time %.1f s\n", secs);
    return 0;
}

// ---------------------------------------------------------------------------

int runBdt(Config c, const BdtConfig& bcfg, double lumiScale,
           const std::string& plotPrefix, const std::string& scorePath,
           const std::string& modelLabel) {
    const auto t0 = std::chrono::steady_clock::now();

    std::fprintf(stderr, "Loading %s channel from %s\n",
                 c.data.channel.c_str(), c.data.dataRoot.c_str());
    Dataset ds = loadDataset(c);
    SplitIndices sp = splitAndStandardise(ds, c);

    const FeatureGeometry geo = featureGeometry(ds.names);
    if (c.data.embed) {
        std::fprintf(stderr, "\nCurvature-aware feature embedding\n%s", geo.describe().c_str());
        applyManifoldEmbedding(ds, geo, c.model.kappaH, c.model.kappaS, c.model.eps);
    }

    std::fprintf(stderr, "\nGradient-boosted decision trees (TMVA)\n");
    ScoreSet s = trainBdt(c, bcfg, ds, sp);
    if (!modelLabel.empty()) s.label = modelLabel;

    const RocResult r = evaluate(s.score, s.y);
    std::printf("\nHeld-out test performance (%s)\n", s.label.c_str());
    std::printf("  AUC-ROC   %.4f\n", r.auc);
    std::printf("  AUC-PR    %.4f\n", r.aucPR);
    std::printf("  accuracy  %.4f   precision %.4f   recall %.4f\n",
                r.accuracy, r.precision, r.recall);
    std::printf("  Youden J  %.4f at threshold %.4f (TPR %.4f, FPR %.4f)\n",
                r.bestJ, r.bestThreshold, r.tprAtBest, r.fprAtBest);

    reportSignificance(c, s.score, s.y, s.w, lumiScale);

    if (!scorePath.empty()) writeScores(s, scorePath);
    if (!plotPrefix.empty()) {
        std::fprintf(stderr, "\nPlots\n");
        makePlots(c, ds, sp.test, s.score, lumiScale, plotPrefix);
    }
    std::fprintf(stderr, "\nTotal wall time %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}

int runGpuBdt(Config c, const GpuBdtConfig& gcfg, double lumiScale,
              const std::string& plotPrefix, const std::string& scorePath,
              const std::string& modelLabel) {
    const auto t0 = std::chrono::steady_clock::now();

    std::fprintf(stderr, "Loading %s channel from %s\n",
                 c.data.channel.c_str(), c.data.dataRoot.c_str());
    Dataset ds = loadDataset(c);
    SplitIndices sp = splitAndStandardise(ds, c);

    const FeatureGeometry geo = featureGeometry(ds.names);
    if (c.data.embed) {
        std::fprintf(stderr, "\nCurvature-aware feature embedding\n%s", geo.describe().c_str());
        applyManifoldEmbedding(ds, geo, c.model.kappaH, c.model.kappaS, c.model.eps);
    }

    long long nPos, nNeg;
    classCounts(ds, sp.train, nPos, nNeg);
    const double Ntr = static_cast<double>(nPos + nNeg);
    const float wPos = static_cast<float>(Ntr / (2.0 * nPos));
    const float wNeg = static_cast<float>(Ntr / (2.0 * nNeg));

    std::fprintf(stderr, "\nGradient-boosted trees on Metal\n");
    std::fprintf(stderr, "  %d trees, depth %d, %d bins, shrinkage %.3f, bagging %.2f\n",
                 gcfg.nTrees, gcfg.depth, gcfg.nBins, gcfg.shrinkage, gcfg.bagFrac);
    std::fprintf(stderr, "  device        : %s\n", gpu::Context::get().deviceName().c_str());

    GpuBdt bdt;
    const auto trace = bdt.train(ds, sp, gcfg, wPos, wNeg);

    ScoreSet s;
    s.label = modelLabel.empty() ? "GBDT (Metal)" : modelLabel;
    s.score = bdt.predict(ds, sp.test);
    s.y.resize(sp.test.size()); s.w.resize(sp.test.size()); s.proc.resize(sp.test.size());
    for (size_t i = 0; i < sp.test.size(); ++i) {
        s.y[i] = ds.y[sp.test[i]];
        s.w[i] = ds.w[sp.test[i]];
        s.proc[i] = ds.proc[sp.test[i]];
    }

    const RocResult r = evaluate(s.score, s.y);
    std::printf("\nHeld-out test performance (%s, %d trees)\n", s.label.c_str(), bdt.nTrees());
    std::printf("  AUC-ROC   %.4f\n", r.auc);
    std::printf("  AUC-PR    %.4f\n", r.aucPR);
    std::printf("  accuracy  %.4f   precision %.4f   recall %.4f\n",
                r.accuracy, r.precision, r.recall);
    std::printf("  Youden J  %.4f at threshold %.4f (TPR %.4f, FPR %.4f)\n",
                r.bestJ, r.bestThreshold, r.tprAtBest, r.fprAtBest);

    reportSignificance(c, s.score, s.y, s.w, lumiScale);

    if (!scorePath.empty()) writeScores(s, scorePath);
    if (!plotPrefix.empty()) {
        std::fprintf(stderr, "\nPlots\n");
        makePlots(c, ds, sp.test, s.score, lumiScale, plotPrefix);
        makeTreePlots(c, bdt, ds.names, trace, plotPrefix);
        if (c.data.embed) makeGeometryPlot(geo, c.model.kappaH, c.model.kappaS, plotPrefix);
    }
    std::fprintf(stderr, "\nTotal wall time %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}

int runCompare(const Config& c, const std::vector<std::string>& paths,
               double lumiScale, const std::string& plotPrefix) {
    if (paths.size() < 2) {
        std::fprintf(stderr, "compare needs at least two --compare score files\n");
        return 1;
    }
    std::vector<ScoreSet> models;
    for (const auto& p : paths) {
        ScoreSet s;
        if (!readScores(s, p)) { std::fprintf(stderr, "cannot read %s\n", p.c_str()); return 1; }
        std::fprintf(stderr, "  loaded %-28s %8zu events  \"%s\"\n",
                     p.c_str(), s.score.size(), s.label.c_str());
        models.push_back(std::move(s));
    }

    std::printf("\n%-26s %10s %10s %10s %10s\n",
                "model", "AUC-ROC", "AUC-PR", "accuracy", "recall");
    std::printf("%s\n", std::string(70, '-').c_str());
    for (const auto& m : models) {
        const RocResult r = evaluate(m.score, m.y);
        std::printf("%-26s %10.4f %10.4f %10.4f %10.4f\n",
                    m.label.c_str(), r.auc, r.aucPR, r.accuracy, r.recall);
    }

    if (!plotPrefix.empty()) {
        std::fprintf(stderr, "\nPlots\n");
        makeComparisonPlots(c, models, lumiScale, plotPrefix);
        makeSignificancePlots(c, models, lumiScale, plotPrefix);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    const std::string mode = argv[1];

    try {
        Config c;
        BdtConfig bcfg;
        GpuBdtConfig gcfg;
        double lumiScale = 1.0;
        std::string plotPrefix, scorePath, modelLabel;
        std::vector<std::string> compareList;

        if (mode == "gradcheck") return runGradCheck();
        if (mode == "-h" || mode == "--help") { usage(); return 0; }

        if (!parse(argc, argv, 2, c, lumiScale, plotPrefix, scorePath, modelLabel,
                   compareList, bcfg, gcfg)) return 1;

        if (mode == "features")     return runFeatures(c);
        if (mode == "train")        return runTrain(c, lumiScale, false, plotPrefix,
                                                    scorePath, modelLabel);
        if (mode == "significance") return runTrain(c, lumiScale, true, plotPrefix,
                                                    scorePath, modelLabel);
        if (mode == "bdt")          return runGpuBdt(c, gcfg, lumiScale, plotPrefix,
                                                     scorePath, modelLabel);
        if (mode == "bdt-tmva")     return runBdt(c, bcfg, lumiScale, plotPrefix,
                                                  scorePath, modelLabel);
        if (mode == "compare")      return runCompare(c, compareList, lumiScale, plotPrefix);

        std::fprintf(stderr, "unknown mode: %s\n\n", mode.c_str());
        usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\nerror: %s\n", e.what());
        return 1;
    }
}
