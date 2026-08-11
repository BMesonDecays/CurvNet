// Bdt.cxx — TMVA gradient-boosted decision trees.
#include "Bdt.hpp"

#include <TMVA/Factory.h>
#include <TMVA/DataLoader.h>
#include <TMVA/Reader.h>
#include <TMVA/Tools.h>
#include <TMVA/Config.h>
#include <TFile.h>
#include <TSystem.h>

#include <cstdio>
#include <cmath>
#include <stdexcept>

namespace curvnet {

ScoreSet trainBdt(const Config& cfg,
                  const BdtConfig& bcfg,
                  const Dataset& ds,
                  const SplitIndices& sp) {
    TMVA::Tools::Instance();
    gSystem->mkdir(bcfg.workDir.c_str(), kTRUE);
    // TMVA prefixes the DataLoader name onto fWeightFileDir, so leaving the
    // default "weights" puts the file at <workDir>/weights/.

    const int D = ds.D;
    const std::string outPath = bcfg.workDir + "/tmva_bdt.root";
    std::unique_ptr<TFile> out(TFile::Open(outPath.c_str(), "RECREATE"));

    TMVA::Factory factory("CurvNetBDT", out.get(),
                          "!V:!Silent:Color:DrawProgressBar:"
                          "Transformations=I:AnalysisType=Classification");

    TMVA::DataLoader loader(bcfg.workDir);
    for (int j = 0; j < D; ++j) loader.AddVariable(ds.names[j].c_str(), 'F');

    // Same features and same split as the network. TMVA's "test" sample is its
    // internal overtraining monitor, so it is fed the validation split; the real
    // test split is held back and scored afterwards through the Reader.
    auto feed = [&](const std::vector<long long>& idx, bool training) {
        std::vector<double> v(D);
        for (long long e : idx) {
            const float* x = &ds.X[static_cast<size_t>(e) * D];
            for (int j = 0; j < D; ++j) v[j] = x[j];
            const bool sig = ds.y[e] > 0.5f;
            if (training) {
                if (sig) loader.AddSignalTrainingEvent(v, 1.0);
                else     loader.AddBackgroundTrainingEvent(v, 1.0);
            } else {
                if (sig) loader.AddSignalTestEvent(v, 1.0);
                else     loader.AddBackgroundTestEvent(v, 1.0);
            }
        }
    };
    std::fprintf(stderr, "  feeding TMVA: %zu train, %zu monitor events\n",
                 sp.train.size(), sp.val.size());
    feed(sp.train, true);
    feed(sp.val, false);

    // The 2.49% signal fraction is rebalanced the same way the network does it.
    loader.PrepareTrainingAndTestTree("", "NormMode=EqualNumEvents:!V");

    const TString opts = TString::Format(
        "!H:!V:NTrees=%d:MinNodeSize=%.2f%%:BoostType=Grad:Shrinkage=%.3f:"
        "UseBaggedBoost:BaggedSampleFraction=%.2f:nCuts=%d:MaxDepth=%d",
        bcfg.nTrees, bcfg.minNodeSize, bcfg.shrinkage,
        bcfg.baggedFraction, bcfg.nCuts, bcfg.maxDepth);
    std::fprintf(stderr, "  BDT options: %s\n", opts.Data());

    factory.BookMethod(&loader, TMVA::Types::kBDT, "GBDT", opts);
    factory.TrainAllMethods();
    factory.TestAllMethods();
    factory.EvaluateAllMethods();
    out->Close();

    // --- score the held-out test split ------------------------------------
    TMVA::Reader reader("!Color:!Silent");
    std::vector<float> vars(D, 0.f);
    for (int j = 0; j < D; ++j) reader.AddVariable(ds.names[j].c_str(), &vars[j]);

    const std::string wfile = bcfg.workDir + "/weights/CurvNetBDT_GBDT.weights.xml";
    std::fprintf(stderr, "  reading %s\n", wfile.c_str());
    reader.BookMVA("GBDT", wfile.c_str());

    ScoreSet s;
    s.label = "GBDT (TMVA)";
    s.score.resize(sp.test.size());
    s.y.resize(sp.test.size());
    s.w.resize(sp.test.size());
    s.proc.resize(sp.test.size());

    for (size_t i = 0; i < sp.test.size(); ++i) {
        const long long e = sp.test[i];
        const float* x = &ds.X[static_cast<size_t>(e) * D];
        for (int j = 0; j < D; ++j) vars[j] = x[j];
        // Gradient boosting emits 2/(1+e^{-2F}) - 1 in (-1,1); the affine map to
        // (0,1) makes it directly comparable with the network's sigmoid.
        const double r = reader.EvaluateMVA("GBDT");
        s.score[i] = static_cast<float>(0.5 * (r + 1.0));
        s.y[i]     = ds.y[e];
        s.w[i]     = ds.w[e];
        s.proc[i]  = ds.proc[e];
    }
    return s;
}

} // namespace curvnet
