// Plots.hpp — ROOT diagnostic plots for a scored test sample.
#pragma once
#include "Config.hpp"
#include "Data.hpp"
#include "Net.hpp"
#include "Trainer.hpp"
#include "Scores.hpp"
#include "GpuBdt.hpp"
#include <vector>
#include <string>

namespace curvnet {

// Writes <prefix>.pdf (multi-panel summary), <prefix>.png and <prefix>.root
// (every histogram and graph, for further interactive work).
void makePlots(const Config& cfg,
               const Dataset& ds,
               const std::vector<long long>& idx,
               const std::vector<float>& score,
               double lumiScale,
               const std::string& prefix);

// Input-feature distributions, signal vs background, on the training split.
// Values are de-standardised back to physical units before filling.
void makeFeaturePlots(const Config& cfg,
                      const Dataset& ds,
                      const std::vector<long long>& idx,
                      const std::string& prefix);

// Learning curves: training and validation loss, and validation AUC, per epoch.
void makeHistoryPlots(const std::vector<HistoryPoint>& hist,
                      int bestEpoch,
                      const std::string& prefix);

// TMVA-style architecture diagram: neurons as nodes, synapses coloured by the
// sign and scaled by the magnitude of the trained weight. Node colour encodes
// which manifold block each hidden unit belongs to.
void makeNetworkPlot(const Config& cfg,
                     const Model& model,
                     const std::vector<std::string>& featureNames,
                     const std::string& prefix,
                     double synapsePercentile = 0.90);

// Method visualisation for the tree ensemble: the first trees drawn as split
// diagrams, the feature-importance ranking, and the boosting trace.
void makeTreePlots(const Config& cfg,
                   const GpuBdt& bdt,
                   const std::vector<std::string>& names,
                   const std::vector<std::pair<int,double>>& trace,
                   const std::string& prefix);

// Picture of the feature partition itself: which observables carry which
// curvature, and what each projection does to them.
void makeGeometryPlot(const FeatureGeometry& geo,
                      float kappaH, float kappaS,
                      const std::string& prefix);

// Per-method significance, overlaid: Z against the cut and against efficiency.
void makeSignificancePlots(const Config& cfg,
                           const std::vector<ScoreSet>& models,
                           double lumiScale,
                           const std::string& prefix);

// Overlay several trained models. Panels are chosen to be invariant under any
// monotone rescaling of the classifier output, so models with different output
// conventions remain directly comparable.
void makeComparisonPlots(const Config& cfg,
                         const std::vector<ScoreSet>& models,
                         double lumiScale,
                         const std::string& prefix);

} // namespace curvnet
