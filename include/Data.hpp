// Data.hpp — concurrent ROOT ingestion, physics-inspired feature construction,
//            standardisation and train/test splitting.
#pragma once
#include "Config.hpp"
#include <vector>
#include <string>
#include <cstdint>

namespace curvnet {

// Raw per-event quantities pulled out of the ntuple, before feature assembly.
struct RawEvent {
    float leptPt[4], leptEta[4], leptPhi[4];
    float jetPt[2],  jetEta[2],  jetPhi[2];
    float massjj, deltajj, mass4l, z1mass, z2mass, pt4l;
    float weight;
    int   njets;
    bool  hasJet[2];
};

// The five physics-inspired observables of Sec. II B of the study.
struct QIFeatures {
    float Ep;      // momentum entanglement
    float COmega;  // angular coherence
    float Sm;      // multi-resonance mass superposition
    float CVBF;    // VBF coherence
    float Hier;    // hierarchy measure
};

QIFeatures computeQI(const RawEvent& e);

// Column-major-free, row-major flat design matrix.
struct Dataset {
    int D = 0;                       // features per event
    long long N = 0;                 // events
    std::vector<float> X;            // N * D, standardised
    std::vector<float> Qraw;         // N * kNQI, *unstandardised* QI values for the gate
    std::vector<float> y;            // N, 0/1
    std::vector<float> w;            // N, generator weight
    std::vector<int32_t> proc;       // N, index into the process list
    std::vector<std::string> names;  // D

    // Standardisation constants (fitted on the training split only).
    std::vector<float> mean, stdev;

    long long size() const { return N; }
};

struct SplitIndices {
    std::vector<long long> train, val, test;
};

// Reads every configured process concurrently, builds the feature matrix and
// reports progress on stderr. Throws std::runtime_error on I/O failure.
Dataset loadDataset(const Config& cfg);

// Stratified random split; also fits and applies standardisation using train-only
// statistics (so the test split carries no leakage).
SplitIndices splitAndStandardise(Dataset& ds, const Config& cfg);

// ---------------------------------------------------------------------------
// Curvature-aware feature embedding
//
// Every classifier in this package -- networks and boosted trees alike -- is
// trained on features that have already been mapped onto the product manifold
// E x H x S. The partition is physics-motivated rather than arbitrary: angular
// observables carry spherical geometry, energy scales carry hyperbolic
// (multiplicative) geometry, and bounded/additive quantities stay flat.
// ---------------------------------------------------------------------------

struct FeatureGeometry {
    std::vector<int> eucl, hyp, sph;   // indices into the feature vector
    std::vector<std::string> names;    // copy of the feature names, for plots
    std::string describe() const;
};

FeatureGeometry featureGeometry(const std::vector<std::string>& names);

// Applies the projections of Eqs. (46)-(47) block-wise, in place, using the same
// GPU kernels the network layers use. Must be called after standardisation.
void applyManifoldEmbedding(Dataset& ds, const FeatureGeometry& g,
                            float kappaH, float kappaS, float eps);

// Per-class event counts, for logging and class weighting.
void classCounts(const Dataset& ds, const std::vector<long long>& idx,
                 long long& nPos, long long& nNeg);

} // namespace curvnet
