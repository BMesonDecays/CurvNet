// Config.hpp — central configuration for the curvature-aware concurrent classifier.
#pragma once
#include <string>
#include <vector>
#include <cstdint>

namespace curvnet {

// ---------------------------------------------------------------------------
// Physics / dataset layout
// ---------------------------------------------------------------------------

// The 23 kinematic observables of the study, in fixed order.
// 0..4   : massjj, deltajj, mass4l, Z1mass, Z2mass
// 5..16  : lepton {1,2,3,4} x {pt, eta, phi}
// 17..22 : jet    {1,2}     x {pt, eta, phi}
constexpr int kNKin = 23;

// Five physics-inspired ("quantum-inspired") observables:
// Ep (momentum entanglement), COmega (angular coherence), Sm (mass superposition),
// CVBF (VBF coherence), H (hierarchy measure).
constexpr int kNQI = 5;

// Optional jet-validity indicators (see SentinelPolicy::Indicator).
constexpr int kNInd = 2;

constexpr float kSentinel = -999.0f;   // value used by the ntuples for "not present"

enum class SentinelPolicy {
    Indicator,  // clamp sentinel jet variables to 0 and append explicit validity flags
    Raw         // feed -999 through verbatim (reproduces the original study's ingestion)
};

struct ProcessSpec {
    std::string file;      // path relative to the data root
    std::string label;     // human readable
    int         y;         // 1 = signal, 0 = background
};

struct DataConfig {
    std::string dataRoot   = "..";        // directory containing 4e/ and 4mu/
    std::string channel    = "4mu";       // "4e" or "4mu"
    std::string treeName   = "HZZ4LeptonsAnalysisReduced";
    SentinelPolicy sentinel = SentinelPolicy::Indicator;

    // The original study used the 4mu channel with ttH excluded (998,143 events).
    bool includeTTH        = false;

    // Feed the five physics-inspired observables to the network. Turning this
    // off leaves the 23 conventional kinematics, for ablation studies.
    bool useQI             = true;

    // Map the inputs onto the product manifold before any model sees them, so
    // networks and trees are compared on identical curvature-aware features.
    bool embed             = true;

    // Three-way split. Early stopping and model selection use the validation
    // split only; the test split is touched once, for the final numbers.
    float testFraction     = 0.25f;
    float valFraction      = 0.15f;
    uint64_t splitSeed     = 20240504ull;
    int  loaderThreads     = 0;           // 0 => hardware_concurrency()
    long long shardEntries = 20000;       // entries per ingestion work item
    long long maxEventsPerProcess = -1;   // -1 => all (useful for quick smoke tests)
};

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

// One product-manifold layer: the output vector is partitioned into a Euclidean,
// a hyperbolic and a spherical block, each fed by its own weight matrix.
struct ManifoldSplit {
    int dE = 24;   // Euclidean sub-dimension
    int dH = 28;   // hyperbolic sub-dimension  (curvature kappaH)
    int dS = 16;   // spherical sub-dimension   (curvature kappaS)
    int total() const { return dE + dH + dS; }
};

struct ModelConfig {
    std::vector<ManifoldSplit> layers = { {24,28,16}, {16,16,16} };
    float kappaH = -1.5f;    // hyperbolic curvature
    float kappaS =  1.0f;    // spherical curvature
    float eps    =  1e-4f;   // Poincare-ball boundary margin

    float dropout = 0.2f;    // applied to the Euclidean block only (see README)
    bool  useBatchNorm = true;
    float outInitScale = 0.01f;   // small-variance final layer, as in the reference study

    // Physics-inspired attention enhancement (lambdaVBF = 0 disables it).
    float lambdaVBF = 0.005f;
    float lambdaDecay = 0.5f;                       // per-layer: lambda_l = lambda0 * decay^l
    float gates[kNQI] = {1.0f, 1.0f, 0.5f, 2.0f, 1.0f};
    float enhHyperbolic = 1.0f;                     // enhancement routed to hyperbolic block
    float enhSpherical  = 0.1f;                     // ... and to the spherical block
    float enhEuclidean  = 0.0f;                     // Euclidean block left unmodified
};

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

struct TrainConfig {
    int   batchSize   = 1024;
    int   maxEpochs   = 150;
    int   patience    = 20;          // early stopping on test AUC-ROC
    float lr          = 2e-3f;
    float weightDecay = 1e-4f;
    float beta1       = 0.9f;
    float beta2       = 0.999f;
    float adamEps     = 1e-8f;
    float clipNorm    = 1.0f;        // global gradient max-norm
    bool  classWeights = true;       // rebalance the 2.5% signal fraction
    uint64_t seed     = 1234ull;
    int   stagingDepth = 3;          // batches prefetched by the producer thread
    std::string checkpoint = "curvnet.bin";
};

// ---------------------------------------------------------------------------
// Significance (phase 2)
// ---------------------------------------------------------------------------

struct SignificanceConfig {
    double luminosity   = 137.0;   // fb^-1  (Run 2)
    double bkgSyst      = 0.10;    // relative systematic on the background estimate
    int    scanPoints   = 400;     // classifier-threshold scan granularity
    double minBkg       = 0.5;     // ignore bins with fewer expected background events
};

struct Config {
    DataConfig         data;
    ModelConfig        model;
    TrainConfig        train;
    SignificanceConfig sig;
};

// Feature-space dimension implied by a configuration.
int inputDim(const Config& c);

// Names of the input features, in order (length == inputDim).
std::vector<std::string> featureNames(const Config& c);

// The process list implied by the data configuration.
std::vector<ProcessSpec> processList(const DataConfig& d);

} // namespace curvnet
