// Data.cxx — concurrent ntuple ingestion and feature engineering.
#include "Data.hpp"
#include "Metal.hpp"
#include "../shaders/Params.h"

#include <TFile.h>
#include <TTree.h>
#include <ROOT/TThreadExecutor.hxx>
#include <TROOT.h>

#include <atomic>
#include <thread>
#include <mutex>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <numeric>

namespace curvnet {

// ---------------------------------------------------------------------------
// Configuration helpers
// ---------------------------------------------------------------------------

std::vector<ProcessSpec> processList(const DataConfig& d) {
    std::vector<ProcessSpec> v = {
        {"VBF_HToZZTo4L",   "VBF  H->ZZ->4l", 1},
        {"GluGluHToZZTo4L", "ggH  H->ZZ->4l", 0},
        {"ZZTo4L",          "ZZ   ->4l",      0},
        {"WH_HToZZTo4L",    "WH   H->ZZ->4l", 0},
    };
    if (d.includeTTH) v.push_back({"ttH_HToZZ_4L", "ttH  H->ZZ->4l", 0});
    return v;
}

int inputDim(const Config& c) {
    int d = kNKin;
    if (c.data.useQI) d += kNQI;
    if (c.data.sentinel == SentinelPolicy::Indicator) d += kNInd;
    return d;
}

std::vector<std::string> featureNames(const Config& c) {
    std::vector<std::string> n = {
        "massjj", "deltajj", "mass4l", "Z1mass", "Z2mass",
        "l1_pt","l1_eta","l1_phi", "l2_pt","l2_eta","l2_phi",
        "l3_pt","l3_eta","l3_phi", "l4_pt","l4_eta","l4_phi",
        "j1_pt","j1_eta","j1_phi", "j2_pt","j2_eta","j2_phi",
    };
    if (c.data.useQI)
        n.insert(n.end(), {"QI_Ep","QI_COmega","QI_Sm","QI_CVBF","QI_Hier"});
    if (c.data.sentinel == SentinelPolicy::Indicator)
        n.insert(n.end(), {"has_jet1","has_jet2"});
    return n;
}

// ---------------------------------------------------------------------------
// Physics-inspired features (Sec. II B of the study)
// ---------------------------------------------------------------------------

static inline float dphiWrap(float a, float b) {
    float d = std::fabs(a - b);
    const float twopi = 6.283185307179586f;
    return std::min(d, twopi - d);
}

QIFeatures computeQI(const RawEvent& e) {
    constexpr float kEps = 1e-8f;
    QIFeatures q{};

    // --- Ep : enhanced momentum entanglement -------------------------------
    float sumPt = 0.f;
    for (int j = 0; j < 4; ++j) sumPt += e.leptPt[j];
    float pbar[4];
    for (int j = 0; j < 4; ++j) pbar[j] = e.leptPt[j] / (sumPt + kEps);

    float shannon = 0.f;
    for (int j = 0; j < 4; ++j) shannon += pbar[j] * std::log(pbar[j] + kEps);
    shannon = -shannon / std::log(4.0f);

    float corr = 0.f;
    const float den = (sumPt + kEps) * (sumPt + kEps);
    for (int j = 0; j < 4; ++j)
        for (int k = j + 1; k < 4; ++k)
            corr += e.leptPt[j] * e.leptPt[k] / den;
    corr /= 6.0f;

    q.Ep = 0.7f * shannon + 0.3f * std::tanh(10.0f * corr);

    // --- COmega : enhanced angular coherence -------------------------------
    float isum = 0.f;
    for (int j = 0; j < 4; ++j) {
        for (int k = j + 1; k < 4; ++k) {
            const float dphi = dphiWrap(e.leptPhi[j], e.leptPhi[k]);
            const float deta = std::fabs(e.leptEta[j] - e.leptEta[k]);
            const float d    = std::sqrt(dphi * dphi + deta * deta);
            isum += std::cos(d) * std::exp(-0.5f * d);
        }
    }
    q.COmega = 0.5f * (isum / 6.0f + 1.0f);

    // --- Sm : multi-resonance mass superposition ---------------------------
    {
        const float mZ = 91.2f, sZ = 2.5f, mH = 125.0f, sH = 4.0f;
        const float dZ = e.mass4l - mZ, dH = e.mass4l - mH;
        const float RZ  = std::exp(-(dZ * dZ) / (2.f * sZ * sZ));
        const float RZp = std::exp(-(dZ * dZ) / (2.f * (2.f * sZ) * (2.f * sZ)));
        const float RH  = std::exp(-(dH * dH) / (2.f * sH * sH));
        const float I   = std::cos(2.f * 3.14159265358979f * dH / 10.f);
        q.Sm = 0.4f * RH + 0.3f * RZ + 0.2f * RZp + 0.1f * std::fabs(I);
    }

    // --- CVBF : redesigned VBF coherence -----------------------------------
    // With no reconstructed dijet the VBF topology is simply absent, so the
    // coherence is exactly zero rather than a sentinel-driven artefact.
    if (e.hasJet[0] && e.hasJet[1] && e.massjj > 0.f) {
        const float M = std::tanh(e.massjj / 500.0f);
        const float R = std::tanh(std::fabs(e.deltajj) / 4.0f);
        const float lo = std::min(e.jetPt[0], e.jetPt[1]);
        const float hi = std::max(e.jetPt[0], e.jetPt[1]);
        const float B  = lo / (hi + kEps);
        const float Phi = 3.14159265358979f * (e.jetEta[0] + e.jetEta[1]) / 5.0f;
        const float A   = std::cos(Phi) * B;
        q.CVBF = M * R * (0.8f + 0.2f * A);
    } else {
        q.CVBF = 0.f;
    }

    // --- Hier : enhanced hierarchy measure ---------------------------------
    {
        const float mjj  = (e.hasJet[0] && e.hasJet[1] && e.massjj > 0.f) ? e.massjj : 0.f;
        const float Etev = mjj / 1000.0f;
        const float Egev = e.mass4l / 100.0f;
        float avgPt = 0.f;
        for (int j = 0; j < 4; ++j) avgPt += e.leptPt[j];
        avgPt *= 0.25f;
        const float Esub = avgPt / 50.0f;

        const float r1 = std::log(Etev / (Egev + kEps) + 1.0f);
        const float r2 = std::log(Egev / (Esub + kEps) + 1.0f);
        const float HE = (r1 + r2) / 10.0f;

        float etaBar = 0.f;
        for (int j = 0; j < 4; ++j) etaBar += e.leptEta[j];
        etaBar *= 0.25f;
        float var = 0.f;
        for (int j = 0; j < 4; ++j) { const float d = e.leptEta[j] - etaBar; var += d * d; }
        const float sigEta = std::sqrt(var * 0.25f);

        // Eight pseudorapidity bins across the tracker acceptance |eta| < 2.5.
        bool occupied[8] = {false,false,false,false,false,false,false,false};
        for (int j = 0; j < 4; ++j) {
            int b = static_cast<int>((e.leptEta[j] + 2.5f) / 5.0f * 8.0f);
            b = std::max(0, std::min(7, b));
            occupied[b] = true;
        }
        int nClusters = 0;
        for (bool o : occupied) if (o) ++nClusters;

        const float HS = (nClusters / 8.0f) * std::exp(-0.5f * sigEta);
        q.Hier = 0.6f * HS + 0.4f * HE;
    }

    return q;
}

// ---------------------------------------------------------------------------
// Ingestion
// ---------------------------------------------------------------------------

namespace {

// Branch addresses for one reader instance (one per worker thread).
struct Reader {
    float leptPt[4], leptEta[4], leptPhi[4];
    float jet1Pt, jet1Eta, jet1Phi, jet2Pt, jet2Eta, jet2Phi;
    float massjj, deltajj, mass4l, z1mass, z2mass, pt4l, njets, weight;

    void bind(TTree* t) {
        t->SetBranchStatus("*", 0);
        auto on = [&](const char* n, void* addr) {
            t->SetBranchStatus(n, 1);
            t->SetBranchAddress(n, addr);
        };
        on("f_lept1_pt", &leptPt[0]);  on("f_lept1_eta", &leptEta[0]);  on("f_lept1_phi", &leptPhi[0]);
        on("f_lept2_pt", &leptPt[1]);  on("f_lept2_eta", &leptEta[1]);  on("f_lept2_phi", &leptPhi[1]);
        on("f_lept3_pt", &leptPt[2]);  on("f_lept3_eta", &leptEta[2]);  on("f_lept3_phi", &leptPhi[2]);
        on("f_lept4_pt", &leptPt[3]);  on("f_lept4_eta", &leptEta[3]);  on("f_lept4_phi", &leptPhi[3]);
        on("f_jet1_pt", &jet1Pt);      on("f_jet1_eta", &jet1Eta);      on("f_jet1_phi", &jet1Phi);
        on("f_jet2_pt", &jet2Pt);      on("f_jet2_eta", &jet2Eta);      on("f_jet2_phi", &jet2Phi);
        on("f_massjj", &massjj);       on("f_deltajj", &deltajj);
        on("f_mass4l", &mass4l);       on("f_Z1mass", &z1mass);         on("f_Z2mass", &z2mass);
        on("f_pt4l", &pt4l);           on("f_njets_pass", &njets);      on("f_weight", &weight);
    }

    RawEvent toRaw() const {
        RawEvent e{};
        for (int j = 0; j < 4; ++j) {
            e.leptPt[j] = leptPt[j]; e.leptEta[j] = leptEta[j]; e.leptPhi[j] = leptPhi[j];
        }
        e.hasJet[0] = (jet1Pt > 0.f && jet1Pt != kSentinel);
        e.hasJet[1] = (jet2Pt > 0.f && jet2Pt != kSentinel);
        e.jetPt[0]  = e.hasJet[0] ? jet1Pt  : 0.f;
        e.jetEta[0] = e.hasJet[0] ? jet1Eta : 0.f;
        e.jetPhi[0] = e.hasJet[0] ? jet1Phi : 0.f;
        e.jetPt[1]  = e.hasJet[1] ? jet2Pt  : 0.f;
        e.jetEta[1] = e.hasJet[1] ? jet2Eta : 0.f;
        e.jetPhi[1] = e.hasJet[1] ? jet2Phi : 0.f;
        const bool dijet = e.hasJet[0] && e.hasJet[1];
        e.massjj  = (dijet && massjj  != kSentinel) ? massjj  : 0.f;
        e.deltajj = (dijet && deltajj != kSentinel) ? deltajj : 0.f;
        e.mass4l = mass4l; e.z1mass = z1mass; e.z2mass = z2mass; e.pt4l = pt4l;
        e.njets  = static_cast<int>(njets);
        e.weight = weight;
        return e;
    }
};

bool finite(const float* v, int n) {
    for (int i = 0; i < n; ++i) if (!std::isfinite(v[i])) return false;
    return true;
}

// One unit of ingestion work: a contiguous entry range of one file.
struct Shard {
    int procIdx;
    long long first, last;   // [first, last)
    long long outOffset;     // destination row in the design matrix
};

} // namespace

Dataset loadDataset(const Config& cfg) {
    ROOT::EnableThreadSafety();

    const auto procs = processList(cfg.data);
    const int  D     = inputDim(cfg);
    const bool useInd = (cfg.data.sentinel == SentinelPolicy::Indicator);

    // -- pass 1: entry counts, so we can allocate once and write lock-free ---
    std::vector<long long> nEnt(procs.size(), 0);
    for (size_t p = 0; p < procs.size(); ++p) {
        const std::string path = cfg.data.dataRoot + "/" + cfg.data.channel + "/" + procs[p].file + ".root";
        std::unique_ptr<TFile> f(TFile::Open(path.c_str(), "READ"));
        if (!f || f->IsZombie())
            throw std::runtime_error("cannot open " + path);
        TTree* t = dynamic_cast<TTree*>(f->Get(cfg.data.treeName.c_str()));
        if (!t) throw std::runtime_error("no tree " + cfg.data.treeName + " in " + path);
        long long n = t->GetEntries();
        if (cfg.data.maxEventsPerProcess > 0) n = std::min(n, cfg.data.maxEventsPerProcess);
        nEnt[p] = n;
        std::fprintf(stderr, "  %-16s %10lld entries  (%s)\n",
                     procs[p].file.c_str(), n, procs[p].y ? "signal" : "background");
    }
    const long long total = std::accumulate(nEnt.begin(), nEnt.end(), 0LL);
    std::fprintf(stderr, "  %-16s %10lld entries\n", "TOTAL", total);

    // -- build the shard list ------------------------------------------------
    std::vector<Shard> shards;
    {
        long long off = 0;
        for (size_t p = 0; p < procs.size(); ++p) {
            for (long long a = 0; a < nEnt[p]; a += cfg.data.shardEntries) {
                const long long b = std::min(a + cfg.data.shardEntries, nEnt[p]);
                shards.push_back({static_cast<int>(p), a, b, off});
                off += (b - a);
            }
        }
    }

    Dataset ds;
    ds.D = D;
    ds.names = featureNames(cfg);
    ds.X.assign(static_cast<size_t>(total) * D, 0.f);
    ds.Qraw.assign(static_cast<size_t>(total) * kNQI, 0.f);
    ds.y.assign(total, 0.f);
    ds.w.assign(total, 0.f);
    ds.proc.assign(total, -1);

    // `kept` marks rows that survived the finiteness filter; they are compacted
    // afterwards so the parallel section stays write-disjoint and lock-free.
    std::vector<uint8_t> kept(total, 0);

    int nThreads = cfg.data.loaderThreads > 0
                 ? cfg.data.loaderThreads
                 : static_cast<int>(std::thread::hardware_concurrency());
    nThreads = std::max(1, std::min<int>(nThreads, static_cast<int>(shards.size())));

    std::atomic<size_t> next{0};
    std::atomic<long long> done{0};
    std::mutex errMtx;
    std::string firstError;

    auto worker = [&]() {
        for (;;) {
            const size_t s = next.fetch_add(1);
            if (s >= shards.size()) return;
            const Shard& sh = shards[s];
            try {
                const std::string path = cfg.data.dataRoot + "/" + cfg.data.channel + "/"
                                       + procs[sh.procIdx].file + ".root";
                std::unique_ptr<TFile> f(TFile::Open(path.c_str(), "READ"));
                if (!f || f->IsZombie()) throw std::runtime_error("open failed: " + path);
                TTree* t = dynamic_cast<TTree*>(f->Get(cfg.data.treeName.c_str()));
                if (!t) throw std::runtime_error("tree missing: " + path);

                Reader r;
                r.bind(t);

                for (long long i = sh.first; i < sh.last; ++i) {
                    if (t->GetEntry(i) <= 0) continue;
                    const RawEvent e = r.toRaw();

                    const long long row = sh.outOffset + (i - sh.first);
                    float* x = &ds.X[static_cast<size_t>(row) * D];

                    if (cfg.data.sentinel == SentinelPolicy::Raw) {
                        x[0] = r.massjj;  x[1] = r.deltajj;
                    } else {
                        x[0] = e.massjj;  x[1] = e.deltajj;
                    }
                    x[2] = e.mass4l; x[3] = e.z1mass; x[4] = e.z2mass;
                    for (int j = 0; j < 4; ++j) {
                        x[5 + 3*j + 0] = e.leptPt[j];
                        x[5 + 3*j + 1] = e.leptEta[j];
                        x[5 + 3*j + 2] = e.leptPhi[j];
                    }
                    if (cfg.data.sentinel == SentinelPolicy::Raw) {
                        x[17] = r.jet1Pt; x[18] = r.jet1Eta; x[19] = r.jet1Phi;
                        x[20] = r.jet2Pt; x[21] = r.jet2Eta; x[22] = r.jet2Phi;
                    } else {
                        for (int j = 0; j < 2; ++j) {
                            x[17 + 3*j + 0] = e.jetPt[j];
                            x[17 + 3*j + 1] = e.jetEta[j];
                            x[17 + 3*j + 2] = e.jetPhi[j];
                        }
                    }

                    // The engineered observables always go into Qraw (the
                    // attention gate reads them there); whether they also enter
                    // the network's input vector is configurable.
                    const QIFeatures q = computeQI(e);
                    const float qv[kNQI] = {q.Ep, q.COmega, q.Sm, q.CVBF, q.Hier};
                    std::memcpy(&ds.Qraw[static_cast<size_t>(row) * kNQI], qv, sizeof(qv));

                    int col = kNKin;
                    if (cfg.data.useQI)
                        for (int j = 0; j < kNQI; ++j) x[col++] = qv[j];
                    if (useInd) {
                        x[col++] = e.hasJet[0] ? 1.f : 0.f;
                        x[col++] = e.hasJet[1] ? 1.f : 0.f;
                    }

                    // Qraw is checked explicitly: with --no-qi it is not part of
                    // x, but the attention gate still reads it.
                    if (!finite(x, D) || !finite(qv, kNQI) || !std::isfinite(e.weight)) continue;

                    ds.y[row]    = static_cast<float>(procs[sh.procIdx].y);
                    ds.w[row]    = e.weight;
                    ds.proc[row] = sh.procIdx;
                    kept[row]    = 1;
                }
            } catch (const std::exception& ex) {
                std::lock_guard<std::mutex> lk(errMtx);
                if (firstError.empty()) firstError = ex.what();
                return;
            }
            const long long d = done.fetch_add(sh.last - sh.first) + (sh.last - sh.first);
            if ((s % 8) == 0)
                std::fprintf(stderr, "\r  ingest %lld/%lld (%.1f%%)   ", d, total, 100.0 * d / total);
        }
    };

    std::fprintf(stderr, "  ingesting with %d threads over %zu shards\n", nThreads, shards.size());
    std::vector<std::thread> pool;
    for (int i = 0; i < nThreads; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    std::fprintf(stderr, "\r  ingest %lld/%lld (100.0%%)   \n", total, total);

    if (!firstError.empty()) throw std::runtime_error("ingestion failed: " + firstError);

    // -- compact out the filtered rows ---------------------------------------
    long long out = 0;
    for (long long i = 0; i < total; ++i) {
        if (!kept[i]) continue;
        if (out != i) {
            std::memcpy(&ds.X[static_cast<size_t>(out) * D],
                        &ds.X[static_cast<size_t>(i) * D], sizeof(float) * D);
            std::memcpy(&ds.Qraw[static_cast<size_t>(out) * kNQI],
                        &ds.Qraw[static_cast<size_t>(i) * kNQI], sizeof(float) * kNQI);
            ds.y[out] = ds.y[i]; ds.w[out] = ds.w[i]; ds.proc[out] = ds.proc[i];
        }
        ++out;
    }
    ds.N = out;
    ds.X.resize(static_cast<size_t>(out) * D);
    ds.Qraw.resize(static_cast<size_t>(out) * kNQI);
    ds.y.resize(out); ds.w.resize(out); ds.proc.resize(out);

    if (total != out)
        std::fprintf(stderr, "  filtered %lld non-finite events, %lld retained\n", total - out, out);

    return ds;
}

// ---------------------------------------------------------------------------
// Split and standardisation
// ---------------------------------------------------------------------------

void classCounts(const Dataset& ds, const std::vector<long long>& idx,
                 long long& nPos, long long& nNeg) {
    nPos = nNeg = 0;
    for (long long i : idx) (ds.y[i] > 0.5f ? nPos : nNeg)++;
}

SplitIndices splitAndStandardise(Dataset& ds, const Config& cfg) {
    // Stratified split: shuffle signal and background index lists separately so
    // the rare-signal fraction is identical in both halves.
    std::vector<long long> pos, neg;
    pos.reserve(ds.N / 20); neg.reserve(ds.N);
    for (long long i = 0; i < ds.N; ++i) (ds.y[i] > 0.5f ? pos : neg).push_back(i);

    std::mt19937_64 rng(cfg.data.splitSeed);
    std::shuffle(pos.begin(), pos.end(), rng);
    std::shuffle(neg.begin(), neg.end(), rng);

    SplitIndices sp;
    auto take = [&](std::vector<long long>& src) {
        const long long n     = static_cast<long long>(src.size());
        const long long nTest = static_cast<long long>(n * cfg.data.testFraction);
        const long long nVal  = static_cast<long long>(n * cfg.data.valFraction);
        for (long long i = 0; i < n; ++i) {
            if (i < nTest)             sp.test.push_back(src[i]);
            else if (i < nTest + nVal) sp.val.push_back(src[i]);
            else                       sp.train.push_back(src[i]);
        }
    };
    take(pos); take(neg);
    std::shuffle(sp.train.begin(), sp.train.end(), rng);
    std::shuffle(sp.val.begin(),   sp.val.end(),   rng);
    std::shuffle(sp.test.begin(),  sp.test.end(),  rng);

    // Fit standardisation on the training split only.
    const int D = ds.D;
    ds.mean.assign(D, 0.f);
    ds.stdev.assign(D, 1.f);
    std::vector<double> m(D, 0.0), v(D, 0.0);
    for (long long i : sp.train) {
        const float* x = &ds.X[static_cast<size_t>(i) * D];
        for (int j = 0; j < D; ++j) m[j] += x[j];
    }
    const double inv = 1.0 / static_cast<double>(sp.train.size());
    for (int j = 0; j < D; ++j) m[j] *= inv;
    for (long long i : sp.train) {
        const float* x = &ds.X[static_cast<size_t>(i) * D];
        for (int j = 0; j < D; ++j) { const double d = x[j] - m[j]; v[j] += d * d; }
    }
    for (int j = 0; j < D; ++j) {
        const double sd = std::sqrt(v[j] * inv);
        ds.mean[j]  = static_cast<float>(m[j]);
        ds.stdev[j] = static_cast<float>(sd > 1e-6 ? sd : 1.0);
    }

    for (long long i = 0; i < ds.N; ++i) {
        float* x = &ds.X[static_cast<size_t>(i) * D];
        for (int j = 0; j < D; ++j) x[j] = (x[j] - ds.mean[j]) / ds.stdev[j];
    }

    long long trP, trN, vaP, vaN, teP, teN;
    classCounts(ds, sp.train, trP, trN);
    classCounts(ds, sp.val,   vaP, vaN);
    classCounts(ds, sp.test,  teP, teN);
    std::fprintf(stderr, "  split: train %8zu (sig %6lld, %.2f%%)\n"
                         "         val   %8zu (sig %6lld, %.2f%%)   <- early stopping\n"
                         "         test  %8zu (sig %6lld, %.2f%%)   <- reported once\n",
                 sp.train.size(), trP, 100.0 * trP / sp.train.size(),
                 sp.val.size(),   vaP, 100.0 * vaP / sp.val.size(),
                 sp.test.size(),  teP, 100.0 * teP / sp.test.size());
    return sp;
}


// ---------------------------------------------------------------------------
// Curvature-aware feature embedding
// ---------------------------------------------------------------------------

std::string FeatureGeometry::describe() const {
    auto join = [&](const std::vector<int>& v) {
        std::string s;
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) s += ", ";
            s += names[v[i]];
        }
        return s;
    };
    std::string out;
    out += "    Euclidean  (" + std::to_string(eucl.size()) + "): " + join(eucl) + "\n";
    out += "    hyperbolic (" + std::to_string(hyp.size())  + "): " + join(hyp)  + "\n";
    out += "    spherical  (" + std::to_string(sph.size())  + "): " + join(sph)  + "\n";
    return out;
}

FeatureGeometry featureGeometry(const std::vector<std::string>& names) {
    FeatureGeometry g;
    g.names = names;

    auto ends = [](const std::string& s, const std::string& suf) {
        return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };

    for (int i = 0; i < static_cast<int>(names.size()); ++i) {
        const std::string& n = names[i];

        // Angular observables live on the sphere: they are periodic or bounded
        // directions, and only their relative orientation carries information.
        if (ends(n, "_eta") || ends(n, "_phi") || n == "deltajj") {
            g.sph.push_back(i);
        }
        // Energy scales span TeV to GeV multiplicatively; hyperbolic geometry
        // represents that hierarchy with bounded distortion.
        else if (ends(n, "_pt") || n == "massjj" || n == "mass4l" ||
                 n == "Z1mass" || n == "Z2mass") {
            g.hyp.push_back(i);
        }
        // Everything else -- the engineered observables and the validity flags --
        // is already bounded and additive, so it stays flat.
        else {
            g.eucl.push_back(i);
        }
    }
    return g;
}

void applyManifoldEmbedding(Dataset& ds, const FeatureGeometry& g,
                            float kappaH, float kappaS, float eps) {
    auto& C = gpu::Context::get();
    const int D = ds.D;
    const int dH = static_cast<int>(g.hyp.size());
    const int dS = static_cast<int>(g.sph.size());
    if (dH == 0 && dS == 0) return;

    const float maxNorm = 1.0f / std::sqrt(std::fabs(kappaH)) - eps;
    const int B = 8192;                       // events per GPU batch
    const int W = std::max(dH, dS);

    gpu::Buf in  = C.alloc(sizeof(float) * static_cast<size_t>(B) * W);
    gpu::Buf out = C.alloc(sizeof(float) * static_cast<size_t>(B) * W);
    gpu::Buf rad = C.alloc(sizeof(float) * B);

    // The projections are exactly those of the network layers, so the embedding
    // is driven through the same verified kernels rather than a second
    // CPU-side implementation that could drift from them.
    auto project = [&](const std::vector<int>& idx, const char* kernel, float mn, float ep) {
        const int d = static_cast<int>(idx.size());
        if (d == 0) return;
        for (long long off = 0; off < ds.N; off += B) {
            const int m = static_cast<int>(std::min<long long>(B, ds.N - off));

            float* hin = C.host(in);
            for (int b = 0; b < m; ++b) {
                const float* x = &ds.X[static_cast<size_t>(off + b) * D];
                for (int j = 0; j < d; ++j) hin[b * d + j] = x[idx[j]];
            }

            ProjP p{};
            p.B = static_cast<uint32_t>(m);
            p.ld = static_cast<uint32_t>(d);
            p.off = 0;
            p.dim = static_cast<uint32_t>(d);
            p.maxNorm = mn;
            p.eps = ep;

            C.begin();
            C.openSerial();
            C.dispatch1D(kernel, static_cast<uint32_t>(m), {in, out, rad, p});
            C.closeEncoder();
            C.commitAndWait();

            const float* hout = C.host(out);
            for (int b = 0; b < m; ++b) {
                float* x = &ds.X[static_cast<size_t>(off + b) * D];
                for (int j = 0; j < d; ++j) x[idx[j]] = hout[b * d + j];
            }
        }
    };

    project(g.hyp, "hyp_fwd", maxNorm, eps);
    project(g.sph, "sph_fwd", 1.0f, 1e-6f);

    C.release(in); C.release(out); C.release(rad);
    std::fprintf(stderr, "  curvature-aware embedding applied on GPU (kappaH=%.2f, kappaS=%+.2f)\n",
                 kappaH, kappaS);
}

} // namespace curvnet
