// Trainer.cxx
#include "Trainer.hpp"

#include <unistd.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <random>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>

namespace curvnet {

namespace {

// One staged batch: features, labels and the raw physics-inspired observables.
struct Staged {
    int B = 0;
    std::vector<float> X, Y, Q;
};

// A bounded ring of staged batches handed from the producer to the GPU thread.
class BatchQueue {
public:
    BatchQueue(int depth, int maxB, int D) : slots_(depth) {
        for (auto& s : slots_) {
            s.X.resize(static_cast<size_t>(maxB) * D);
            s.Y.resize(maxB);
            s.Q.resize(static_cast<size_t>(maxB) * kNQI);
        }
        for (int i = 0; i < depth; ++i) free_.push_back(i);
    }

    int acquireFree() {
        std::unique_lock<std::mutex> lk(m_);
        cvFree_.wait(lk, [&] { return !free_.empty() || stop_; });
        if (stop_) return -1;
        const int i = free_.front(); free_.pop_front();
        return i;
    }
    void publish(int i) {
        { std::lock_guard<std::mutex> lk(m_); ready_.push_back(i); }
        cvReady_.notify_one();
    }
    int acquireReady() {
        std::unique_lock<std::mutex> lk(m_);
        cvReady_.wait(lk, [&] { return !ready_.empty() || done_; });
        if (ready_.empty()) return -1;
        const int i = ready_.front(); ready_.pop_front();
        return i;
    }
    void recycle(int i) {
        { std::lock_guard<std::mutex> lk(m_); free_.push_back(i); }
        cvFree_.notify_one();
    }
    void finish() {
        { std::lock_guard<std::mutex> lk(m_); done_ = true; }
        cvReady_.notify_all();
    }
    void abort() {
        { std::lock_guard<std::mutex> lk(m_); stop_ = true; done_ = true; }
        cvFree_.notify_all(); cvReady_.notify_all();
    }
    Staged& slot(int i) { return slots_[i]; }

private:
    std::vector<Staged> slots_;
    std::deque<int> free_, ready_;
    std::mutex m_;
    std::condition_variable cvFree_, cvReady_;
    bool done_ = false, stop_ = false;
};

void gather(const Dataset& ds, const long long* idx, int B, Staged& out) {
    const int D = ds.D;
    out.B = B;
    for (int b = 0; b < B; ++b) {
        const long long e = idx[b];
        std::memcpy(&out.X[static_cast<size_t>(b) * D],
                    &ds.X[static_cast<size_t>(e) * D], sizeof(float) * D);
        std::memcpy(&out.Q[static_cast<size_t>(b) * kNQI],
                    &ds.Qraw[static_cast<size_t>(e) * kNQI], sizeof(float) * kNQI);
        out.Y[b] = ds.y[e];
    }
}

} // namespace

Trainer::Trainer(const Config& cfg, Dataset& ds, const SplitIndices& sp, Model& model)
    : cfg_(cfg), ds_(ds), sp_(sp), model_(model), trainIdx_(sp.train) {}

double Trainer::runEpoch(uint32_t epochSeed) {
    const int B = cfg_.train.batchSize;
    const int D = ds_.D;
    const long long nBatch = static_cast<long long>(trainIdx_.size()) / B;
    if (nBatch == 0) return 0.0;

    std::mt19937_64 rng(cfg_.train.seed ^ (static_cast<uint64_t>(epochSeed) << 32));
    std::shuffle(trainIdx_.begin(), trainIdx_.end(), rng);

    BatchQueue q(cfg_.train.stagingDepth, B, D);

    std::thread producer([&] {
        for (long long k = 0; k < nBatch; ++k) {
            const int slot = q.acquireFree();
            if (slot < 0) return;
            gather(ds_, &trainIdx_[static_cast<size_t>(k) * B], B, q.slot(slot));
            q.publish(slot);
        }
        q.finish();
    });

    double lossSum = 0.0;
    long long seen = 0;
    for (long long k = 0; k < nBatch; ++k) {
        const int slot = q.acquireReady();
        if (slot < 0) break;
        Staged& s = q.slot(slot);

        std::memcpy(model_.inputPtr(), s.X.data(), sizeof(float) * static_cast<size_t>(B) * D);
        std::memcpy(model_.labelPtr(), s.Y.data(), sizeof(float) * B);
        std::memcpy(model_.qrawPtr(),  s.Q.data(), sizeof(float) * static_cast<size_t>(B) * kNQI);
        q.recycle(slot);

        const uint32_t seed = epochSeed * 2654435761u + static_cast<uint32_t>(k);
        lossSum += model_.forward(B, /*training=*/true, seed);
        model_.backward(B);
        model_.step(cfg_.train.lr);
        ++seen;

        // Carriage-return progress only makes sense on a terminal; in a log file
        // it would leave one enormous line per epoch.
        static const bool tty = isatty(fileno(stderr)) != 0;
        if (tty && (k % 64) == 0)
            std::fprintf(stderr, "\r    batch %lld/%lld  loss %.5f    ", k, nBatch, lossSum / seen);
    }
    q.abort();
    producer.join();
    if (isatty(fileno(stderr))) std::fprintf(stderr, "\r%50s\r", "");
    return seen ? lossSum / seen : 0.0;
}

void Trainer::score(const std::vector<long long>& idx,
                    std::vector<float>& outScore,
                    std::vector<float>& outLabel,
                    std::vector<float>& outWeight) const {
    const int B = cfg_.train.batchSize;
    const int D = ds_.D;
    const long long n = static_cast<long long>(idx.size());

    outScore.resize(n); outLabel.resize(n); outWeight.resize(n);

    Staged s;
    s.X.resize(static_cast<size_t>(B) * D);
    s.Y.resize(B);
    s.Q.resize(static_cast<size_t>(B) * kNQI);

    for (long long off = 0; off < n; off += B) {
        const int m = static_cast<int>(std::min<long long>(B, n - off));
        gather(ds_, &idx[off], m, s);

        std::memcpy(model_.inputPtr(), s.X.data(), sizeof(float) * static_cast<size_t>(m) * D);
        std::memcpy(model_.labelPtr(), s.Y.data(), sizeof(float) * m);
        std::memcpy(model_.qrawPtr(),  s.Q.data(), sizeof(float) * static_cast<size_t>(m) * kNQI);

        model_.predict(m);
        const float* p = model_.probPtr();
        for (int b = 0; b < m; ++b) {
            outScore[off + b]  = p[b];
            outLabel[off + b]  = ds_.y[idx[off + b]];
            outWeight[off + b] = ds_.w[idx[off + b]];
        }
    }
}

EpochReport Trainer::run() {
    // Rebalance the ~2.5% signal fraction.
    if (cfg_.train.classWeights) {
        long long nPos, nNeg;
        classCounts(ds_, sp_.train, nPos, nNeg);
        const double N = static_cast<double>(nPos + nNeg);
        wPos_ = static_cast<float>(N / (2.0 * nPos));
        wNeg_ = static_cast<float>(N / (2.0 * nNeg));
        model_.setClassWeights(wPos_, wNeg_);
        std::fprintf(stderr, "  class weights : signal %.3f  background %.3f\n",
                     N / (2.0 * nPos), N / (2.0 * nNeg));
    }

    EpochReport best;
    best.val.auc = -1.0;
    int sinceImprove = 0;

    // Held-out validation loss, for the overfitting diagnostic. Computed with the
    // same class weights as training so the two curves are directly comparable.
    auto weightedBce = [&](const std::vector<float>& s, const std::vector<float>& y) {
        double acc = 0.0;
        for (size_t i = 0; i < s.size(); ++i) {
            const double p = std::min(std::max(static_cast<double>(s[i]), 1e-7), 1.0 - 1e-7);
            const double t = y[i] > 0.5f ? 1.0 : 0.0;
            const double w = y[i] > 0.5f ? wPos_ : wNeg_;
            acc += -w * (t * std::log(p) + (1.0 - t) * std::log(1.0 - p));
        }
        return s.empty() ? 0.0 : acc / s.size();
    };

    std::vector<float> sc, lb, wt;
    for (int ep = 1; ep <= cfg_.train.maxEpochs; ++ep) {
        const auto t0 = std::chrono::steady_clock::now();
        const double loss = runEpoch(static_cast<uint32_t>(ep));

        score(sp_.val, sc, lb, wt);
        const RocResult r = evaluate(sc, lb);
        const double vloss = weightedBce(sc, lb);
        const double secs = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();

        hist_.push_back({ep, loss, vloss, r.auc, r.aucPR, secs});
        std::fprintf(stderr,
                     "  epoch %3d  train %.5f  val %.5f  val AUC %.4f  val PR %.4f  %.1fs\n",
                     ep, loss, vloss, r.auc, r.aucPR, secs);

        if (r.auc > best.val.auc) {
            best.epoch = ep; best.trainLoss = loss; best.val = r; best.seconds = secs;
            sinceImprove = 0;
            model_.save(cfg_.train.checkpoint);
        } else if (++sinceImprove >= cfg_.train.patience) {
            std::fprintf(stderr, "  early stop: no validation AUC improvement for %d epochs\n",
                         sinceImprove);
            break;
        }
    }

    if (!model_.load(cfg_.train.checkpoint))
        std::fprintf(stderr, "  warning: could not reload best checkpoint\n");

    // The test split is used exactly here, once, on the already-selected model.
    score(sp_.test, sc, lb, wt);
    best.test = evaluate(sc, lb);
    return best;
}

} // namespace curvnet
