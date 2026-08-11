# CurvNet

A curvature-aware, concurrent product-manifold classifier for H→ZZ→4ℓ, written in
C++17 + ROOT with all network mathematics running on the Mac's Metal GPU.

Built from the study in `../apssamp.pdf` ("Curvature-Aware Deep Learning for
Vector Boson Fusion") against the ML_INFN reduced ntuples in `../4e/` and `../4mu/`.

It is a classifier first (VBF Higgs against ggH / ZZ / WH), with a discovery
significance scan built on top of the trained score.

---

## 1. Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8
```

```bash
./build/curvnet gradcheck
```

```bash
./build/curvnet train --data .. --epochs 150
```

`--data` points at the directory containing `4e/` and `4mu/`; from inside
`CurvNet/` that is `..`. Run `./build/curvnet --help` for the full option list.

Modes:

| mode | what it does |
|---|---|
| `gradcheck` | verifies every analytic gradient against central finite differences |
| `features` | per-feature separation power and univariate AUC |
| `train` | trains the network, then reports a significance scan |
| `significance` | reloads a checkpoint and scans only |
| `bdt` | trains TMVA gradient-boosted decision trees on the same splits |
| `compare` | overlays saved models on one set of axes |

A full design note and user manual is in [`note/curvnet.pdf`](note/curvnet.pdf)
(build it with `cd note && pdflatex curvnet.tex`).

---

## 2. Dataset

The reference study's event counts are reproduced exactly by the **4mu** channel
with ttH excluded:

| process | entries | role |
|---|---:|---|
| VBF H→ZZ→4ℓ | 24,867 | signal |
| ggH H→ZZ→4ℓ | 134,682 | background |
| ZZ→4ℓ | 817,660 | background |
| WH H→ZZ→4ℓ | 20,934 | background |
| **total** | **998,143** | 2.49 % signal |

That is the default (`--channel 4mu`, ttH off). `--with-tth` and `--channel 4e`
are available; the 4e channel has 595,376 entries.

Tree: `HZZ4LeptonsAnalysisReduced`. The 23 kinematic inputs are `f_massjj`,
`f_deltajj`, `f_mass4l`, `f_Z1mass`, `f_Z2mass`, the four leptons' (pT, η, φ) and
the two jets' (pT, η, φ).

### Sentinel values — important

Jet variables are set to **−999** when the jet does not exist. This is not rare:

| | `f_massjj == −999` | fraction |
|---|---:|---:|
| VBF (signal) | 10,607 / 24,867 | 43 % |
| ZZ (background) | 736,652 / 817,660 | **90 %** |

Feeding −999 into a standardiser destroys the scale of `massjj`, `deltajj` and
the jet kinematics, and hands the network a trivial "does a dijet exist"
shortcut disguised as a mass measurement. Worse, it corrupts the engineered
features: `tanh(−999/500) → −1`, so the VBF-coherence observable 𝒞_VBF returns a
large *positive* value for events with no jets at all.

Default policy (`--sentinel indicator`): sentinel jet quantities are set to 0,
𝒞_VBF and the hierarchy measure's TeV scale are set to 0 (no dijet ⇒ no VBF
topology, which is the physically correct statement), and two explicit boolean
features `has_jet1`, `has_jet2` are appended. The jet-multiplicity information is
kept — it is genuinely discriminating — but it is represented honestly instead of
leaking through a mass variable.

`--sentinel raw` reproduces the original ingestion for comparison.

Input dimension is therefore 23 + 5 + 2 = **30** by default (28 with `raw`).

---

## 3. Architecture

### Product manifold layer

Each hidden layer splits its output into three blocks with their own weight
matrices, following ℳ = 𝓔^{d_E} × ℋ^{d_H} × 𝓢^{d_S}:

```
z = W_E x ⊕ W_H x ⊕ W_S x + b            (one matrix, three row ranges)
z ← z + tanh(W_e x) · λ_l · q_enh        (physics-inspired enhancement)
z ← BatchNorm(z)
a = ReLU(z_E) ⊕ P_H(z_H) ⊕ P_S(z_S)      (geometric activation)
a_E ← Dropout(a_E)
```

with

- **hyperbolic** P_H(z) = tanh(2‖z‖/s) · s · z/‖z‖, s = 1/√|κ_H| − ε, κ_H = −1.5
- **spherical** P_S(z) = z/‖z‖, κ_S = +1.0

Defaults: layer splits `[24,28,16]` then `[16,16,16]`, output 48→1, **11,010
parameters**.

### Two deliberate departures from the paper's text

The paper specifies batch normalisation and dropout but not where they sit
relative to the manifold maps. Both natural readings are not equivalent, and one
of them destroys the geometry:

1. **Normalisation runs *before* projection.** Batch-norm rescales each column
   across the batch. Applied *after* the spherical map it would immediately break
   the unit-norm constraint that the map exists to impose, and would push
   hyperbolic points back outside the Poincaré ball. Normalising in the ambient
   (tangent) space and then mapping onto the manifold keeps every layer output
   genuinely on ℳ.

2. **ReLU and dropout act on the Euclidean block only.** Rectifying a point on a
   sphere collapses it into the positive orthant; zeroing coordinates of a unit
   vector de-normalises it. The curved blocks get their nonlinearity from the
   projections themselves, which is what makes them curvature-aware in the first
   place. `b0`'s gradient being exactly zero in the gradient check is a
   consequence of (1) — batch norm subtracts the mean, so the bias immediately
   before it is mathematically redundant.

Both are documented here rather than silently chosen; `--sentinel raw` and
`--lambda 0` let you strip the other deviations back out for comparison.

### Physics-inspired features

All five observables of Sec. II B are implemented from the published equations:
ℰ_p (Eq. 7–10), 𝒞_Ω (Eq. 11–13), 𝒮_m (Eq. 14–17), 𝒞_VBF (Eq. 18–21), ℋ (Eq. 22–28).

They feed the network as ordinary inputs *and* drive the attention gate:

```
α = softmax(0.5 · θ)            θ ∈ R^5, learnable
q_enh = Σ_i α_i · g_i · q_i     g = (1.0, 1.0, 0.5, 2.0, 1.0)
λ_l = λ_0 · 0.5^l               λ_0 = 0.005 (--lambda)
```

routed at full strength to the hyperbolic block, ×0.1 to the spherical block, and
not at all to the Euclidean block.

`./build/curvnet features` reproduces the paper's Table III closely — 𝒞_Ω
0.533/0.494 (paper 0.533/0.474), 𝒮_m signal 0.4226 (paper 0.425), ℋ 0.2068/0.2028
(paper 0.208/0.209).

Two discrepancies worth knowing about:

- **ℰ_p** comes out at ≈0.75 here versus the paper's quoted mean of 0.171. Since
  ℰ_p = 0.7·H + 0.3·tanh(10C) with the normalised Shannon entropy H ∈ [0,1], and
  four-lepton events sit at H ≈ 0.87, a mean of 0.171 is not reachable from
  Eq. (10) as printed. This implementation follows the published equation.
- The paper's Table III "Separation S" column is numerically just |μ_s − μ_b|,
  not the ratio defined in Eq. (29). `features` prints the Eq. (5) ratio, which
  is why its numbers are larger.

---

## 4. Concurrency

Three independent levels, each matched to a real dependency structure:

1. **Ingestion.** The entry ranges of all four files are cut into ~20k-entry
   shards and consumed by a thread pool (one `TFile` handle per thread, under
   `ROOT::EnableThreadSafety`). Destination rows are pre-assigned, so workers
   write disjoint memory with no locking; the finiteness filter marks rows and a
   single compaction pass follows the join.

2. **Batch staging.** A producer thread performs the random gather of upcoming
   batches into a bounded ring of staging buffers while the GPU works on the
   current one, keeping the cache-hostile scattered reads off the critical path.

3. **GPU dispatch.** The three manifold branches are data-independent and write
   disjoint column ranges, so their matrix products are encoded into one
   `MTLDispatchTypeConcurrent` encoder and allowed to overlap — and likewise for
   the three projections, and for their three backward kernels. AdamW updates
   across all 13 parameter tensors are also dispatched concurrently.

---

## 5. Metal implementation notes

- **Shaders compile at run time** from `shaders/kernels.metal` via
  `newLibraryWithSource:`. The offline `metal` compiler is an optional Xcode
  component (`xcodebuild -downloadComponent MetalToolchain`) and is absent on
  this machine; the runtime compiler ships with the OS, so there is no build
  dependency on it. `shaders/Params.h` is textually prepended to the source and
  `#include`d by the C++ side, so the two views of every parameter struct cannot
  drift apart.
- **Unified memory.** Every buffer is `MTLResourceStorageModeShared`, so
  `Context::host()` returns a directly addressable CPU pointer. There are no
  staging copies and no explicit transfers anywhere in the codebase.
- Forward and backward run entirely in kernels. The gradient global-norm needed
  for clipping is reduced on the CPU — with 11k parameters in shared memory this
  is a plain read costing nothing, and it avoids an atomic reduction. The AdamW
  update itself is a GPU kernel.
- `fastMathEnabled` is off so gradient checks are reproducible.

---

## 6. Gradient verification

`./build/curvnet gradcheck` builds a small but structurally complete network
(both curvatures, batch norm, enhancement, all 13 parameter tensors) and compares
every analytic gradient with central finite differences.

The backward passes for the manifold maps are hand-derived. With P(z) = φ(r)z,
r = ‖z‖:

- hyperbolic: φ(r) = s·tanh(2r/s)/r, and
  ∂L/∂z = φ·g + φ′(r)·(g·z)·z/r with φ′(r) = [2r·sech²(2r/s) − s·tanh(2r/s)]/r²
- spherical: ∂L/∂z = g/r − (g·z)·z/r³

Current result: **worst relative error 1.5×10⁻³ across all 13 tensors — PASS.**

The check adapts its step size per tensor. Differencing a float32 loss resolves
changes no smaller than ~10⁻⁷, so tensors with small gradients need a wider step;
without this the check reports spurious failures that are pure quantisation noise
rather than gradient errors.

---

## 7. Discovery significance

The trained score feeds an Asimov scan. With no background systematic this is the
familiar

    Z = sqrt( 2[(s+b)·ln(1+s/b) − s] )

and with `--syst` it uses the Gaussian-constrained-nuisance form of Cowan,
Cranmer, Gross & Vitells (2011), Eq. 20. The scan walks the ranked test-set
events and reports S, B, ε_S, ε_B and Z at each working point, flagging the best.

**Normalisation is yours to set.** `f_weight` is the stored generator weight; the
code multiplies it by `--lumi-scale` (default 1) and reports the resulting
inclusive S and B so you can see exactly what you are working with. Set
`--lumi-scale` so those yields match your target luminosity before quoting a Z.
The *relative* gain from cutting on the classifier is invariant to this choice;
the absolute Z is not.

---

## 8. Results

Full 4mu dataset, 748,607 train / 249,536 test, defaults throughout, Apple M3 Pro
(14-core GPU): **~1.4 s per epoch**, early-stopped at epoch 87 with the best model
at epoch 67.

| | this implementation | reference study |
|---|---:|---:|
| AUC-ROC | **0.9719** | 0.9477 |
| AUC-PR | **0.5505** | 0.3636 |
| accuracy | 0.8852 | 0.8416 |
| recall | 0.9522 | 0.9234 |
| parameters | 11,010 | 10,182 |
| training time | ~120 s (87 epochs) | 87.7 s |

The gap is not evidence of a better architecture — most of it is the sentinel
handling of Sec. 2. Representing "no dijet" as an explicit flag instead of as
m_jj = −999 GeV both removes a corrupted feature scale and gives the network the
jet-multiplicity information in a form it can use cleanly. Run with
`--sentinel raw` to reproduce the original ingestion and separate the two effects.

### Train / validation / test

The split is **three-way and stratified**, so the 2.49 % signal fraction is
identical in each part:

| split | fraction | events | role |
|---|---:|---:|---|
| train | 60 % | 598,887 | gradient updates |
| validation | 15 % | 149,721 | early stopping and model selection |
| test | 25 % | 249,535 | evaluated once, on the selected model |

This matters: selecting the epoch on the same split you then quote biases that
number, because the maximum of a noisy quantity over ~100 epochs is not an
unbiased estimate of it. Standardisation constants are fitted on the training
split only. The reported test AUC lands slightly *below* the validation AUC that
selected the model — which is what an honest held-out estimate looks like.

### Benchmarks — all models curvature-aware, all on GPU

Every model sees the **same curvature-aware embedded features**, the same splits
and the same class weights, and every one runs on the Metal GPU.

| model | geometry | params | AUC-ROC | AUC-PR | time |
|---|---|---:|---:|---:|---:|
| QE-PM manifold | manifold, 2 layers | 11,010 | 0.9701 | **0.5365** | 98 s |
| Deep manifold DNN | manifold, 4 layers | 48,454 | 0.9699 | 0.5318 | 142 s |
| GBDT (Metal) | manifold inputs | 400 trees | 0.9700 | 0.5306 | **9.7 s** |
| *flat control, shallow* | flat | 11,010 | 0.9700 | 0.5301 | 63 s |
| *flat control, deep* | flat | 48,454 | **0.9705** | 0.5339 | 155 s |

**They are all the same** — 0.0006 spread in AUC-ROC. Curvature doesn't beat flat,
four layers don't beat two, and a network doesn't beat trees. The problem is
saturated at this feature set.

**The trees are 14× faster** — 9.7 s versus 98–155 s for the networks, and versus
136 s for the same ensemble in TMVA on the CPU.

### Does the curvature-aware embedding help? No.

`--no-embed` isolates it:

| model | AUC-ROC embedded | raw | AUC-PR embedded | raw |
|---|---:|---:|---:|---:|
| QE-PM manifold | 0.9701 | **0.9713** | 0.5365 | **0.5505** |
| GBDT (Metal) | 0.9700 | **0.9715** | 0.5306 | **0.5477** |

It costs ~0.0014 AUC-ROC consistently, for a network *and* a tree ensemble. Two
structural reasons:

- **The spherical projection deletes a meaningful magnitude.** Normalising the
  13-dim angular block keeps only direction — but `deltajj` lives in that block,
  and the *size* of the rapidity gap is the second-strongest discriminant in the
  problem.
- **The hyperbolic projection compresses the hierarchy it was meant to represent.**
  The `tanh` saturates, squashing the high-`massjj` tail — exactly the VBF-enriched
  region — toward the ball boundary.

Making every model curvature-aware makes the comparison architecture-neutral,
which is what it is for. It does not make them better.

### The GPU GBDT

Histogram-based gradient boosting written directly in Metal (`src/GpuBdt.cxx` +
kernels): 64 quantile bins, per-(node,feature,bin) gradient/hessian histograms via
device atomics, split search on CPU over the small histogram, partition and
scoring back on GPU. Rows subsampled per tree; ensemble truncated at its
validation optimum.

Cross-checked against TMVA twice: 0.8907 vs 0.8897 on a 30k subset, 0.9715 vs
0.9714 on the full set. `curvnet bdt-tmva` keeps the CPU path available.

| model | invocation |
|---|---|
| QE-PM | `--arch qe-pm` (default) |
| PM | `--arch pm` |
| Deep manifold | `--arch dnn` |
| flat controls | `--arch euclidean` / `--arch flat` |
| GBDT (GPU) | mode `bdt` |
| GBDT (TMVA/CPU) | mode `bdt-tmva` |

```bash
./build/curvnet train --data .. --arch qe-pm --scores sc_qepm.root --label "QE-PM"
./build/curvnet bdt   --data ..              --scores sc_gbdt.root --label "GBDT (Metal)"
./build/curvnet compare --compare sc_qepm.root --compare sc_gbdt.root --plots curvnet
```

### Plots

All output goes to `plots/`, at 2× canvas size for Retina. Per run: input
features, network diagram, training curves, performance summary, the shared
feature geometry, and (for `bdt`) the trees, feature importance and boosting
trace. `compare` adds the model overlay and the per-method significance and
likelihood-ratio panels.

### Ablation

`--arch` selects the three architectures the study compares, at fixed width and
identical parameter count (11,010), 60 epochs, one seed:

```bash
for A in euclidean pm qe-pm; do ./build/curvnet train --data .. --arch $A --epochs 60; done
```

| architecture | AUC-ROC | AUC-PR | accuracy | recall |
|---|---:|---:|---:|---:|
| Euclidean (`euclidean`) | 0.9716 | 0.5483 | 0.8965 | 0.9365 |
| product manifold (`pm`) | **0.9719** | **0.5517** | 0.8851 | 0.9511 |
| + physics attention (`qe-pm`) | 0.9718 | 0.5511 | 0.8798 | 0.9572 |

Read this cautiously. The product manifold comes out ahead of the Euclidean
baseline on both AUCs, which is the direction the study reports — but by **+0.0003
AUC-ROC (+0.03 %)**, an order of magnitude smaller than the paper's +0.31 %, and
the attention enhancement does not improve on the plain manifold at all here
(−0.0001).

Differences of this size cannot be resolved by a single seed. Treating them as
real would require repeating each configuration over several `--seed` values and
comparing the spread against the gap; on the evidence of one run each, the honest
statement is that all three architectures perform the same on this dataset, and
that the large gain over the published numbers comes from the sentinel handling
rather than from the geometry.

`--no-qi` additionally drops the five engineered observables, isolating their
contribution from that of the geometry.

---

## 9. Plots

`--plots PREFIX` writes `PREFIX.pdf`, `PREFIX.png` and `PREFIX.root` (every
histogram, graph and the canvas itself, for further interactive work). All
graphics are ROOT, in batch mode.

```bash
./build/curvnet significance --data .. --ckpt curvnet_pm.bin --plots curvnet_summary
```

Six panels: ROC, precision-recall against the 2.49 % prior, classifier output for
signal vs total background, output broken down by process, signal and background
efficiency against the cut, and the Asimov Z scan with the best working point
marked.

Two things the plots make visible that the scalar metrics hide:

- **The residual background is Higgs, not ZZ.** In the by-process panel, ZZ→4ℓ
  collapses to the far left while ggH and WH extend well into the signal region.
  The classifier separates VBF from the continuum almost perfectly and from other
  Higgs production only partially — which is the physically expected outcome,
  since ggH and WH differ from VBF in jet topology rather than in the 4ℓ system.
- **The significance optimum is at the scan boundary**, not an interior maximum:
  Z is still climbing where the scan stops because `minBkg` refuses to evaluate
  bins below 0.5 expected background events. The panel labels this in red and the
  console prints a matching warning. With B ≈ 0.5 the Asimov approximation is
  outside its regime, so that Z should not be quoted as a result — set
  `--lumi-scale` to realistic yields first.

---

## 10. Layout

```
include/Config.hpp    hyperparameters, manifold splits, process list
include/Data.hpp      dataset, raw event, engineered features
include/Metal.hpp     pure-C++ facade over the Metal compute stack
include/Net.hpp       product-manifold model
include/Trainer.hpp   training loop
include/Metrics.hpp   ROC/PR, Asimov significance
src/Data.cxx          concurrent ingestion + the five physics-inspired features
src/Metal.mm          Objective-C++ Metal implementation
src/Net.cxx           forward, backward, AdamW, gradient check
src/Trainer.cxx       staging pipeline and epoch loop
src/Metrics.cxx       metric and significance implementations
src/Plots.cxx         ROOT diagnostic plots
src/main.cxx          CLI
shaders/Params.h      parameter blocks shared by C++ and Metal
shaders/kernels.metal all compute kernels
```
