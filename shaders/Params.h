// Params.h — kernel parameter blocks shared verbatim between C++ and Metal.
//
// This file is #included by the C++ side and textually prepended to the Metal
// source at run time, so the two views of every struct can never drift apart.
#ifndef CURVNET_PARAMS_H
#define CURVNET_PARAMS_H

#ifndef __METAL_VERSION__
typedef unsigned int uint;
#endif

// A dense layer over a row-range of a shared weight matrix.
//   Y[b*ldY + offY + o] = sum_i X[b*ldX + i] * W[(offW + o)*In + i] + bias[offY + o]
struct LinP {
    uint B, In, Out;
    uint ldX, ldY;
    uint offW, offY;
    uint useBias;      // 0 => skip the bias term
    uint accumulate;   // 0 => overwrite Y, 1 => add into Y
};

// A manifold projection acting on the column range [off, off+dim) of a matrix
// whose row stride is ld.
struct ProjP {
    uint  B, ld, off, dim;
    float maxNorm;     // Poincare-ball radius (hyperbolic only)
    float eps;
};

// Batch normalisation over the column range [off, off+dim).
struct BNP {
    uint  B, ld, off, dim;
    float eps;
    float momentum;    // running-statistics update rate
    uint  training;    // 0 => use running statistics
};

// Physics-inspired enhancement injected into the hyperbolic and spherical blocks.
struct EnhP {
    uint  B, ld;
    uint  offH, dimH;
    uint  offS, dimS;
    float lam;         // layer-decayed lambda_VBF
    float scaleH, scaleS;
};

struct DropP {
    uint  B, ld, off, dim;
    float p, scale;
    uint  seed;
};

struct LossP {
    uint  B;
    float wPos, wNeg;
    float norm;        // 1 / sum-of-weights, so the gradient is a proper mean
};

struct AdamP {
    uint  n;
    float lr, b1, b2, eps, wd;
    float bc1, bc2;    // bias-correction denominators
    float gscale;      // global gradient-clipping scale
};

// Gradient-boosted trees.
struct TreeP {
    uint  N, D, nBins;
    uint  depth, nTrees;
    uint  nodesPerTree, leavesPerTree;
    uint  seed;
    float bagFrac;
    float base;
};

struct EltP {
    uint  n, ld, off, dim, B;
    float a;
};

#endif // CURVNET_PARAMS_H
