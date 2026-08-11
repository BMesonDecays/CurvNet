// Plots.cxx — ROOT diagnostics for the trained classifier.
#include "Plots.hpp"
#include "Metrics.hpp"
#include "Trainer.hpp"
#include "Scores.hpp"
#include <TSystem.h>
#include <TEllipse.h>

#include <TFile.h>
#include <TCanvas.h>
#include <TGraph.h>
#include <TH1D.h>
#include <THStack.h>
#include <TLegend.h>
#include <TLatex.h>
#include <TLine.h>
#include <TStyle.h>
#include <TROOT.h>
#include <TColor.h>
#include <TEllipse.h>
#include <TBox.h>
#include <TMarker.h>

#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <memory>

namespace curvnet {

namespace {

// A restrained palette: signal in a warm tone, the three backgrounds in cool ones.
const int kColSig  = kRed + 1;
const int kColBkg  = kAzure + 2;
const int kProcCol[5] = {kRed + 1, kOrange + 7, kAzure + 2, kGreen + 2, kViolet + 1};

void styleAxes(TH1* h, const char* x, const char* y) {
    h->GetXaxis()->SetTitle(x);
    h->GetYaxis()->SetTitle(y);
    h->GetXaxis()->SetTitleSize(0.048);
    h->GetYaxis()->SetTitleSize(0.048);
    h->GetXaxis()->SetLabelSize(0.042);
    h->GetYaxis()->SetLabelSize(0.042);
    h->GetYaxis()->SetTitleOffset(1.35);
    h->SetStats(0);
}

void styleAxes(TGraph* g, const char* x, const char* y) {
    g->GetXaxis()->SetTitle(x);
    g->GetYaxis()->SetTitle(y);
    g->GetXaxis()->SetTitleSize(0.048);
    g->GetYaxis()->SetTitleSize(0.048);
    g->GetXaxis()->SetLabelSize(0.042);
    g->GetYaxis()->SetLabelSize(0.042);
    g->GetYaxis()->SetTitleOffset(1.35);
}

// Every canvas is created at twice the nominal size so the rasterised PNG is
// sharp on a Retina display; font and line sizes are relative, so nothing else
// needs to change.
constexpr double kHiDPI = 2.0;
inline int px(double v) { return static_cast<int>(v * kHiDPI); }

// All output goes to a plots/ directory next to the given prefix.
std::string outPath(const std::string& prefix, const std::string& suffix) {
    const size_t slash = prefix.find_last_of('/');
    const std::string dir = (slash == std::string::npos) ? "plots"
                                                         : prefix.substr(0, slash) + "/plots";
    const std::string base = (slash == std::string::npos) ? prefix : prefix.substr(slash + 1);
    gSystem->mkdir(dir.c_str(), kTRUE);
    return dir + "/" + base + suffix;
}

void panelTitle(const char* text, double x = 0.13) {
    TLatex* l = new TLatex();
    l->SetNDC();
    l->SetTextFont(42);
    l->SetTextSize(0.050);
    l->DrawLatex(x, 0.935, text);
}

} // namespace

void makePlots(const Config& cfg,
               const Dataset& ds,
               const std::vector<long long>& idx,
               const std::vector<float>& score,
               double lumiScale,
               const std::string& prefix) {
    gROOT->SetBatch(kTRUE);
    gStyle->SetOptStat(0);
    gStyle->SetPadTickX(1);
    gStyle->SetPadTickY(1);
    gStyle->SetFrameLineWidth(2);
    gStyle->SetPadLeftMargin(0.15);
    gStyle->SetPadBottomMargin(0.13);
    gStyle->SetPadTopMargin(0.08);
    gStyle->SetPadRightMargin(0.05);
    gStyle->SetTitleFont(42, "xyz");
    gStyle->SetLabelFont(42, "xyz");
    gStyle->SetLegendBorderSize(0);
    gStyle->SetLegendFont(42);
    gStyle->SetLegendTextSize(0.040);

    const auto procs = processList(cfg.data);
    const size_t n = idx.size();

    std::vector<float> label(n), weight(n);
    std::vector<int>   proc(n);
    for (size_t i = 0; i < n; ++i) {
        label[i]  = ds.y[idx[i]];
        weight[i] = static_cast<float>(ds.w[idx[i]] * lumiScale);
        proc[i]   = ds.proc[idx[i]];
    }

    const RocResult roc = evaluate(score, label);

    // ---- ranking-derived curves -------------------------------------------
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });

    double P = 0.0, N = 0.0;
    for (float y : label) (y > 0.5f ? P : N) += 1.0;

    // Downsample to keep the vector graphics light.
    const size_t stride = std::max<size_t>(1, n / 2000);
    std::vector<double> vFpr, vTpr, vRec, vPrec, vCut, vEffS, vEffB;
    vFpr.push_back(0.0); vTpr.push_back(0.0);

    double tp = 0.0, fp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        (label[order[i]] > 0.5f ? tp : fp) += 1.0;
        if ((i + 1) % stride && i + 1 != n) continue;
        vFpr.push_back(fp / N);
        vTpr.push_back(tp / P);
        vRec.push_back(tp / P);
        vPrec.push_back(tp / (tp + fp));
        vCut.push_back(score[order[i]]);
        vEffS.push_back(tp / P);
        vEffB.push_back(fp / N);
    }

    auto gRoc = std::make_unique<TGraph>(static_cast<int>(vFpr.size()), vFpr.data(), vTpr.data());
    auto gPr  = std::make_unique<TGraph>(static_cast<int>(vRec.size()), vRec.data(), vPrec.data());
    auto gEffS = std::make_unique<TGraph>(static_cast<int>(vCut.size()), vCut.data(), vEffS.data());
    auto gEffB = std::make_unique<TGraph>(static_cast<int>(vCut.size()), vCut.data(), vEffB.data());

    // ---- score distributions ----------------------------------------------
    const int nb = 50;
    auto hSig = std::make_unique<TH1D>("hSig", "", nb, 0.0, 1.0);
    auto hBkg = std::make_unique<TH1D>("hBkg", "", nb, 0.0, 1.0);
    std::vector<std::unique_ptr<TH1D>> hProc;
    for (size_t p = 0; p < procs.size(); ++p)
        hProc.push_back(std::make_unique<TH1D>(Form("hProc%zu", p), "", nb, 0.0, 1.0));

    for (size_t i = 0; i < n; ++i) {
        (label[i] > 0.5f ? hSig : hBkg)->Fill(score[i]);
        if (proc[i] >= 0) hProc[proc[i]]->Fill(score[i], weight[i]);
    }

    // ---- significance scan -------------------------------------------------
    const auto scan = significanceScan(score, label, weight,
                                       cfg.sig.scanPoints, cfg.sig.bkgSyst, cfg.sig.minBkg);
    std::vector<double> zCut, zVal;
    const SigPoint* best = scan.empty() ? nullptr : &scan[0];
    for (const auto& p : scan) {
        zCut.push_back(p.threshold);
        zVal.push_back(p.Z);
        if (p.Z > best->Z) best = &p;
    }
    auto gZ = std::make_unique<TGraph>(static_cast<int>(zCut.size()), zCut.data(), zVal.data());

    // ---- canvas ------------------------------------------------------------
    TCanvas c("summary", "CurvNet summary", px(1800), px(1100));
    c.Divide(3, 2);

    // (1) ROC
    c.cd(1);
    gRoc->SetLineColor(kColSig);
    gRoc->SetLineWidth(3);
    gRoc->SetTitle("");
    gRoc->Draw("AL");
    styleAxes(gRoc.get(), "false positive rate", "true positive rate");
    gRoc->GetXaxis()->SetLimits(0.0, 1.0);
    gRoc->GetHistogram()->SetMinimum(0.0);
    gRoc->GetHistogram()->SetMaximum(1.0);
    { TLine* d = new TLine(0, 0, 1, 1); d->SetLineStyle(2); d->SetLineColor(kGray + 2); d->Draw(); }
    {
        TLegend* lg = new TLegend(0.34, 0.16, 0.94, 0.30);
        lg->AddEntry(gRoc.get(), Form("AUC = %.4f", roc.auc), "l");
        lg->SetFillStyle(0);
        lg->SetTextSize(0.040);
        lg->Draw();
    }
    panelTitle("ROC");

    // (2) precision-recall
    c.cd(2);
    gPr->SetLineColor(kColSig);
    gPr->SetLineWidth(3);
    gPr->SetTitle("");
    gPr->Draw("AL");
    styleAxes(gPr.get(), "recall (signal efficiency)", "precision (purity)");
    gPr->GetXaxis()->SetLimits(0.0, 1.0);
    gPr->GetHistogram()->SetMinimum(0.0);
    gPr->GetHistogram()->SetMaximum(1.0);
    {
        const double prior = P / (P + N);
        TLine* d = new TLine(0, prior, 1, prior);
        d->SetLineStyle(2); d->SetLineColor(kGray + 2); d->Draw();
        TLegend* lg = new TLegend(0.40, 0.74, 0.93, 0.88);
        lg->AddEntry(gPr.get(), Form("AUC-PR = %.4f", roc.aucPR), "l");
        lg->AddEntry(d, Form("prior = %.4f", prior), "l");
        lg->SetFillStyle(0);
        lg->SetTextSize(0.040);
        lg->Draw();
    }
    panelTitle("Precision - recall");

    // (3) classifier output, signal vs background (shape comparison)
    c.cd(3);
    gPad->SetLogy();
    if (hSig->Integral() > 0) hSig->Scale(1.0 / hSig->Integral());
    if (hBkg->Integral() > 0) hBkg->Scale(1.0 / hBkg->Integral());
    hSig->Smooth(1);
    hBkg->Smooth(1);
    hBkg->SetLineColor(kColBkg); hBkg->SetLineWidth(3);
    hBkg->SetFillColorAlpha(kColBkg, 0.25);
    hSig->SetLineColor(kColSig); hSig->SetLineWidth(3);
    hSig->SetFillColorAlpha(kColSig, 0.25);
    styleAxes(hBkg.get(), "classifier output", "normalised entries");
    hBkg->SetMaximum(30.0);              // headroom for the legend
    hBkg->SetMinimum(1e-5);
    hBkg->Draw("HIST");
    hSig->Draw("HIST SAME");
    {
        TLegend* lg = new TLegend(0.40, 0.70, 0.955, 0.875);
        lg->AddEntry(hSig.get(), "VBF signal", "f");
        lg->AddEntry(hBkg.get(), "total background", "f");
        lg->SetFillStyle(0);
        lg->SetTextSize(0.040);
        lg->Draw();
    }
    panelTitle("Classifier output");

    // (4) per-process shapes
    c.cd(4);
    gPad->SetLogy();
    TLegend* lg4 = new TLegend(0.36, 0.635, 0.955, 0.875);
    lg4->SetFillStyle(0);
    lg4->SetTextSize(0.040);
    double ymax = 0.0;
    for (size_t p = 0; p < procs.size(); ++p) {
        if (hProc[p]->Integral() > 0) hProc[p]->Scale(1.0 / hProc[p]->Integral());
        hProc[p]->Smooth(1);
        ymax = std::max(ymax, hProc[p]->GetMaximum());
    }
    for (size_t p = 0; p < procs.size(); ++p) {
        hProc[p]->SetLineColor(kProcCol[p % 5]);
        hProc[p]->SetLineWidth(3);
        styleAxes(hProc[p].get(), "classifier output", "normalised entries");
        hProc[p]->SetMaximum(ymax * 60.0);   // headroom so the legend clears the curves
        hProc[p]->SetMinimum(1e-5);
        hProc[p]->Draw(p == 0 ? "HIST" : "HIST SAME");
        lg4->AddEntry(hProc[p].get(), procs[p].label.c_str(), "l");
    }
    lg4->Draw();
    panelTitle("Output by process");

    // (5) efficiencies vs cut
    c.cd(5);
    gPad->SetLogy();
    gEffS->SetLineColor(kColSig); gEffS->SetLineWidth(3);
    gEffB->SetLineColor(kColBkg); gEffB->SetLineWidth(3);
    gEffS->SetTitle("");
    gEffS->Draw("AL");
    styleAxes(gEffS.get(), "cut on classifier output", "efficiency");
    gEffS->GetXaxis()->SetLimits(0.0, 1.0);
    gEffS->GetHistogram()->SetMinimum(1e-4);
    gEffS->GetHistogram()->SetMaximum(3.0);
    gEffB->Draw("L SAME");
    {
        TLegend* lg = new TLegend(0.19, 0.155, 0.78, 0.295);
        lg->AddEntry(gEffS.get(), "signal efficiency", "l");
        lg->AddEntry(gEffB.get(), "background efficiency", "l");
        lg->SetFillStyle(0);
        lg->SetTextSize(0.040);
        lg->Draw();
    }
    panelTitle("Selection efficiency");

    // (6) Asimov significance
    c.cd(6);
    gZ->SetLineColor(kViolet + 1);
    gZ->SetLineWidth(3);
    gZ->SetTitle("");
    gZ->Draw("AL");
    styleAxes(gZ.get(), "cut on classifier output", "Asimov significance Z");
    gZ->GetXaxis()->SetLimits(0.0, 1.0);
    gZ->GetHistogram()->SetMinimum(0.0);
    if (best) {
        gZ->GetHistogram()->SetMaximum(best->Z * 1.45);
        TGraph* mk = new TGraph(1);
        mk->SetPoint(0, best->threshold, best->Z);
        mk->SetMarkerStyle(29);
        mk->SetMarkerSize(2.6);
        mk->SetMarkerColor(kOrange + 8);
        mk->Draw("P SAME");

        TLatex* t = new TLatex();
        t->SetNDC(); t->SetTextFont(42); t->SetTextSize(0.040);
        t->DrawLatex(0.20, 0.82, Form("best cut %.3f", best->threshold));
        t->DrawLatex(0.20, 0.76, Form("S = %.3g,  B = %.3g", best->s, best->b));
        t->DrawLatex(0.20, 0.70, Form("Z = %.3f  (#sigma_{b} = %.0f%%)",
                                      best->Z, 100.0 * cfg.sig.bkgSyst));
        t->DrawLatex(0.20, 0.64, Form("#varepsilon_{S} = %.3f,  #varepsilon_{B} = %.4f",
                                      best->effS, best->effB));
        // If Z is still climbing where the scan stops, the "optimum" is the edge
        // of the valid region, not a maximum.
        if (best == &scan.front()) {
            t->SetTextColor(kRed + 1);
            t->DrawLatex(0.20, 0.56, "#bf{at scan boundary (B > B_{min})}");
            t->SetTextColor(kBlack);
        }
    }
    panelTitle("Discovery significance");

    const std::string pdf = outPath(prefix, ".pdf");
    const std::string png = outPath(prefix, ".png");
    const std::string rf  = outPath(prefix, ".root");
    c.SaveAs(pdf.c_str());
    c.SaveAs(png.c_str());

    {
        TFile f(rf.c_str(), "RECREATE");
        gRoc->Write("roc");
        gPr->Write("pr");
        gEffS->Write("effS");
        gEffB->Write("effB");
        gZ->Write("significance");
        hSig->Write("score_signal");
        hBkg->Write("score_background");
        for (size_t p = 0; p < procs.size(); ++p)
            hProc[p]->Write(Form("score_%s", procs[p].file.c_str()));
        c.Write("summary");
        f.Close();
    }

    std::fprintf(stderr, "  wrote %s, %s, %s\n", pdf.c_str(), png.c_str(), rf.c_str());
}


// ---------------------------------------------------------------------------
// Input-feature distributions
// ---------------------------------------------------------------------------

void makeFeaturePlots(const Config& cfg,
                      const Dataset& ds,
                      const std::vector<long long>& idx,
                      const std::string& prefix) {
    gROOT->SetBatch(kTRUE);
    gStyle->SetOptStat(0);

    const int D = ds.D;

    // Un-standardise so the axes carry physical units again.
    auto raw = [&](long long e, int j) {
        return ds.X[static_cast<size_t>(e) * D + j] * ds.stdev[j] + ds.mean[j];
    };

    // Robust range per feature: 0.5th to 99.5th percentile, so a handful of
    // extreme-tail events do not squash every distribution into one bin.
    std::vector<double> lo(D), hi(D);
    {
        std::vector<float> col(idx.size());
        for (int j = 0; j < D; ++j) {
            for (size_t i = 0; i < idx.size(); ++i) col[i] = static_cast<float>(raw(idx[i], j));
            std::sort(col.begin(), col.end());
            const size_t a = static_cast<size_t>(0.005 * (col.size() - 1));
            const size_t b = static_cast<size_t>(0.995 * (col.size() - 1));
            lo[j] = col[a]; hi[j] = col[b];
            if (!(hi[j] > lo[j])) { lo[j] -= 0.5; hi[j] += 0.5; }
            const double pad = 0.02 * (hi[j] - lo[j]);
            lo[j] -= pad; hi[j] += pad;
        }
    }

    std::vector<std::unique_ptr<TH1D>> hS, hB;
    for (int j = 0; j < D; ++j) {
        hS.push_back(std::make_unique<TH1D>(Form("fS%d", j), "", 40, lo[j], hi[j]));
        hB.push_back(std::make_unique<TH1D>(Form("fB%d", j), "", 40, lo[j], hi[j]));
    }
    for (long long e : idx) {
        const bool sig = ds.y[e] > 0.5f;
        for (int j = 0; j < D; ++j) (sig ? hS : hB)[j]->Fill(raw(e, j));
    }

    const int nx = 6;
    const int ny = (D + nx - 1) / nx;
    TCanvas c("features", "input features", px(340 * nx), px(260 * ny));
    c.Divide(nx, ny, 0.004, 0.006);

    gStyle->SetPadLeftMargin(0.16);
    gStyle->SetPadBottomMargin(0.16);
    gStyle->SetPadTopMargin(0.10);

    for (int j = 0; j < D; ++j) {
        c.cd(j + 1);
        gPad->SetLeftMargin(0.17);
        gPad->SetBottomMargin(0.17);
        gPad->SetTopMargin(0.11);
        gPad->SetRightMargin(0.04);

        if (hS[j]->Integral() > 0) hS[j]->Scale(1.0 / hS[j]->Integral());
        if (hB[j]->Integral() > 0) hB[j]->Scale(1.0 / hB[j]->Integral());

        // One pass of the 353QH twice-smoothing kernel, for display only: the
        // sparse high-|value| tails are otherwise dominated by single-event
        // fluctuations. Delta-function features (the jet-validity flags and the
        // sentinel spike at zero) are left alone, since smoothing would smear a
        // genuinely discrete distribution.
        if (ds.names[j].rfind("has_", 0) != 0) {
            hS[j]->Smooth(1);
            hB[j]->Smooth(1);
        }

        hB[j]->SetLineColor(kColBkg); hB[j]->SetLineWidth(2);
        hB[j]->SetFillColorAlpha(kColBkg, 0.30);
        hS[j]->SetLineColor(kColSig); hS[j]->SetLineWidth(2);
        hS[j]->SetFillColorAlpha(kColSig, 0.30);

        // Log scale throughout: the sentinel policy piles a large fraction of
        // the jet variables at exactly zero, and on a linear axis that spike
        // flattens the physical distribution into the baseline.
        gPad->SetLogy();
        const double m = std::max(hS[j]->GetMaximum(), hB[j]->GetMaximum());
        double lo = 1.0;
        for (int b = 1; b <= hB[j]->GetNbinsX(); ++b) {
            const double a = hS[j]->GetBinContent(b), c = hB[j]->GetBinContent(b);
            if (a > 0) lo = std::min(lo, a);
            if (c > 0) lo = std::min(lo, c);
        }
        hB[j]->SetMaximum(m * 8.0);
        hB[j]->SetMinimum(std::max(lo * 0.5, m * 1e-5));
        hB[j]->SetStats(0);
        hB[j]->GetXaxis()->SetTitle(ds.names[j].c_str());
        hB[j]->GetXaxis()->SetTitleSize(0.075);
        hB[j]->GetXaxis()->SetLabelSize(0.062);
        hB[j]->GetXaxis()->SetTitleOffset(1.02);
        hB[j]->GetXaxis()->SetNdivisions(505);
        hB[j]->GetYaxis()->SetTitle("a.u.");
        hB[j]->GetYaxis()->SetTitleSize(0.075);
        hB[j]->GetYaxis()->SetLabelSize(0.055);
        hB[j]->GetYaxis()->SetTitleOffset(1.05);
        hB[j]->GetYaxis()->SetNdivisions(505);
        hB[j]->Draw("HIST");
        hS[j]->Draw("HIST SAME");

        if (j == 0) {
            TLegend* lg = new TLegend(0.42, 0.74, 0.96, 0.98);
            lg->AddEntry(hS[j].get(), "VBF signal", "f");
            lg->AddEntry(hB[j].get(), "background", "f");
            lg->SetFillStyle(0);
            lg->SetBorderSize(0);
            lg->SetTextSize(0.075);
            lg->Draw();
        }
    }

    const std::string pdf = outPath(prefix, "_features.pdf");
    const std::string png = outPath(prefix, "_features.png");
    c.SaveAs(pdf.c_str());
    c.SaveAs(png.c_str());

    {
        TFile f(outPath(prefix, "_features.root").c_str(), "RECREATE");
        for (int j = 0; j < D; ++j) {
            hS[j]->Write(Form("sig_%s", ds.names[j].c_str()));
            hB[j]->Write(Form("bkg_%s", ds.names[j].c_str()));
        }
        c.Write("features");
        f.Close();
    }
    std::fprintf(stderr, "  wrote %s, %s\n", pdf.c_str(), png.c_str());
}

// ---------------------------------------------------------------------------
// Learning curves
// ---------------------------------------------------------------------------

void makeHistoryPlots(const std::vector<HistoryPoint>& hist,
                      int bestEpoch,
                      const std::string& prefix) {
    if (hist.empty()) return;
    gROOT->SetBatch(kTRUE);
    gStyle->SetOptStat(0);
    gStyle->SetPadLeftMargin(0.15);
    gStyle->SetPadBottomMargin(0.13);
    gStyle->SetPadTopMargin(0.08);
    gStyle->SetPadRightMargin(0.05);

    const int n = static_cast<int>(hist.size());
    std::vector<double> ep(n), tl(n), vl(n), va(n), vp(n);
    for (int i = 0; i < n; ++i) {
        ep[i] = hist[i].epoch;
        tl[i] = hist[i].trainLoss;
        vl[i] = hist[i].valLoss;
        va[i] = hist[i].valAuc;
        vp[i] = hist[i].valAucPR;
    }

    TCanvas c("history", "learning curves", px(1500), px(560));
    c.Divide(3, 1);

    // (1) loss
    c.cd(1);
    auto gT = new TGraph(n, ep.data(), tl.data());
    auto gV = new TGraph(n, ep.data(), vl.data());
    gT->SetLineColor(kAzure + 2); gT->SetLineWidth(3);
    gV->SetLineColor(kRed + 1);   gV->SetLineWidth(3);
    gT->SetTitle("");
    gT->Draw("AL");
    styleAxes(gT, "epoch", "weighted binary cross-entropy");
    {
        double y0 = *std::min_element(tl.begin(), tl.end());
        double y1 = *std::max_element(vl.begin(), vl.end());
        y1 = std::max(y1, *std::max_element(tl.begin(), tl.end()));
        gT->GetHistogram()->SetMinimum(y0 - 0.05 * (y1 - y0));
        gT->GetHistogram()->SetMaximum(y1 + 0.22 * (y1 - y0));
    }
    gV->Draw("L SAME");
    {
        TLegend* lg = new TLegend(0.45, 0.76, 0.94, 0.90);
        lg->AddEntry(gT, "training", "l");
        lg->AddEntry(gV, "validation", "l");
        lg->SetFillStyle(0); lg->SetTextSize(0.042);
        lg->Draw();
    }
    panelTitle("Loss", 0.21);

    // (2) validation AUC
    c.cd(2);
    auto gA = new TGraph(n, ep.data(), va.data());
    gA->SetLineColor(kGreen + 2); gA->SetLineWidth(3);
    gA->SetTitle("");
    gA->Draw("AL");
    styleAxes(gA, "epoch", "validation AUC-ROC");
    {
        const double y0 = *std::min_element(va.begin(), va.end());
        const double y1 = *std::max_element(va.begin(), va.end());
        gA->GetHistogram()->SetMinimum(y0 - 0.10 * (y1 - y0) - 1e-4);
        gA->GetHistogram()->SetMaximum(y1 + 0.30 * (y1 - y0) + 1e-4);
        if (bestEpoch > 0 && bestEpoch <= n) {
            TMarker* m = new TMarker(ep[bestEpoch - 1], va[bestEpoch - 1], 29);
            m->SetMarkerColor(kOrange + 8); m->SetMarkerSize(2.4);
            m->Draw();
            TLatex* t = new TLatex(); t->SetNDC(); t->SetTextFont(42); t->SetTextSize(0.042);
            t->DrawLatex(0.40, 0.24, Form("selected: epoch %d", bestEpoch));
            t->DrawLatex(0.40, 0.17, Form("AUC = %.4f", va[bestEpoch - 1]));
        }
    }
    panelTitle("Model selection", 0.21);

    // (3) validation AUC-PR
    c.cd(3);
    auto gP = new TGraph(n, ep.data(), vp.data());
    gP->SetLineColor(kViolet + 1); gP->SetLineWidth(3);
    gP->SetTitle("");
    gP->Draw("AL");
    styleAxes(gP, "epoch", "validation AUC-PR");
    panelTitle("Rare-signal metric", 0.21);

    const std::string pdf = outPath(prefix, "_training.pdf");
    const std::string png = outPath(prefix, "_training.png");
    c.SaveAs(pdf.c_str());
    c.SaveAs(png.c_str());

    {
        TFile f(outPath(prefix, "_training.root").c_str(), "RECREATE");
        gT->Write("train_loss"); gV->Write("val_loss");
        gA->Write("val_auc");    gP->Write("val_aucpr");
        c.Write("training");
        f.Close();
    }
    std::fprintf(stderr, "  wrote %s, %s\n", pdf.c_str(), png.c_str());
}

// ---------------------------------------------------------------------------
// Network architecture diagram
// ---------------------------------------------------------------------------

void makeNetworkPlot(const Config& cfg,
                     const Model& model,
                     const std::vector<std::string>& featureNames,
                     const std::string& prefix,
                     double synapsePercentile) {
    gROOT->SetBatch(kTRUE);
    gStyle->SetOptStat(0);

    const auto views = model.layerViews();
    if (views.empty()) return;

    // Column geometry: input, each hidden layer, output.
    const int nCol = static_cast<int>(views.size()) + 2;
    std::vector<int> width;
    width.push_back(views.front().In);
    for (const auto& v : views) width.push_back(v.ld);
    width.push_back(1);

    const int maxW = *std::max_element(width.begin(), width.end());

    TCanvas c("network", "architecture", px(1500), px(1000));
    c.cd();
    gPad->SetMargin(0.0, 0.0, 0.0, 0.0);

    // Normalised drawing coordinates.
    const double xL = 0.08, xR = 0.94, yB = 0.05, yT = 0.825;
    auto xOf = [&](int col) {
        return xL + (xR - xL) * (nCol == 1 ? 0.5 : double(col) / (nCol - 1));
    };
    auto yOf = [&](int col, int i) {
        const int w = width[col];
        if (w == 1) return 0.5 * (yB + yT);
        // Keep every column vertically centred on the same band.
        const double span = (yT - yB) * (w > 1 ? 1.0 : 0.0);
        return yT - span * (double(i) + 0.5) / w;
    };
    const double rNode = std::min(0.010, 0.36 / maxW);

    // --- synapses ----------------------------------------------------------
    // Drawing every weight would be an unreadable mat, so keep the strongest.
    auto drawSynapses = [&](int col, const float* W, int rows, int cols) {
        std::vector<float> mag;
        mag.reserve(static_cast<size_t>(rows) * cols);
        for (int o = 0; o < rows; ++o)
            for (int i = 0; i < cols; ++i) mag.push_back(std::fabs(W[o * cols + i]));
        std::vector<float> sorted = mag;
        std::sort(sorted.begin(), sorted.end());
        const float thr = sorted[static_cast<size_t>(synapsePercentile * (sorted.size() - 1))];
        const float wmax = sorted.back() > 0 ? sorted.back() : 1.f;

        for (int o = 0; o < rows; ++o) {
            for (int i = 0; i < cols; ++i) {
                const float w = W[o * cols + i];
                if (std::fabs(w) < thr) continue;
                TLine* l = new TLine(xOf(col), yOf(col, i), xOf(col + 1), yOf(col + 1, o));
                const double f = std::min(1.0, static_cast<double>(std::fabs(w)) / wmax);
                l->SetLineColorAlpha(w > 0 ? kRed + 1 : kAzure + 2, 0.15 + 0.55 * f);
                l->SetLineWidth(std::max(1, int(1 + 2.2 * f)));
                l->Draw();
            }
        }
    };

    for (size_t l = 0; l < views.size(); ++l)
        drawSynapses(static_cast<int>(l), views[l].W, views[l].ld, views[l].In);
    drawSynapses(static_cast<int>(views.size()), model.outputWeights(), 1, model.outputWidth());

    // --- neurons -----------------------------------------------------------
    auto nodeColour = [&](int col, int i) -> int {
        if (col == 0) {
            // Inputs: conventional kinematics / engineered observables / flags.
            if (i < kNKin) return kGray + 2;
            if (cfg.data.useQI && i < kNKin + kNQI) return kViolet + 1;
            return kGray + 1;
        }
        if (col == nCol - 1) return kBlack;
        const auto& v = views[col - 1];
        if (i < v.dE) return kAzure + 2;              // Euclidean
        if (i < v.dE + v.dH) return kOrange + 7;      // hyperbolic
        return kGreen + 2;                            // spherical
    };

    for (int col = 0; col < nCol; ++col) {
        for (int i = 0; i < width[col]; ++i) {
            TEllipse* e = new TEllipse(xOf(col), yOf(col, i), rNode, rNode * 1.5);
            e->SetFillColor(nodeColour(col, i));
            e->SetLineColor(kBlack);
            e->SetLineWidth(1);
            e->Draw();
        }
    }

    // --- input labels ------------------------------------------------------
    {
        TLatex* t = new TLatex();
        t->SetTextFont(42);
        t->SetTextAlign(32);
        t->SetTextSize(std::min(0.016, 0.62 / width[0]));
        for (int i = 0; i < width[0] && i < static_cast<int>(featureNames.size()); ++i)
            t->DrawLatex(xOf(0) - rNode * 1.8, yOf(0, i), featureNames[i].c_str());
    }
    {
        TLatex* t = new TLatex();
        t->SetTextFont(42);
        t->SetTextAlign(12);
        t->SetTextSize(0.020);
        t->DrawLatex(xOf(nCol - 1) + rNode * 2.2, yOf(nCol - 1, 0), "P(VBF)");
    }

    // --- column headers ----------------------------------------------------
    {
        TLatex* t = new TLatex();
        t->SetTextFont(42);
        t->SetTextAlign(21);
        t->SetTextSize(0.023);
        t->DrawLatex(xOf(0), yT + 0.030, Form("input (%d)", width[0]));
        for (size_t l = 0; l < views.size(); ++l) {
            const auto& v = views[l];
            t->DrawLatex(xOf(static_cast<int>(l) + 1), yT + 0.040,
                         Form("layer %zu (%d)", l + 1, v.ld));
            t->SetTextSize(0.018);
            t->DrawLatex(xOf(static_cast<int>(l) + 1), yT + 0.014,
                         Form("E %d | H %d | S %d", v.dE, v.dH, v.dS));
            t->SetTextSize(0.023);
        }
        t->DrawLatex(xOf(nCol - 1), yT + 0.030, "output");
    }

    // --- title and legend --------------------------------------------------
    {
        TLatex* t = new TLatex();
        t->SetTextFont(42);
        t->SetTextSize(0.028);
        t->DrawLatex(0.015, 0.975,
                     Form("CurvNet product-manifold network  -  %d parameters,  "
                          "#kappa_{H} = %.1f, #kappa_{S} = %+.1f",
                          model.paramCount(), cfg.model.kappaH, cfg.model.kappaS));
        t->SetTextSize(0.019);
        t->DrawLatex(0.015, 0.947,
                     Form("synapses: top %.0f%% by |w|, red = positive, blue = negative, "
                          "width #propto |w|", 100.0 * (1.0 - synapsePercentile)));
    }
    {
        TLegend* lg = new TLegend(0.02, 0.895, 0.995, 0.935);
        lg->SetNColumns(6);
        lg->SetFillStyle(0);
        lg->SetBorderSize(0);
        lg->SetTextSize(0.019);
        auto key = [&](int colour, const char* text) {
            TMarker* m = new TMarker(0, 0, 20);
            m->SetMarkerColor(colour);
            m->SetMarkerSize(1.6);
            lg->AddEntry(m, text, "p");
        };
        key(kGray + 2,    "kinematic input");
        key(kViolet + 1,  "engineered input");
        key(kAzure + 2,   "Euclidean");
        key(kOrange + 7,  "hyperbolic");
        key(kGreen + 2,   "spherical");
        key(kBlack,       "output");
        lg->Draw();
    }

    const std::string pdf = outPath(prefix, "_network.pdf");
    const std::string png = outPath(prefix, "_network.png");
    c.SaveAs(pdf.c_str());
    c.SaveAs(png.c_str());
    {
        TFile f(outPath(prefix, "_network.root").c_str(), "RECREATE");
        c.Write("network");
        f.Close();
    }
    std::fprintf(stderr, "  wrote %s, %s\n", pdf.c_str(), png.c_str());
}


// ---------------------------------------------------------------------------
// Model comparison
// ---------------------------------------------------------------------------

void makeComparisonPlots(const Config& cfg,
                         const std::vector<ScoreSet>& models,
                         double lumiScale,
                         const std::string& prefix) {
    if (models.empty()) return;
    gROOT->SetBatch(kTRUE);
    gStyle->SetOptStat(0);
    gStyle->SetPadLeftMargin(0.15);
    gStyle->SetPadBottomMargin(0.13);
    gStyle->SetPadTopMargin(0.08);
    gStyle->SetPadRightMargin(0.05);

    const int col[6] = {kRed + 1, kAzure + 2, kGreen + 2, kViolet + 1, kOrange + 7, kGray + 2};

    TCanvas c("comparison", "model comparison", px(1500), px(560));
    c.Divide(3, 1);

    std::vector<TGraph*> gRoc, gPr, gZ;
    std::vector<double> aucs, prs, bestZ;

    for (size_t m = 0; m < models.size(); ++m) {
        const ScoreSet& S = models[m];
        const size_t n = S.score.size();

        std::vector<uint32_t> order(n);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(),
                  [&](uint32_t a, uint32_t b) { return S.score[a] > S.score[b]; });

        double P = 0.0, N = 0.0;
        for (float y : S.y) (y > 0.5f ? P : N) += 1.0;

        const size_t stride = std::max<size_t>(1, n / 2000);
        std::vector<double> fx, tx, rc, pc;
        fx.push_back(0.0); tx.push_back(0.0);
        double tp = 0.0, fp = 0.0;
        for (size_t i = 0; i < n; ++i) {
            (S.y[order[i]] > 0.5f ? tp : fp) += 1.0;
            if ((i + 1) % stride && i + 1 != n) continue;
            fx.push_back(fp / N); tx.push_back(tp / P);
            rc.push_back(tp / P); pc.push_back(tp / (tp + fp));
        }
        gRoc.push_back(new TGraph(int(fx.size()), fx.data(), tx.data()));
        gPr.push_back(new TGraph(int(rc.size()), rc.data(), pc.data()));

        const RocResult r = evaluate(S.score, S.y);
        aucs.push_back(r.auc);
        prs.push_back(r.aucPR);

        // Significance against signal efficiency rather than against the cut:
        // the cut value is convention-dependent, the efficiency is not.
        std::vector<float> w(n);
        for (size_t i = 0; i < n; ++i) w[i] = static_cast<float>(S.w[i] * lumiScale);
        const auto scan = significanceScan(S.score, S.y, w,
                                           cfg.sig.scanPoints, cfg.sig.bkgSyst, cfg.sig.minBkg);
        std::vector<double> ex, ez;
        double bz = 0.0;
        for (const auto& p : scan) { ex.push_back(p.effS); ez.push_back(p.Z); bz = std::max(bz, p.Z); }
        gZ.push_back(new TGraph(int(ex.size()), ex.data(), ez.data()));
        bestZ.push_back(bz);
    }

    auto styleSet = [&](std::vector<TGraph*>& g) {
        for (size_t m = 0; m < g.size(); ++m) {
            g[m]->SetLineColor(col[m % 6]);
            g[m]->SetLineWidth(3);
            g[m]->SetTitle("");
        }
    };
    styleSet(gRoc); styleSet(gPr); styleSet(gZ);

    // (1) ROC, on a logarithmic false-positive axis. On a linear axis four
    // classifiers within 0.0002 of each other are one indistinguishable line;
    // the region that matters for a rare signal is FPR < 10^-2.
    c.cd(1);
    gPad->SetLogx();
    gRoc[0]->Draw("AL");
    styleAxes(gRoc[0], "false positive rate", "true positive rate");
    gRoc[0]->GetXaxis()->SetLimits(1e-4, 1.0);
    gRoc[0]->GetHistogram()->SetMinimum(0.0);
    gRoc[0]->GetHistogram()->SetMaximum(1.0);
    for (size_t m = 1; m < gRoc.size(); ++m) gRoc[m]->Draw("L SAME");
    {
        TLegend* lg = new TLegend(0.33, 0.100, 0.985, 0.100 + 0.048 * (models.size() + 1));
        for (size_t m = 0; m < models.size(); ++m)
            lg->AddEntry(gRoc[m], Form("%-21s %.4f", models[m].label.c_str(), aucs[m]), "l");
        lg->SetFillStyle(0); lg->SetBorderSize(0);
        lg->SetTextSize(0.027); lg->SetTextFont(82); lg->SetHeader("AUC-ROC");
        lg->Draw();
    }
    panelTitle("ROC", 0.21);

    // (2) precision-recall
    c.cd(2);
    gPr[0]->Draw("AL");
    styleAxes(gPr[0], "recall (signal efficiency)", "precision (purity)");
    gPr[0]->GetXaxis()->SetLimits(0.0, 1.0);
    gPr[0]->GetHistogram()->SetMinimum(0.0);
    gPr[0]->GetHistogram()->SetMaximum(1.0);
    for (size_t m = 1; m < gPr.size(); ++m) gPr[m]->Draw("L SAME");
    {
        TLegend* lg = new TLegend(0.185, 0.135, 0.71, 0.135 + 0.052 * (models.size() + 1));
        for (size_t m = 0; m < models.size(); ++m)
            lg->AddEntry(gPr[m], Form("%-20s %.4f", models[m].label.c_str(), prs[m]), "l");
        lg->SetFillStyle(0); lg->SetBorderSize(0);
        lg->SetTextSize(0.030); lg->SetTextFont(82); lg->SetHeader("AUC-PR");
        lg->Draw();
    }
    panelTitle("Precision - recall", 0.21);

    // (3) significance
    c.cd(3);
    gZ[0]->Draw("AL");
    styleAxes(gZ[0], "signal efficiency", "Asimov significance Z");
    gZ[0]->GetXaxis()->SetLimits(0.0, 1.0);
    gZ[0]->GetHistogram()->SetMinimum(0.0);
    {
        double zm = 0.0;
        for (double z : bestZ) zm = std::max(zm, z);
        gZ[0]->GetHistogram()->SetMaximum(zm * 2.05);
    }
    for (size_t m = 1; m < gZ.size(); ++m) gZ[m]->Draw("L SAME");
    {
        TLegend* lg = new TLegend(0.185, 0.895 - 0.052 * (models.size() + 1), 0.71, 0.895);
        for (size_t m = 0; m < models.size(); ++m)
            lg->AddEntry(gZ[m], Form("%-20s %.3f", models[m].label.c_str(), bestZ[m]), "l");
        lg->SetFillStyle(0); lg->SetBorderSize(0);
        lg->SetTextSize(0.030); lg->SetTextFont(82); lg->SetHeader("best Z");
        lg->Draw();
    }
    panelTitle("Significance", 0.21);

    const std::string pdf = outPath(prefix, "_comparison.pdf");
    const std::string png = outPath(prefix, "_comparison.png");
    c.SaveAs(pdf.c_str());
    c.SaveAs(png.c_str());
    {
        TFile f(outPath(prefix, "_comparison.root").c_str(), "RECREATE");
        for (size_t m = 0; m < models.size(); ++m) {
            gRoc[m]->Write(Form("roc_%zu", m));
            gPr[m]->Write(Form("pr_%zu", m));
            gZ[m]->Write(Form("z_%zu", m));
        }
        c.Write("comparison");
        f.Close();
    }
    std::fprintf(stderr, "  wrote %s, %s\n", pdf.c_str(), png.c_str());
}


// ---------------------------------------------------------------------------
// Method visualisation: the feature geometry
// ---------------------------------------------------------------------------

void makeGeometryPlot(const FeatureGeometry& geo,
                      float kappaH, float kappaS,
                      const std::string& prefix) {
    gROOT->SetBatch(kTRUE);
    gStyle->SetOptStat(0);

    TCanvas c("geometry", "feature geometry", px(1500), px(760));
    c.cd();
    gPad->SetMargin(0, 0, 0, 0);

    struct Block { const std::vector<int>* idx; const char* name; const char* math; int col; };
    const std::string hyLabel = "hyperbolic  #kappa_{H} = " + std::to_string(kappaH).substr(0, 5);
    const std::string spLabel = "spherical  #kappa_{S} = +" + std::to_string(kappaS).substr(0, 4);
    const Block blocks[3] = {
        {&geo.eucl, "Euclidean  #kappa = 0", "P(z) = z",                        kAzure + 2},
        {&geo.hyp,  hyLabel.c_str(),         "P(z) = tanh(2#||{z}/s) #upoint s z/#||{z}", kOrange + 7},
        {&geo.sph,  spLabel.c_str(),         "P(z) = z / #||{z}",               kGreen + 2},
    };

    TLatex t;
    t.SetNDC(); t.SetTextFont(42);
    t.SetTextSize(0.038);
    t.DrawLatex(0.02, 0.955, "Curvature-aware feature embedding: every model sees these inputs");
    t.SetTextSize(0.021);
    t.DrawLatex(0.02, 0.915,
                "The 30 standardised observables are partitioned by physical character, then each block "
                "is mapped onto its own geometry before any classifier sees it.");

    const double x0 = 0.03, x1 = 0.985;
    const double yTop = 0.86, hBlock = 0.265;

    for (int b = 0; b < 3; ++b) {
        const double yb = yTop - (b + 1) * hBlock + 0.02;
        const double yt = yTop - b * hBlock - 0.01;

        TBox* box = new TBox(x0, yb, x1, yt);
        box->SetFillColorAlpha(blocks[b].col, 0.10);
        box->SetLineColor(blocks[b].col);
        box->SetLineWidth(3);
        box->SetFillStyle(1001);
        box->Draw();
        TBox* edge = new TBox(x0, yb, x1, yt);
        edge->SetFillStyle(0); edge->SetLineColor(blocks[b].col); edge->SetLineWidth(3);
        edge->Draw();

        t.SetTextSize(0.030);
        t.SetTextColor(blocks[b].col);
        t.DrawLatex(x0 + 0.015, yt - 0.045, blocks[b].name);
        t.SetTextColor(kBlack);
        t.SetTextSize(0.023);
        t.DrawLatex(x0 + 0.30, yt - 0.045, blocks[b].math);
        t.SetTextSize(0.020);
        t.DrawLatex(x1 - 0.13, yt - 0.045,
                    Form("%zu features", blocks[b].idx->size()));

        // The member observables, wrapped across as many rows as needed.
        const int perRow = 8;
        t.SetTextSize(0.019);
        for (size_t k = 0; k < blocks[b].idx->size(); ++k) {
            const int row = static_cast<int>(k) / perRow;
            const int colu = static_cast<int>(k) % perRow;
            const double xx = x0 + 0.025 + colu * 0.118;
            const double yy = yt - 0.095 - row * 0.036;
            if (yy < yb + 0.012) break;
            t.DrawLatex(xx, yy, geo.names[(*blocks[b].idx)[k]].c_str());
        }
    }

    const std::string pdf = outPath(prefix, "_geometry.pdf");
    const std::string png = outPath(prefix, "_geometry.png");
    c.SaveAs(pdf.c_str());
    c.SaveAs(png.c_str());
    std::fprintf(stderr, "  wrote %s\n", png.c_str());
}

// ---------------------------------------------------------------------------
// Method visualisation: the boosted-tree ensemble
// ---------------------------------------------------------------------------

void makeTreePlots(const Config& cfg,
                   const GpuBdt& bdt,
                   const std::vector<std::string>& names,
                   const std::vector<std::pair<int,double>>& trace,
                   const std::string& prefix) {
    gROOT->SetBatch(kTRUE);
    gStyle->SetOptStat(0);
    gStyle->SetPadLeftMargin(0.15);
    gStyle->SetPadBottomMargin(0.13);
    gStyle->SetPadTopMargin(0.08);
    gStyle->SetPadRightMargin(0.05);

    TCanvas c("trees", "GBDT method", px(1500), px(1000));
    c.Divide(2, 2);

    // (1)-(2) the first two trees, drawn as split diagrams.
    const int depth = bdt.depth();
    for (int t = 0; t < 2; ++t) {
        c.cd(t + 1);
        gPad->SetMargin(0.02, 0.02, 0.02, 0.10);

        auto xOf = [&](int d, int n) {
            const int w = 1 << d;
            return 0.04 + 0.92 * (double(n) + 0.5) / w;
        };
        auto yOf = [&](int d) {
            return 0.86 - 0.80 * double(d) / depth;
        };

        // Edges first, so the node boxes sit on top of them.
        for (int d = 0; d < depth; ++d) {
            const int levelBase = (1 << d) - 1;
            for (int n = 0; n < (1 << d); ++n) {
                if (bdt.splitFeature(t, levelBase + n) < 0) continue;
                for (int side = 0; side < 2; ++side) {
                    TLine* l = new TLine(xOf(d, n), yOf(d) - 0.028,
                                         xOf(d + 1, 2 * n + side), yOf(d + 1) + 0.028);
                    l->SetLineColor(side ? kRed + 1 : kAzure + 2);
                    l->SetLineWidth(2);
                    l->Draw();
                }
            }
        }

        TLatex lt; lt.SetNDC(); lt.SetTextFont(42); lt.SetTextAlign(22);
        for (int d = 0; d < depth; ++d) {
            const int levelBase = (1 << d) - 1;
            for (int n = 0; n < (1 << d); ++n) {
                const int f = bdt.splitFeature(t, levelBase + n);
                const double x = xOf(d, n), y = yOf(d);
                const double hw = std::min(0.055, 0.42 / (1 << d));
                TBox* box = new TBox(x - hw, y - 0.026, x + hw, y + 0.026);
                box->SetFillColorAlpha(f >= 0 ? kAzure + 1 : kGray, 0.25);
                box->SetLineColor(f >= 0 ? kAzure + 2 : kGray + 1);
                box->SetLineWidth(2);
                box->Draw();
                lt.SetTextSize(std::min(0.026, 0.10 / (1 << d)));
                if (f >= 0)
                    lt.DrawLatex(x, y - 0.008,
                                 Form("%s < %.2f", names[f].c_str(), bdt.splitValue(t, levelBase + n)));
                else
                    lt.DrawLatex(x, y - 0.008, "no split");
            }
        }
        // Leaves, coloured by the sign of their contribution.
        for (int n = 0; n < (1 << depth); ++n) {
            const double x = xOf(depth, n), y = yOf(depth);
            const double v = bdt.leafValue(t, n);
            const double hw = std::min(0.045, 0.40 / (1 << depth));
            TBox* box = new TBox(x - hw, y - 0.022, x + hw, y + 0.022);
            box->SetFillColorAlpha(v > 0 ? kRed + 1 : kAzure + 2, std::min(0.85, 0.15 + 6.0 * std::fabs(v)));
            box->SetLineColor(kBlack);
            box->Draw();
            lt.SetTextSize(std::min(0.022, 0.09 / (1 << depth)));
            lt.DrawLatex(x, y - 0.006, Form("%+.3f", v));
        }
        panelTitle(Form("Tree %d of %d", t + 1, bdt.nTrees()), 0.04);
    }

    // (3) feature importance
    c.cd(3);
    gPad->SetLeftMargin(0.26);
    {
        const auto& imp = bdt.featureImportance();
        std::vector<int> ord(imp.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return imp[a] > imp[b]; });
        const int show = std::min<int>(12, static_cast<int>(ord.size()));

        TH1D* h = new TH1D("imp", "", show, 0, show);
        double tot = 0.0;
        for (double v : imp) tot += v;
        for (int i = 0; i < show; ++i) {
            h->SetBinContent(show - i, tot > 0 ? 100.0 * imp[ord[i]] / tot : 0.0);
            h->GetXaxis()->SetBinLabel(show - i, names[ord[i]].c_str());
        }
        h->SetFillColorAlpha(kAzure + 2, 0.55);
        h->SetLineColor(kAzure + 2);
        h->SetLineWidth(2);
        h->SetStats(0);
        h->GetXaxis()->SetLabelSize(0.045);
        h->GetYaxis()->SetTitle("share of total split gain [%]");
        h->GetYaxis()->SetTitleSize(0.045);
        h->GetYaxis()->SetLabelSize(0.040);
        h->GetYaxis()->SetTitleOffset(1.30);
        h->Draw("HBAR");
    }
    panelTitle("Feature importance", 0.30);

    // (4) boosting trace
    c.cd(4);
    if (!trace.empty()) {
        std::vector<double> x, y;
        for (const auto& p : trace) { x.push_back(p.first); y.push_back(p.second); }
        TGraph* g = new TGraph(static_cast<int>(x.size()), x.data(), y.data());
        g->SetLineColor(kGreen + 2); g->SetLineWidth(3);
        g->SetMarkerStyle(20); g->SetMarkerSize(1.0); g->SetMarkerColor(kGreen + 2);
        g->SetTitle("");
        g->Draw("ALP");
        styleAxes(g, "trees in the ensemble", "validation AUC-ROC");
        const double y0 = *std::min_element(y.begin(), y.end());
        const double y1 = *std::max_element(y.begin(), y.end());
        g->GetHistogram()->SetMinimum(y0 - 0.12 * (y1 - y0) - 1e-4);
        g->GetHistogram()->SetMaximum(y1 + 0.30 * (y1 - y0) + 1e-4);
        TLatex* lt = new TLatex(); lt->SetNDC(); lt->SetTextFont(42); lt->SetTextSize(0.042);
        lt->DrawLatex(0.40, 0.24, Form("kept %d trees, depth %d", bdt.nTrees(), depth));
    }
    panelTitle("Boosting trace", 0.21);

    const std::string pdf = outPath(prefix, "_method_bdt.pdf");
    const std::string png = outPath(prefix, "_method_bdt.png");
    c.SaveAs(pdf.c_str());
    c.SaveAs(png.c_str());
    std::fprintf(stderr, "  wrote %s\n", png.c_str());
}

// ---------------------------------------------------------------------------
// Significance, per method
// ---------------------------------------------------------------------------

void makeSignificancePlots(const Config& cfg,
                           const std::vector<ScoreSet>& models,
                           double lumiScale,
                           const std::string& prefix) {
    if (models.empty()) return;
    gROOT->SetBatch(kTRUE);
    gStyle->SetOptStat(0);
    gStyle->SetPadLeftMargin(0.15);
    gStyle->SetPadBottomMargin(0.13);
    gStyle->SetPadTopMargin(0.08);
    gStyle->SetPadRightMargin(0.05);

    const int col[6] = {kRed + 1, kAzure + 2, kGreen + 2, kViolet + 1, kOrange + 7, kGray + 2};

    TCanvas c("significance", "significance", px(1500), px(560));
    c.Divide(3, 1);

    std::vector<TGraph*> gCut, gEff, gLL;
    std::vector<double> best, bestCut;

    for (size_t m = 0; m < models.size(); ++m) {
        const ScoreSet& S = models[m];
        std::vector<float> w(S.w.size());
        for (size_t i = 0; i < S.w.size(); ++i) w[i] = static_cast<float>(S.w[i] * lumiScale);

        const auto scan = significanceScan(S.score, S.y, w,
                                           cfg.sig.scanPoints, cfg.sig.bkgSyst, cfg.sig.minBkg);
        std::vector<double> xc, xe, z, ll;
        double bz = 0.0, bc = 0.0;
        for (const auto& p : scan) {
            xc.push_back(p.threshold);
            xe.push_back(p.effS);
            z.push_back(p.Z);
            // The Asimov Z is the square root of the profile-likelihood test
            // statistic, so q0 = Z^2 is the log-likelihood ratio itself.
            ll.push_back(p.Z * p.Z);
            if (p.Z > bz) { bz = p.Z; bc = p.threshold; }
        }
        gCut.push_back(new TGraph(int(xc.size()), xc.data(), z.data()));
        gEff.push_back(new TGraph(int(xe.size()), xe.data(), z.data()));
        gLL.push_back(new TGraph(int(xe.size()), xe.data(), ll.data()));
        best.push_back(bz);
        bestCut.push_back(bc);
    }

    auto styleSet = [&](std::vector<TGraph*>& g) {
        for (size_t m = 0; m < g.size(); ++m) {
            g[m]->SetLineColor(col[m % 6]);
            g[m]->SetLineWidth(3);
            g[m]->SetTitle("");
        }
    };
    styleSet(gCut); styleSet(gEff); styleSet(gLL);

    auto drawPanel = [&](int pad, std::vector<TGraph*>& g, const char* xt, const char* yt,
                         bool logy, const char* title, const std::vector<double>& val,
                         const char* fmt, const char* header) {
        c.cd(pad);
        if (logy) gPad->SetLogy();
        g[0]->Draw("AL");
        styleAxes(g[0], xt, yt);
        g[0]->GetXaxis()->SetLimits(0.0, 1.0);
        double hi = 0.0;
        for (auto* gg : g) for (int i = 0; i < gg->GetN(); ++i) hi = std::max(hi, gg->GetY()[i]);
        g[0]->GetHistogram()->SetMinimum(logy ? 1e-3 : 0.0);
        g[0]->GetHistogram()->SetMaximum(logy ? hi * 60.0 : hi * 2.10);
        for (size_t m = 1; m < g.size(); ++m) g[m]->Draw("L SAME");

        // Legend in the upper-left, where none of these curves rise.
        TLegend* lg = new TLegend(0.185, 0.895 - 0.050 * (models.size() + 1), 0.72, 0.895);
        lg->SetHeader(header);
        for (size_t m = 0; m < models.size(); ++m)
            lg->AddEntry(g[m], Form(fmt, models[m].label.c_str(), val[m]), "l");
        lg->SetFillStyle(0); lg->SetBorderSize(0);
        lg->SetTextSize(0.029); lg->SetTextFont(82);
        lg->Draw();
        panelTitle(title, 0.21);
    };

    drawPanel(1, gCut, "cut on classifier output", "Asimov significance Z", false,
              "Z vs cut", best, "%-22s %.3f", "best Z");
    drawPanel(2, gEff, "signal efficiency", "Asimov significance Z", false,
              "Z vs efficiency", best, "%-22s %.3f", "best Z");
    drawPanel(3, gLL, "signal efficiency", "test statistic q_{0} = Z^{2}", true,
              "Likelihood ratio", best, "%-22s %.2f", "best q_{0}");

    const std::string pdf = outPath(prefix, "_significance.pdf");
    const std::string png = outPath(prefix, "_significance.png");
    c.SaveAs(pdf.c_str());
    c.SaveAs(png.c_str());
    {
        TFile f(outPath(prefix, "_significance.root").c_str(), "RECREATE");
        for (size_t m = 0; m < models.size(); ++m) {
            gCut[m]->Write(Form("z_cut_%zu", m));
            gEff[m]->Write(Form("z_eff_%zu", m));
            gLL[m]->Write(Form("q0_%zu", m));
        }
        c.Write("significance");
        f.Close();
    }
    std::fprintf(stderr, "  wrote %s\n", png.c_str());
}

} // namespace curvnet
