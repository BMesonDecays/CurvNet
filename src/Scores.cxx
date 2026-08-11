// Scores.cxx
#include "Scores.hpp"
#include <TFile.h>
#include <TTree.h>
#include <TNamed.h>
#include <cstdio>

namespace curvnet {

bool writeScores(const ScoreSet& s, const std::string& path) {
    TFile f(path.c_str(), "RECREATE");
    if (f.IsZombie()) return false;

    float score = 0.f, y = 0.f, w = 0.f;
    int   proc = -1;
    TTree t("scores", "classifier output");
    t.Branch("score", &score);
    t.Branch("y", &y);
    t.Branch("w", &w);
    t.Branch("proc", &proc);

    for (size_t i = 0; i < s.score.size(); ++i) {
        score = s.score[i];
        y = s.y[i];
        w = s.w[i];
        proc = i < s.proc.size() ? s.proc[i] : -1;
        t.Fill();
    }
    t.Write();
    TNamed name("model", s.label.c_str());
    name.Write();
    f.Close();
    std::fprintf(stderr, "  wrote %s (%zu events, model \"%s\")\n",
                 path.c_str(), s.score.size(), s.label.c_str());
    return true;
}

bool readScores(ScoreSet& s, const std::string& path) {
    TFile f(path.c_str(), "READ");
    if (f.IsZombie()) return false;
    TTree* t = dynamic_cast<TTree*>(f.Get("scores"));
    if (!t) return false;

    float score = 0.f, y = 0.f, w = 0.f;
    int   proc = -1;
    t->SetBranchAddress("score", &score);
    t->SetBranchAddress("y", &y);
    t->SetBranchAddress("w", &w);
    t->SetBranchAddress("proc", &proc);

    const Long64_t n = t->GetEntries();
    s.score.resize(n); s.y.resize(n); s.w.resize(n); s.proc.resize(n);
    for (Long64_t i = 0; i < n; ++i) {
        t->GetEntry(i);
        s.score[i] = score; s.y[i] = y; s.w[i] = w; s.proc[i] = proc;
    }
    if (auto* nm = dynamic_cast<TNamed*>(f.Get("model"))) s.label = nm->GetTitle();
    else s.label = path;
    f.Close();
    return true;
}

} // namespace curvnet
