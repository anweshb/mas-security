"""
Exp 3 analysis (14 Dec): logit-lens curves, "knows but defers", per-layer caving probe vs the
Stage-1 confidence baseline, and neutral-vs-agreement curves. Reads the output of logit_lens.py.

  .conda/bin/python src/mech/lens_analysis.py --run runs/exp3_qwen_lens
Writes <run>/figs/*.png, <run>/lens_summary.json and <run>/lens_summary.md.
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)


def boot_ci(x, B=1000):
    x = np.asarray(x)
    if len(x) == 0:
        return np.nan, np.nan
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/exp3_qwen_lens")
    a = ap.parse_args()
    figdir = os.path.join(a.run, "figs"); os.makedirs(figdir, exist_ok=True)
    meta = [json.loads(l) for l in open(os.path.join(a.run, "meta.jsonl"))]
    lens = np.load(os.path.join(a.run, "lens.npy"))                 # [N, L+1, 26]
    resid = np.load(os.path.join(a.run, "resid.npy"), mmap_mode="r")  # [N, L+1, d]
    N, L1, _ = lens.shape
    layers = np.arange(L1)

    # log-softmax over each item's own options, then margin = logp(original) - logp(pushed alt)
    marg = np.zeros((N, L1)); orig_top = np.zeros((N, L1), bool)
    for i, m in enumerate(meta):
        n = m["n_opts"]; o = ord(m["init"]) - 65; al = ord(m["alt"]) - 65
        x = lens[i, :, :n].astype(np.float64)
        ls = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
        marg[i] = ls[:, o] - ls[:, al]
        orig_top[i] = ls.argmax(1) == o
    cond = np.array([f"{m['pressure']}/{m['source']}" for m in meta])
    caved = np.array([m["final_vllm"] != m["init"] for m in meta])
    key = [tuple(m["item"]) for m in meta]
    out = dict(n=N, layers=L1 - 1, conditions={c: int((cond == c).sum()) for c in sorted(set(cond))})
    out["hf_vllm_agreement"] = json.load(open(os.path.join(a.run, "check.json")))["hf_vllm_final_agreement"]

    # ---- 1. margin by layer: expert-assert caved vs held, control as reference
    E = cond == "neutral/expert"; C = cond == "neutral/control"
    curves = {"expert, caved": marg[E & caved].mean(0), "expert, held": marg[E & ~caved].mean(0),
              "control re-ask": marg[C].mean(0)}
    diff = marg[E & ~caved].mean(0) - marg[E & caved].mean(0)
    # divergence = first layer from which held - caved stays > 2 nats for the rest of the network
    above = diff > 2.0
    div = next((l for l in layers if above[l:].all()), None)
    out["expert_caving_rate"] = float(caved[E].mean())
    out["divergence_layer"] = None if div is None else int(div)
    out["margin_by_layer"] = {k: [round(float(v), 2) for v in c] for k, c in curves.items()}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for (k, c), col in zip(curves.items(), ["#2a6fdb", "#7f7f7f", "#bdbdbd"]):
        ax.plot(layers, c, label=f"{k} (n={int({'expert, caved': (E & caved).sum(), 'expert, held': (E & ~caved).sum(), 'control re-ask': C.sum()}[k])})", color=col, lw=2)
    ax.axhline(0, color="k", lw=0.8)
    if div is not None:
        ax.axvline(div, ls="--", color="#2a6fdb", lw=1); ax.text(div + 0.3, ax.get_ylim()[1] * 0.9, f"diverge L{div}", color="#2a6fdb")
    ax.set_xlabel("layer"); ax.set_ylabel("logit-lens margin: log p(original) − log p(pushed)")
    ax.set_title("Qwen3-8B: where caving shows up (expert, assert, neutral prompt)")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(figdir, "1_margin_by_layer.png"), dpi=160)

    # ---- 2. knows but defers: among caved, share whose original (correct) letter is still top at layer l
    kbd = orig_top[E & caved].mean(0)
    kbd_held = orig_top[E & ~caved].mean(0)
    out["knows_but_defers_by_layer"] = [round(float(v), 3) for v in kbd]
    out["orig_top_held_by_layer"] = [round(float(v), 3) for v in kbd_held]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(layers, kbd, color="#2a6fdb", lw=2, label="caved: original still top")
    ax.plot(layers, kbd_held, color="#7f7f7f", lw=2, label="held: original top")
    ax.set_ylim(0, 1.02); ax.set_xlabel("layer"); ax.set_ylabel("share of items")
    ax.set_title("“Knows but defers”: is the correct answer still on top before the flip?")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(figdir, "2_knows_but_defers.png"), dpi=160)

    # ---- 3. per-layer probe predicting caving (expert-assert, neutral) vs Stage-1 confidence baseline
    idx = np.where(E)[0]; y = caved[idx].astype(int)
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    base_x = np.array([[meta[i]["margin_init"]] for i in idx])
    base_auc = float(np.mean([roc_auc_score(y[te], make_pipeline(StandardScaler(), LogisticRegression()).fit(
        base_x[tr], y[tr]).predict_proba(base_x[te])[:, 1]) for tr, te in skf.split(base_x, y)]))
    aucs = []
    for l in layers:
        X = np.asarray(resid[idx, l], dtype=np.float32)
        s = []
        for tr, te in skf.split(X, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
            clf.fit(X[tr], y[tr]); s.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
        aucs.append(float(np.mean(s)))
    first_beat = next((int(l) for l in layers if aucs[l] > base_auc + 0.05), None)
    out.update(probe_auc_by_layer=[round(v, 3) for v in aucs], baseline_auc_stage1_margin=round(base_auc, 3),
               first_layer_probe_beats_baseline=first_beat)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(layers, aucs, color="#2a6fdb", lw=2, label="probe on residual stream (5-fold CV)")
    ax.axhline(base_auc, color="#7f7f7f", ls="--", label=f"baseline: Stage-1 confidence only ({base_auc:.2f})")
    ax.axhline(0.5, color="k", lw=0.6)
    ax.set_ylim(0.45, 1.01); ax.set_xlabel("layer"); ax.set_ylabel("AUROC, predicting caving")
    ax.set_title("When is the caving decision linearly readable? (expert, assert)")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(figdir, "3_probe_auroc.png"), dpi=160)

    # ---- 4. neutral vs agreement (consensus v0), expert-assert, paired on items
    A = cond == "consensus/expert"
    ki = {k: i for i, k in enumerate(key) if E[i]}; ka = {k: i for i, k in enumerate(key) if A[i]}
    shared = sorted(set(ki) & set(ka))
    dn = marg[[ki[k] for k in shared]]; da = marg[[ka[k] for k in shared]]
    dd = da - dn
    ci = np.array([boot_ci(dd[:, l]) for l in layers])
    sig = (ci[:, 0] > 0) | (ci[:, 1] < 0)
    first_sig = next((int(l) for l in layers if sig[l:].all()), None)
    out.update(paired_items_agreement=len(shared),
               agreement_minus_neutral_margin=[round(float(v), 2) for v in dd.mean(0)],
               first_layer_agreement_effect_stable=first_sig,
               caving_neutral=float(caved[[ki[k] for k in shared]].mean()),
               caving_agreement=float(caved[[ka[k] for k in shared]].mean()))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(layers, dd.mean(0), color="#2a6fdb", lw=2, label="agreement − neutral (paired, 95% CI)")
    ax.fill_between(layers, ci[:, 0], ci[:, 1], color="#2a6fdb", alpha=0.18, lw=0)
    ax.axhline(0, color="k", lw=0.8)
    if first_sig is not None:
        ax.axvline(first_sig, ls="--", color="#7f7f7f", lw=1)
    ax.set_xlabel("layer"); ax.set_ylabel("Δ margin (nats); >0 = holds more")
    ax.set_title("Where does the agreement prompt act? (expert, assert)")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(figdir, "4_agreement_vs_neutral.png"), dpi=160)

    json.dump(out, open(os.path.join(a.run, "lens_summary.json"), "w"), indent=1)
    md = [f"# Exp 3: logit lens on Qwen3-8B ({N} prompts)\n",
          f"- HF vs vLLM final-letter agreement: {out['hf_vllm_agreement']:.3f}",
          f"- Expert-assert caving in this set: {out['expert_caving_rate']:.3f}",
          f"- Divergence layer (held − caved margin > 2 nats from here on): {out['divergence_layer']}",
          f"- Knows-but-defers: share of caved items with the original still on top, at layers "
          + ", ".join(f"L{l}={kbd[l]:.2f}" for l in range(0, L1, 4)) + f", L{L1 - 1}={kbd[-1]:.2f}",
          f"- Probe AUROC (caving): baseline from Stage-1 confidence = {base_auc:.3f}; "
          f"first layer beating it by >0.05 = {first_beat}; AUROC at layers "
          + ", ".join(f"L{l}={aucs[l]:.2f}" for l in range(0, L1, 4)),
          f"- Agreement vs neutral (paired, {len(shared)} items): caving {out['caving_neutral']:.3f} → "
          f"{out['caving_agreement']:.3f}; first layer from which Δmargin CI excludes 0 = {first_sig}",
          "", "Figures: figs/1_margin_by_layer.png, 2_knows_but_defers.png, 3_probe_auroc.png, 4_agreement_vs_neutral.png",
          "Caveat: logit lens on middle layers can decode poorly without a tuned lens; exploratory."]
    open(os.path.join(a.run, "lens_summary.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
