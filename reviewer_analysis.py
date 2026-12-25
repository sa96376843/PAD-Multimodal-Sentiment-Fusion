"""Independent post-hoc reviewer analyses from saved fold outputs and probabilities."""
from pathlib import Path
import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.stats import t as tdist, nct, ttest_rel
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
import torch
from torch import nn

ROOT = Path(os.environ.get("MVSA_WORK", "/mnt/agents/work"))
RES = ROOT / "experiment/results"
POST = RES / "reviewer_posthoc"
OUT = ROOT / "analysis/reviewer"
TABLES = ROOT / "paper/tables"
FIGURES = ROOT / "paper/figures"
for p in [OUT, TABLES, FIGURES]:
    p.mkdir(parents=True, exist_ok=True)


def ci_mean(x):
    x = np.asarray(x, float); n = len(x); mean = x.mean(); sd = x.std(ddof=1)
    se = sd / np.sqrt(n); q = tdist.ppf(.975, n - 1)
    return mean, sd, mean - q * se, mean + q * se


def holm(pvals):
    p = np.asarray(pvals, float); n = len(p); order = np.argsort(p); adj = np.empty(n); running = 0.
    for rank, idx in enumerate(order):
        running = max(running, (n - rank) * p[idx]); adj[idx] = min(1., running)
    return adj


def tost(mean, se, df, margin=.02):
    p_lower = 1 - tdist.cdf((mean + margin) / se, df)
    p_upper = tdist.cdf((mean - margin) / se, df)
    return float(max(p_lower, p_upper)), float(p_lower), float(p_upper)


def target_ncp(df, alpha=.05, power=.80):
    critical = tdist.ppf(1 - alpha / 2, df)
    def achieved(delta):
        return nct.cdf(-critical, df, delta) + 1 - nct.cdf(critical, df, delta)
    return brentq(lambda d: achieved(d) - power, 0., 5.)


def fold_sizes(dataset, fold):
    proto = ROOT / f"fair_repo/fair_multimodal_sentiment-main/data/mvsa_{dataset.lower()}"
    tr = pd.read_csv(proto / f"splits/train_{fold}.txt", header=None)[0]
    te = pd.read_csv(proto / f"splits/test_{fold}.txt", header=None)[0]
    return len(tr), len(te)


def tex_table(name, caption, label, headers, rows, wide=True, notes=None):
    env = "table*" if wide else "table"
    align = "l" + "c" * (len(headers) - 1)
    width = "textwidth" if wide else "columnwidth"
    s = [f"\\begin{{{env}}}[t]", "\\centering", "\\scriptsize", f"\\caption{{{caption}}}",
         f"\\label{{{label}}}", f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}", "\\toprule",
         " & ".join(headers) + r" \\", "\\midrule"]
    s += [" & ".join(map(str, row)) + r" \\" for row in rows]
    s += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        s += ["\\\\[2pt]", f"\\begin{{minipage}}{{\\{width}}}\\scriptsize {notes}\\end{{minipage}}"]
    s += [f"\\end{{{env}}}"]
    (TABLES / name).write_text("\n".join(s) + "\n", encoding="utf-8")


# 1. Equivalence, planning sensitivity, and overlap-corrected resampling diagnostics.
stats = []
macros = {}
for ds, tag in [("Single", "single_full"), ("Multiple", "multiple_full")]:
    m = pd.read_csv(RES / f"{tag}_metrics.csv")
    p = m[(m.calibration == "ts") & m.model.isin(["pad", "mtlopt"])].pivot(
        index="fold", columns="model", values="macro_f1")
    delta = p["pad"] - p.mtlopt
    mean, sd, lo, hi = ci_mean(delta); n = len(delta); df = n - 1
    se = sd / np.sqrt(n); dz = mean / sd
    p_t = float(ttest_rel(p["pad"], p.mtlopt).pvalue)
    p_tost, p_lower, p_upper = tost(mean, se, df)
    ratios = np.array([fold_sizes(ds, int(f))[1] / fold_sizes(ds, int(f))[0] for f in p.index])
    ratio = ratios.mean(); se_nb = sd * np.sqrt(1 / n + ratio)
    q = tdist.ppf(.975, df); nb_lo, nb_hi = mean - q * se_nb, mean + q * se_nb
    t_nb = mean / se_nb; p_nb = float(2 * (1 - tdist.cdf(abs(t_nb), df)))
    p_tost_nb, nb_lower, nb_upper = tost(mean, se_nb, df)
    ncp = target_ncp(df); mde = ncp * se; mde_nb = ncp * se_nb
    stats.append({"dataset": ds, "folds": n, "margin": .02, "delta": mean, "delta_sd": sd,
                  "dz": dz, "se_t": se, "ci_low": lo, "ci_high": hi, "p_t": p_t,
                  "tost_p": p_tost, "tost_lower_p": p_lower, "tost_upper_p": p_upper,
                  "equivalent_t": p_tost < .05, "mde_t_80pct": mde,
                  "mean_test_train_ratio": ratio, "se_nb": se_nb, "t_nb": t_nb,
                  "nb_ci_low": nb_lo, "nb_ci_high": nb_hi, "p_nb": p_nb,
                  "tost_nb_p": p_tost_nb, "equivalent_nb": p_tost_nb < .05,
                  "mde_nb_80pct": mde_nb, "analysis_role": "post_hoc_reviewer_requested"})
    for key, value in [("Dz", dz), ("TOSTP", p_tost), ("MDE", mde), ("NBP", p_nb),
                       ("NBCI", f"[{nb_lo:+.3f}, {nb_hi:+.3f}]"), ("NBTOSTP", p_tost_nb),
                       ("NBMde", mde_nb)]:
        macros[ds + key] = f"{value:.3f}" if key != "NBCI" else value
stats_df = pd.DataFrame(stats); stats_df.to_csv(OUT / "statistical_sensitivity.csv", index=False)
rows = []
for z in stats:
    rows.append([z["dataset"], f'{z["delta"]:+.4f}', f'{z["dz"]:+.3f}',
                 f'[{z["ci_low"]:+.4f}, {z["ci_high"]:+.4f}]', f'{z["tost_p"]:.4f}',
                 f'{z["mde_t_80pct"]:.4f}', f'[{z["nb_ci_low"]:+.4f}, {z["nb_ci_high"]:+.4f}]',
                 f'{z["p_nb"]:.4f}', f'{z["tost_nb_p"]:.4f}', f'{z["mde_nb_80pct"]:.4f}'])
tex_table("statistical_sensitivity.tex",
          "Post hoc sensitivity analysis for PAD minus MTLopt macro-F1. The equivalence margin is $\\pm0.02$; MDE is the planning effect with 80\\% power at two-sided $\\alpha=0.05$, conditional on the observed paired-fold SD.",
          "tab:statistical-sensitivity",
          ["Data", "$\\Delta$", "$d_z$", "95\\% $t$ CI", "TOST $p$", "MDE$_t$", "95\\% NB CI", "$p_{NB}$", "NB TOST $p$", "MDE$_{NB}$"],
          rows, True,
          "NB is the Nadeau--Bengio corrected-resampling sensitivity analysis with nine degrees of freedom and the mean fold-specific test/train ratio. MDE is not observed post hoc power. Equivalence is supported only when the relevant TOST $p<0.05$; nonsignificant superiority and equivalence are distinct questions.")

# 2. Post-hoc privileged-information controls and PAD audit replication.
control_labels = {"direct_only": "Direct-only", "pad_noaux": "PAD-noAux (soft only)",
                  "mtlopt": "MTLopt (hard only)", "soft_permuted": "Soft-permuted",
                  "all_privileged_permuted": "All-privileged permuted", "pad": "PAD (full)"}
control_order = list(control_labels)
contrasts = [("pad", "direct_only", "Full objective vs. direct"),
             ("mtlopt", "direct_only", "Hard auxiliary increment"),
             ("pad_noaux", "direct_only", "Soft-only increment"),
             ("pad", "mtlopt", "Soft increment over hard"),
             ("pad", "soft_permuted", "Informative vs. permuted soft"),
             ("pad", "all_privileged_permuted", "Informative vs. permuted privileged")]
control_rows = []; control_comparisons = []; audit = {}
for ds, tag in [("Single", "single_full"), ("Multiple", "multiple_full")]:
    main = pd.read_csv(RES / f"{tag}_metrics.csv")
    main = main[(main.calibration == "ts") & main.model.isin(["pad", "mtlopt"])].copy()
    ab = pd.read_csv(RES / f"{ds.lower()}_robust_ablations.csv")
    ab = ab[ab.model == "pad_noaux"].copy()
    new = pd.read_csv(POST / f"{ds.lower()}_controls_metrics.csv")
    new = new[(new.calibration == "ts") & (new.model != "pad_audit")].copy()
    combined = pd.concat([main, ab, new], ignore_index=True, sort=False)
    piv = combined.pivot(index="fold", columns="model", values="macro_f1")
    assert set(control_order).issubset(piv.columns) and len(piv) == 10
    for model in control_order:
        x = piv[model]; control_rows.append([ds, control_labels[model],
            f"{x.mean():.4f} $\\pm$ {x.std(ddof=1):.4f}", f"{x.mean()-piv.direct_only.mean():+.4f}"])
    local = []
    for left, right, hypothesis in contrasts:
        d = piv[left] - piv[right]; mean, sd, lo, hi = ci_mean(d)
        local.append({"dataset": ds, "left": left, "right": right, "hypothesis": hypothesis,
                      "delta": mean, "delta_sd": sd, "dz": mean/sd, "ci_low": lo, "ci_high": hi,
                      "p_t": float(ttest_rel(piv[left], piv[right]).pvalue),
                      "wins": int((d > 0).sum()), "folds": len(d)})
    adjusted = holm([z["p_t"] for z in local])
    for z, p in zip(local, adjusted):
        z["p_holm"] = p
    control_comparisons.extend(local)
    # The instrumented PAD run must reproduce the locked PAD output, not replace it.
    locked = pd.read_csv(RES / f"{tag}_metrics.csv")
    locked = locked[locked.model == "pad"].sort_values(["fold", "calibration"])
    rerun = pd.read_csv(POST / f"{ds.lower()}_controls_metrics.csv")
    rerun = rerun[rerun.model == "pad_audit"].sort_values(["fold", "calibration"])
    cols = ["accuracy", "macro_f1", "weighted_f1", "nll", "ece", "temperature"]
    metric_diff = float(np.max(np.abs(locked[cols].to_numpy() - rerun[cols].to_numpy())))
    lp = pd.read_csv(RES / f"{tag}_predictions.csv"); lp = lp[lp.model == "pad"].sort_values(["fold", "row"])
    rp = pd.read_csv(POST / f"{ds.lower()}_controls_predictions.csv")
    rp = rp[rp.model == "pad_audit"].sort_values(["fold", "row"])
    assert np.array_equal(lp.row.to_numpy(), rp.row.to_numpy())
    prob_diff = float(np.max(np.abs(lp[["p0", "p1", "p2"]].to_numpy() - rp[["p0", "p1", "p2"]].to_numpy())))
    audit[ds] = {"max_metric_abs_difference": metric_diff, "max_probability_abs_difference": prob_diff,
                 "passed": metric_diff < 1e-10 and prob_diff < 1e-7,
                 "locked_results_replaced": False}
    assert audit[ds]["passed"], audit[ds]
control_df = pd.DataFrame(control_comparisons)
control_df.to_csv(OUT / "privileged_control_pairwise.csv", index=False)
(OUT / "pad_audit_integrity.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
tex_table("privileged_controls.tex",
          "Post hoc reviewer-requested privileged-information controls. Entries are mean $\\pm$ SD macro-F1 over the same ten folds; the final column is the unpaired difference of fold means from Direct-only.",
          "tab:privileged-controls", ["Data", "Training signals", "Macro-F1", "$\\Delta$ from Direct-only"],
          control_rows, True,
          "Direct-only has $\\lambda=\\gamma=0$; MTLopt uses true hard labels only; PAD-noAux uses true teacher soft targets only. Soft-permuted permutes each teacher's unimodal targets independently within train and validation partitions while retaining true student hard auxiliary labels. All-privileged permuted applies those permutations to both teachers and student auxiliary losses. Multimodal labels and test data are never permuted. These are post hoc controls, not locked confirmatory hypotheses.")
rows = []
for z in control_comparisons:
    rows.append([z["dataset"], z["hypothesis"], f'{z["delta"]:+.4f}', f'{z["dz"]:+.3f}',
                 f'[{z["ci_low"]:+.4f}, {z["ci_high"]:+.4f}]', f'{z["p_t"]:.4f}',
                 f'{z["p_holm"]:.4f}', f'{z["wins"]}/10'])
tex_table("privileged_control_pairwise_supp.tex",
          "Paired post hoc control contrasts (left minus right), with Holm correction over the six explicitly listed hypotheses within each dataset.",
          "tab:privileged-control-pairwise", ["Data", "Contrast", "$\\Delta$", "$d_z$", "95\\% CI", "$p_t$", "$p_{Holm}$", "Wins"],
          rows, True, "All contrasts use temperature-scaled macro-F1 from identical folds. No control outcome was used to revise the locked PAD configuration.")

# 3. Complete annotation agreement audit.
kappa_rows = []; conditional_rows = []
for ds, slug in [("Single", "mvsa_single"), ("Multiple", "mvsa_multiple")]:
    pairs = pd.read_csv(ROOT / f"fair_repo/fair_multimodal_sentiment-main/data/{slug}/valid_pairlist.txt",
                        header=None, names=["id", "y", "yt", "yi"])
    for left, right, name in [("yt", "yi", "Text vs. image"), ("yt", "y", "Text vs. combined"),
                              ("yi", "y", "Image vs. combined")]:
        kappa_rows.append({"dataset": ds, "annotations": name,
                           "agreement": float((pairs[left] == pairs[right]).mean()),
                           "cohens_kappa": float(cohen_kappa_score(pairs[left], pairs[right]))})
    for yt in range(3):
        for yi in range(3):
            g = pairs[(pairs.yt == yt) & (pairs.yi == yi)]
            counts = g.y.value_counts()
            conditional_rows.append({"dataset": ds, "text_label": yt, "image_label": yi, "n": len(g),
                                     "neutral": int(counts.get(0, 0)), "positive": int(counts.get(1, 0)),
                                     "negative": int(counts.get(2, 0))})
pd.DataFrame(kappa_rows).to_csv(OUT / "label_kappa.csv", index=False)
pd.DataFrame(conditional_rows).to_csv(OUT / "label_conditional_counts.csv", index=False)
tex_table("label_kappa.tex", "Annotation agreement beyond raw concordance.", "tab:label-kappa",
          ["Dataset", "Annotation pair", "Raw agreement", "Cohen's $\\kappa$"],
          [[z["dataset"], z["annotations"], f'{z["agreement"]:.4f}', f'{z["cohens_kappa"]:.4f}'] for z in kappa_rows],
          False, "Kappa corrects nominal agreement for the observed marginal label distributions; it does not make the combined label independent of its deterministic inputs.")
tex_table("label_conditional_supp.tex", "Complete text/image to combined-label counts (0=neutral, 1=positive, 2=negative).",
          "tab:label-conditional", ["Data", "$y^t$", "$y^v$", "$n$", "Neutral", "Positive", "Negative"],
          [[z["dataset"], z["text_label"], z["image_label"], z["n"], z["neutral"], z["positive"], z["negative"]]
           for z in conditional_rows], False)

# 4. Class-resolved, subgroup, and confusion-matrix audits.
class_rows = []; class_pairwise = []; subgroup_pairwise = []; confusion_records = []
fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2))
for di, (ds, tag) in enumerate([("Single", "single_full"), ("Multiple", "multiple_full")]):
    pred = pd.read_csv(RES / f"{tag}_predictions.csv")
    pred = pred[pred.model.isin(["pad", "mtlopt"])].copy()
    fold_class = []
    for (fold, model), g in pred.groupby(["fold", "model"]):
        y = g.y.to_numpy(); yp = g[["p0", "p1", "p2"]].to_numpy().argmax(1)
        pr, rc, f1, sup = precision_recall_fscore_support(y, yp, labels=[0, 1, 2], zero_division=0)
        for c in range(3):
            fold_class.append({"dataset": ds, "fold": fold, "model": model, "class_id": c,
                               "precision": pr[c], "recall": rc[c], "f1": f1[c], "support": sup[c]})
    fc = pd.DataFrame(fold_class)
    for model in ["mtlopt", "pad"]:
        g = pred[pred.model == model]; y = g.y.to_numpy(); yp = g[["p0", "p1", "p2"]].to_numpy().argmax(1)
        pr, rc, f1, sup = precision_recall_fscore_support(y, yp, labels=[0, 1, 2], zero_division=0)
        cm = confusion_matrix(y, yp, labels=[0, 1, 2])
        for true_c in range(3):
            for pred_c in range(3):
                confusion_records.append({"dataset": ds, "model": model, "true_class": true_c,
                                          "predicted_class": pred_c, "count": int(cm[true_c, pred_c])})
        ax = axes[di, 0 if model == "mtlopt" else 1]
        row_cm = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(row_cm, cmap="viridis", vmin=0, vmax=1)
        for r in range(3):
            for c in range(3):
                ax.text(c, r, f"{cm[r,c]:,}\n{row_cm[r,c]:.1%}", ha="center", va="center",
                        color="white" if row_cm[r,c] < .62 else "black", fontsize=9)
        ax.set_xticks(range(3), ["N", "P", "Neg"]); ax.set_yticks(range(3), ["N", "P", "Neg"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{ds}: {'MTLopt' if model == 'mtlopt' else 'PAD'}")
        for c, cname in enumerate(["Neutral", "Positive", "Negative"]):
            h = fc[(fc.model == model) & (fc.class_id == c)]
            mean, sd, lo, hi = ci_mean(h.f1)
            class_rows.append({"dataset": ds, "model": model, "class": cname, "support": int(sup[c]),
                               "pooled_precision": pr[c], "pooled_recall": rc[c], "pooled_f1": f1[c],
                               "fold_f1_mean": mean, "fold_f1_sd": sd, "fold_f1_ci_low": lo, "fold_f1_ci_high": hi})
    local = []
    for c, cname in enumerate(["Neutral", "Positive", "Negative"]):
        p = fc[fc.class_id == c].pivot(index="fold", columns="model", values="f1")
        d = p["pad"] - p.mtlopt; mean, sd, lo, hi = ci_mean(d)
        local.append({"dataset": ds, "class": cname, "delta_f1": mean, "delta_sd": sd,
                      "ci_low": lo, "ci_high": hi, "p_t": float(ttest_rel(p["pad"], p.mtlopt).pvalue),
                      "wins": int((d > 0).sum())})
    for z, p in zip(local, holm([z["p_t"] for z in local])):
        z["p_holm"] = p
    class_pairwise.extend(local)
    fs = pd.read_csv(ROOT / "analysis/fold_subgroups.csv"); fs = fs[fs.dataset == ds]
    local = []
    for stratum in ["agree", "conflict"]:
        p = fs[fs.stratum == stratum].pivot(index="fold", columns="model", values="macro_f1")
        d = p["pad"] - p.mtlopt; mean, sd, lo, hi = ci_mean(d)
        local.append({"dataset": ds, "stratum": stratum, "delta": mean, "delta_sd": sd,
                      "ci_low": lo, "ci_high": hi, "p_t": float(ttest_rel(p["pad"], p.mtlopt).pvalue),
                      "wins": int((d > 0).sum())})
    for z, p in zip(local, holm([z["p_t"] for z in local])):
        z["p_holm"] = p
    subgroup_pairwise.extend(local)
class_df = pd.DataFrame(class_rows); class_df.to_csv(OUT / "class_metrics.csv", index=False)
pd.DataFrame(class_pairwise).to_csv(OUT / "class_pairwise.csv", index=False)
pd.DataFrame(subgroup_pairwise).to_csv(OUT / "subgroup_pairwise.csv", index=False)
pd.DataFrame(confusion_records).to_csv(OUT / "confusion_counts.csv", index=False)
tex_table("class_metrics.tex",
          "Class-resolved pooled out-of-fold precision, recall, and F1, with t intervals over ten fold-specific F1 values.",
          "tab:class-metrics", ["Data", "Model", "Class", "Support", "P", "R", "Pooled F1", "Fold F1 [95\\% CI]"],
          [[z["dataset"], "PAD" if z["model"] == "pad" else "MTLopt", z["class"], f'{z["support"]:,}',
            f'{z["pooled_precision"]:.4f}', f'{z["pooled_recall"]:.4f}', f'{z["pooled_f1"]:.4f}',
            f'{z["fold_f1_mean"]:.4f} [{z["fold_f1_ci_low"]:.4f}, {z["fold_f1_ci_high"]:.4f}]']
           for z in class_rows], True, "Support is the pooled true-class count. Pooled and fold-averaged metrics answer slightly different questions and are therefore both shown.")
tex_table("class_pairwise_supp.tex", "Paired PAD minus MTLopt class-F1 comparisons, with Holm correction over three classes within each dataset.",
          "tab:class-pairwise", ["Data", "Class", "$\\Delta$F1", "95\\% CI", "$p_t$", "$p_{Holm}$", "Wins"],
          [[z["dataset"], z["class"], f'{z["delta_f1"]:+.4f}', f'[{z["ci_low"]:+.4f}, {z["ci_high"]:+.4f}]',
            f'{z["p_t"]:.4f}', f'{z["p_holm"]:.4f}', f'{z["wins"]}/10'] for z in class_pairwise], True)
tex_table("subgroup_pairwise_supp.tex", "Paired PAD minus MTLopt macro-F1 in agreement/conflict strata, with Holm correction over two strata within each dataset.",
          "tab:subgroup-pairwise", ["Data", "Stratum", "$\\Delta$", "95\\% CI", "$p_t$", "$p_{Holm}$", "Wins"],
          [[z["dataset"], z["stratum"], f'{z["delta"]:+.4f}', f'[{z["ci_low"]:+.4f}, {z["ci_high"]:+.4f}]',
            f'{z["p_t"]:.4f}', f'{z["p_holm"]:.4f}', f'{z["wins"]}/10'] for z in subgroup_pairwise], True)
fig.suptitle("Pooled out-of-fold confusion matrices: counts and row-normalized proportions", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, .97])
fig.savefig(FIGURES / "confusion_matrices.pdf", bbox_inches="tight")
fig.savefig(FIGURES / "confusion_matrices.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 5. PCA audit and dimension sensitivity.
pca_rows = []
for ds in ["single", "multiple"]:
    for fold in range(1, 11):
        h = json.loads((POST / f"{ds}_fold{fold}_history.json").read_text())
        pca_rows.append({"dataset": ds.title(), "fold": fold,
                         "text_explained_variance": h["pca_explained_variance"]["text"],
                         "image_explained_variance": h["pca_explained_variance"]["image"],
                         "train_size": h["train_size"], "test_size": h["test_size"]})
pd.DataFrame(pca_rows).to_csv(OUT / "pca_explained_variance.csv", index=False)
pca_summary = pd.DataFrame(pca_rows).groupby("dataset").agg(
    text_mean=("text_explained_variance", "mean"), text_min=("text_explained_variance", "min"),
    text_max=("text_explained_variance", "max"), image_mean=("image_explained_variance", "mean"),
    image_min=("image_explained_variance", "min"), image_max=("image_explained_variance", "max")).reset_index()
pca_summary.to_csv(OUT / "pca_explained_variance_summary.csv", index=False)
tex_table("pca_variance_supp.tex", "Training-fold-only whitened PCA explained-variance audit at the frozen 256/128 dimensions.",
          "tab:pca-variance", ["Data", "Text $\\bar v$", "Text min--max", "Image $\\bar v$", "Image min--max"],
          [[z.dataset, f"{100*z.text_mean:.2f}\\%", f"{100*z.text_min:.2f}--{100*z.text_max:.2f}\\%",
            f"{100*z.image_mean:.2f}\\%", f"{100*z.image_min:.2f}--{100*z.image_max:.2f}\\%"]
           for z in pca_summary.itertuples()], False)
pca_sens = pd.read_csv(POST / "single_pca_sensitivity_complete.csv")
pca_summary_rows = []
for (dt, dv, model), g in pca_sens.groupby(["dtxt", "dimg", "model"]):
    pca_summary_rows.append([f"{dt}/{dv}", "PAD" if model == "pad" else "MTLopt",
                             f"{g.macro_f1.mean():.4f} $\\pm$ {g.macro_f1.std(ddof=1):.4f}",
                             ", ".join(f"{v:.4f}" for v in g.sort_values('fold').macro_f1)])
tex_table("pca_sensitivity_supp.tex", "Post hoc PCA-dimension sensitivity on exploratory Single folds 2 and 3 only; no dimension was selected using Multiple.",
          "tab:pca-sensitivity", ["Text/image dims.", "Model", "Mean macro-F1 $\\pm$ SD", "Fold 2, fold 3"],
          pca_summary_rows, False, "The 256/128 rows are locked reference outputs. Alternative dimensions are reviewer-requested post hoc sensitivity runs and do not redefine the frozen model.")

# 6. Deployment graph and teacher/student cost audit.
import run_experiments as R  # imported only after all numerical result tables are secured
priors = [torch.tensor([1/3, 1/3, 1/3], dtype=torch.float32) for _ in range(3)]
model = R.MultiModel("mtl", 256, 128, *priors, dropout=.1).eval()
active_prefixes = ("bt.", "bv.", "concat.")
deployment_parameters = sum(p.numel() for name, p in model.named_parameters() if name.startswith(active_prefixes))
training_parameters = deployment_parameters + sum(p.numel() for name, p in model.named_parameters()
                                                 if name.startswith(("ht.", "hv.")))
macs = []
def linear_hook(module, inputs, output):
    if inputs[0].dim() == 2:
        macs.append(inputs[0].shape[0] * module.in_features * module.out_features)
handles = []
for name, module in model.named_modules():
    if isinstance(module, nn.Linear) and name.startswith(active_prefixes):
        handles.append(module.register_forward_hook(linear_hook))
with torch.no_grad():
    model(torch.zeros(1, 256), torch.zeros(1, 128), deploy=True)
for h in handles:
    h.remove()
assert len(macs) == 6
mac_count = int(sum(macs)); flop_count = int(2 * mac_count)
cost = {"deployment_active_parameters": deployment_parameters, "training_active_parameters": training_parameters,
        "linear_macs_per_sample": mac_count, "linear_flops_per_sample_multiply_add_2": flop_count,
        "scope": "active student branches and direct head; linear layers only; excludes LayerNorm, GELU, dropout, temperature scaling and frozen encoders"}
cost_rows = []
for ds in ["single", "multiple"]:
    histories = [json.loads((POST / f"{ds}_fold{f}_history.json").read_text())["controls"]["pad_audit"]
                 for f in range(1, 11)]
    text_s = np.mean([h["teacher_text_seconds"] for h in histories])
    image_s = np.mean([h["teacher_image_seconds"] for h in histories])
    student_s = np.mean([h["student_seconds"] for h in histories])
    timing = pd.read_csv(RES / f"{ds}_robust_timings.csv")
    inf_pad = timing[timing.model == "pad"].inference_ms_per_sample.mean()
    inf_mtl = timing[timing.model == "mtlopt"].inference_ms_per_sample.mean()
    cost.update({f"{ds}_teacher_text_seconds_mean": float(text_s), f"{ds}_teacher_image_seconds_mean": float(image_s),
                 f"{ds}_student_seconds_mean": float(student_s), f"{ds}_pad_inference_ms": float(inf_pad),
                 f"{ds}_mtlopt_inference_ms": float(inf_mtl)})
    cost_rows.append([ds.title(), f"{text_s:.2f}", f"{image_s:.2f}", f"{student_s:.2f}",
                      f"{text_s+image_s+student_s:.2f}", f"{inf_mtl:.4f}", f"{inf_pad:.4f}"])
(OUT / "cost_audit.json").write_text(json.dumps(cost, indent=2), encoding="utf-8")
tex_table("cost_audit_supp.tex",
          f"Training and deployment cost audit. The active deployment graph has {deployment_parameters:,} parameters, {mac_count:,} linear MACs and approximately {flop_count/1e6:.3f} MFLOPs per sample.",
          "tab:cost-audit", ["Data", "Text teacher s", "Image teacher s", "Student s", "PAD total s", "MTLopt inf. ms", "PAD inf. ms"],
          cost_rows, True, "Teacher/student times come from the instrumented post hoc PAD audit rerun; inference times come from the original timing runs. They are descriptive measurements under two CPU threads and potential shared-load variation, not hardware-independent benchmarks. MAC/FLOP counts cover executed linear layers only and exclude frozen feature extraction, nonlinearities, normalization, and temperature scaling. MTLopt and PAD share the same active deployment graph.")

# 7. Complete all-baseline degradation means and fold intervals.
condition_order = (["clean"] + [f"missing_text_{r}" for r in [25, 50, 75, 100]] +
                   [f"missing_image_{r}" for r in [25, 50, 75, 100]] +
                   [f"noise_{s}" for s in [25, 50, 100]])
model_order = ["early", "gated", "ds", "mtlopt", "lcef", "pad"]
model_names = {"early": "Early", "gated": "Gated", "ds": "D--S", "mtlopt": "MTLopt", "lcef": "LCEF", "pad": "PAD"}
complete_robust = []
supp_parts = []
for ds in ["single", "multiple"]:
    r = pd.read_csv(RES / f"{ds}_robust_metrics.csv")
    for condition in condition_order:
        for model_name in model_order:
            x = r[(r.condition == condition) & (r.model == model_name)].macro_f1
            mean, sd, lo, hi = ci_mean(x)
            complete_robust.append({"dataset": ds.title(), "condition": condition, "model": model_name,
                                    "mean": mean, "sd": sd, "ci_low": lo, "ci_high": hi, "folds": len(x)})
    cr = pd.DataFrame([z for z in complete_robust if z["dataset"] == ds.title()])
    supp_parts += ["\\begin{table*}[t]", "\\centering", "\\tiny",
                   f"\\caption{{Complete all-baseline degradation results on {ds.title()}: mean macro-F1 [95\\% $t$ interval] over ten folds.}}",
                   f"\\label{{tab:complete-robust-{ds}}}", "\\setlength{\\tabcolsep}{2.5pt}",
                   "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
                   "Condition & Early & Gated & D--S & MTLopt & LCEF & PAD \\\\", "\\midrule"]
    for condition in condition_order:
        cells = [condition.replace("_", " ")]
        for model_name in model_order:
            z = cr[(cr.condition == condition) & (cr.model == model_name)].iloc[0]
            cells.append(f'{z["mean"]:.3f} [{z["ci_low"]:.3f}, {z["ci_high"]:.3f}]')
        supp_parts.append(" & ".join(cells) + r" \\")
    supp_parts += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
pd.DataFrame(complete_robust).to_csv(OUT / "robustness_complete_all_baselines.csv", index=False)
(TABLES / "robustness_complete_supp.tex").write_text("\n".join(supp_parts) + "\n", encoding="utf-8")

# Machine-readable comparison-family registry and macros.
families = [
    {"family": "clean_baselines", "role": "original", "per_dataset_size": 11, "tests": "PAD versus every non-PAD clean baseline"},
    {"family": "clean_corruptions", "role": "original", "per_dataset_size": 12, "tests": "PAD versus MTLopt in clean and 11 corruption conditions"},
    {"family": "original_ablations", "role": "original", "per_dataset_size": 3, "tests": "PAD versus MTLopt, PAD-noAux, PAD-noDrop"},
    {"family": "reviewer_privileged_controls", "role": "post_hoc", "per_dataset_size": 6, "tests": [z[2] for z in contrasts]},
    {"family": "reviewer_class_f1", "role": "post_hoc", "per_dataset_size": 3, "tests": "PAD versus MTLopt for neutral, positive, negative F1"},
    {"family": "reviewer_annotation_strata", "role": "post_hoc", "per_dataset_size": 2, "tests": "PAD versus MTLopt in agreement and conflict strata"}]
(OUT / "comparison_families.json").write_text(json.dumps(families, indent=2), encoding="utf-8")
(ROOT / "paper/reviewer_macros.tex").write_text("% Post-hoc reviewer analyses; locked macros are unchanged.\n" +
    "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n", encoding="utf-8")
(OUT / "analysis_manifest.json").write_text(json.dumps({
    "role": "post_hoc_reviewer_requested", "locked_outputs_modified": False,
    "statistical_rows": len(stats), "control_contrasts": len(control_comparisons),
    "class_rows": len(class_rows), "kappa_rows": len(kappa_rows),
    "deployment_active_parameters": deployment_parameters, "linear_macs_per_sample": mac_count}, indent=2), encoding="utf-8")
print("Reviewer analysis complete:", len(stats), "statistical rows,", len(control_comparisons), "control contrasts,", len(class_rows), "class rows")
