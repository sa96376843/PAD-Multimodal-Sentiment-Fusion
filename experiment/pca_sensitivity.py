"""Post-hoc PCA-dimension sensitivity on exploratory Single folds 2 and 3 only."""
from pathlib import Path
import argparse, json, os, time
import numpy as np
import pandas as pd
import run_experiments as R

ROOT = Path(os.environ.get("MVSA_WORK", "/mnt/agents/work"))
OUT = ROOT / "experiment" / "results" / "reviewer_posthoc"
OUT.mkdir(parents=True, exist_ok=True)


def atomic_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    path = OUT / "single_pca_sensitivity.csv"
    old = pd.read_csv(path) if args.resume and path.exists() else pd.DataFrame()
    records = old.to_dict("records") if len(old) else []
    completed = set(zip(old.fold, old.dtxt, old.dimg, old.model)) if len(old) else set()
    proto = ROOT / "fair_repo/fair_multimodal_sentiment-main/data/mvsa_single"
    pairs = pd.read_csv(proto / "valid_pairlist.txt", header=None, names=["id", "y", "yt", "yi"])
    tx = np.load(ROOT / "experiment/features/text_features.npz")
    vx = np.load(ROOT / "experiment/features/image_features.npz")
    assert np.array_equal(tx["ids"], pairs.id.values) and np.array_equal(vx["ids"], pairs.id.values)
    XT, XV = tx["x"], vx["x"]
    Y, YT, YI = [pairs[c].values.astype(int) for c in ["y", "yt", "yi"]]
    for fold in args.folds:
        tr = pd.read_csv(proto / f"splits/train_{fold}.txt", header=None)[0].values.astype(int)
        va = pd.read_csv(proto / f"splits/val_{fold}.txt", header=None)[0].values.astype(int)
        te = pd.read_csv(proto / f"splits/test_{fold}.txt", header=None)[0].values.astype(int)
        for dtxt, dimg in [(128, 64), (512, 256)]:
            if all((fold, dtxt, dimg, model) in completed for model in ["mtlopt", "pad"]):
                continue
            (xtt, (_, xta, xte), vart), (xvv, (_, xva, xve), varv) = R.project_features(
                tr, [tr, va, te], XT, XV, dtxt=dtxt, dimg=dimg)
            data = (xtt, xvv, Y[tr], YT[tr], YI[tr], xta, xva, Y[va], YT[va], YI[va])
            for model_name in ["mtlopt", "pad"]:
                if (fold, dtxt, dimg, model_name) in completed:
                    continue
                started = time.perf_counter()
                model, info = R.train_model(model_name, data, seed=1000 + fold, max_epochs=100,
                                            aux_weight=.5, distill_weight=.4)
                pv = R.predict(model, xta, xva)["p"]
                T = R.fit_temperature(Y[va], pv)
                p = R.temperature_scale(R.predict(model, xte, xve)["p"], T)
                row = R.metric_dict(Y[te], p); row["ece"] = R.ece(Y[te], p)
                row.update({"dataset": "single", "fold": fold, "model": model_name,
                            "dtxt": dtxt, "dimg": dimg, "temperature": T,
                            "pca_text_variance": float(vart), "pca_image_variance": float(varv),
                            "best_epoch": info["best_epoch"], "seconds": time.perf_counter() - started,
                            "analysis_role": "post_hoc_reviewer_requested"})
                records.append(row)
                atomic_csv(pd.DataFrame(records), path)
                print(f"fold={fold} dims={dtxt}/{dimg} model={model_name} F1={row['macro_f1']:.6f}", flush=True)
    # Append the locked 256/128 reference values without rerunning or altering them.
    reference = pd.read_csv(ROOT / "experiment/results/single_full_metrics.csv")
    reference = reference[(reference.calibration == "ts") & reference.fold.isin(args.folds) &
                          reference.model.isin(["mtlopt", "pad"])].copy()
    reference["dtxt"] = 256; reference["dimg"] = 128
    reference["analysis_role"] = "locked_reference_for_post_hoc_sensitivity"
    keep = ["dataset", "fold", "model", "dtxt", "dimg", "accuracy", "macro_f1", "weighted_f1",
            "nll", "ece", "temperature", "analysis_role"]
    alternatives = pd.read_csv(path)
    combined = pd.concat([alternatives[keep], reference[keep]], ignore_index=True)
    combined = combined.sort_values(["fold", "dtxt", "dimg", "model"])
    atomic_csv(combined, OUT / "single_pca_sensitivity_complete.csv")
    print(combined.groupby(["dtxt", "dimg", "model"]).macro_f1.agg(["mean", "std"]), flush=True)


if __name__ == "__main__":
    main()
