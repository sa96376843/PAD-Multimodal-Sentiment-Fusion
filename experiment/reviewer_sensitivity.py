"""Post-hoc reviewer-requested controls; never modifies locked experiment outputs.

Controls use the original fixed folds, features, projections, seeds, and model graph.
soft_permuted trains teachers on independently permuted unimodal targets while the
student retains true hard auxiliary targets. all_privileged_permuted uses those same
permuted targets for both teachers and student auxiliary losses. The multimodal target,
validation early-stopping target, and test labels are never permuted.
"""
from pathlib import Path
import argparse, copy, hashlib, json, os, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, log_loss

import run_experiments as base

ROOT = Path(os.environ.get("MVSA_WORK", "/mnt/agents/work"))
EXP = ROOT / "experiment"
OUT = EXP / "results" / "reviewer_posthoc"
OUT.mkdir(parents=True, exist_ok=True)
CONTROLS = ["direct_only", "soft_permuted", "all_privileged_permuted", "pad_audit"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def permute_labels(y_train, y_val, seed):
    """Independently permute train/validation targets, preserving each marginal exactly."""
    rng = np.random.default_rng(seed)
    return y_train[rng.permutation(len(y_train))], y_val[rng.permutation(len(y_val))]


def train_pad_control(data, seed, control, max_epochs=100):
    """Instrumented replica of train_pad with explicitly isolated privileged signals."""
    xt, xv, y, yt, yi, xtv, xvv, yv, ytv, yiv = data
    yt_teacher, yi_teacher = yt, yi
    ytv_teacher, yiv_teacher = ytv, yiv
    yt_student, yi_student = yt, yi
    permutation_audit = {"applied": False}
    if control in ["soft_permuted", "all_privileged_permuted"]:
        yt_teacher, ytv_teacher = permute_labels(yt, ytv, 500000 + seed * 10 + 1)
        yi_teacher, yiv_teacher = permute_labels(yi, yiv, 500000 + seed * 10 + 2)
        permutation_audit = {
            "applied": True,
            "scope": "teacher_only" if control == "soft_permuted" else "teacher_and_student_auxiliary",
            "text_train_agreement_with_original": float(np.mean(yt_teacher == yt)),
            "image_train_agreement_with_original": float(np.mean(yi_teacher == yi)),
            "train_val_permuted_independently": True,
            "multimodal_labels_permuted": False,
        }
        if control == "all_privileged_permuted":
            yt_student, yi_student = yt_teacher, yi_teacher

    start = time.perf_counter()
    tt, it = base.train_teacher(xt, yt_teacher, xtv, ytv_teacher, seed + 11, max_epochs)
    teacher_text_seconds = time.perf_counter() - start
    start = time.perf_counter()
    ti, ii = base.train_teacher(xv, yi_teacher, xvv, yiv_teacher, seed + 23, max_epochs)
    teacher_image_seconds = time.perf_counter() - start

    # Match the original PAD student initialization and optimization exactly.
    seed_all = base.seed_all
    seed_all(seed)
    priors = [torch.tensor(np.bincount(a, minlength=3) / len(a), dtype=torch.float32)
              for a in [y, yt_student, yi_student]]
    model = base.MultiModel("mtl", xt.shape[1], xv.shape[1], *priors, dropout=.1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    weights = []
    for a in [y, yt_student, yi_student]:
        freq = np.bincount(a, minlength=3) / len(a)
        w = 1 / np.sqrt(np.maximum(freq, 1e-5)); w = w / w.mean()
        weights.append(torch.tensor(w, dtype=torch.float32))
    dl = DataLoader(
        TensorDataset(torch.tensor(xt, dtype=torch.float32), torch.tensor(xv, dtype=torch.float32),
                      torch.tensor(y), torch.tensor(yt_student), torch.tensor(yi_student)),
        batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(seed))
    tx = torch.tensor(xtv, dtype=torch.float32); vx = torch.tensor(xvv, dtype=torch.float32)
    best = -1; state = None; pat = 0; history = []
    student_start = time.perf_counter()
    for ep in range(max_epochs):
        model.train()
        for bt, bv, by, byt, byi in dl:
            opt.zero_grad(); out = model(bt, bv, train=True); p = out["p"].clamp_min(1e-7)
            loss = torch.nn.functional.nll_loss(p.log(), by, weight=weights[0])
            loss = loss + .5 * torch.nn.functional.nll_loss(
                out["pt"].clamp_min(1e-7).log(), byt, weight=weights[1])
            loss = loss + .5 * torch.nn.functional.nll_loss(
                out["pi"].clamp_min(1e-7).log(), byi, weight=weights[2])
            with torch.no_grad():
                qt = torch.softmax(tt(bt), 1); qi = torch.softmax(ti(bv), 1)
            loss = loss + .4 * (
                torch.nn.functional.kl_div(out["pt"].clamp_min(1e-7).log(), qt, reduction="batchmean") +
                torch.nn.functional.kl_div(out["pi"].clamp_min(1e-7).log(), qi, reduction="batchmean"))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(tx, vx)["p"].numpy()
        score = f1_score(yv, pv.argmax(1), average="macro")
        nll = log_loss(yv, pv, labels=[0, 1, 2])
        history.append({"epoch": ep + 1, "val_macro_f1": float(score), "val_nll": float(nll)})
        if score > best + 1e-5:
            best = score; state = copy.deepcopy(model.state_dict()); pat = 0; best_ep = ep + 1
        else:
            pat += 1
            if pat >= 15:
                break
    student_seconds = time.perf_counter() - student_start
    model.load_state_dict(state); model.eval()
    info = {"best_epoch": best_ep, "best_val_macro_f1": float(best), "history": history,
            "teacher_text": it, "teacher_image": ii,
            "teacher_text_seconds": teacher_text_seconds,
            "teacher_image_seconds": teacher_image_seconds,
            "student_seconds": student_seconds,
            "total_seconds": teacher_text_seconds + teacher_image_seconds + student_seconds,
            "permutation_audit": permutation_audit}
    return model, info


def train_control(control, data, seed, max_epochs=100):
    if control == "direct_only":
        start = time.perf_counter()
        model, info = base.train_model("mtl", data, seed=seed, max_epochs=max_epochs,
                                       dropout=.1, aux_weight=0., distill_weight=0.)
        info.update({"teacher_text_seconds": 0., "teacher_image_seconds": 0.,
                     "student_seconds": time.perf_counter() - start,
                     "total_seconds": time.perf_counter() - start,
                     "permutation_audit": {"applied": False}})
        return model, info
    if control == "pad_audit":
        return train_pad_control(data, seed, "pad_audit", max_epochs)
    return train_pad_control(data, seed, control, max_epochs)


def atomic_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_json(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["single", "multiple"], required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--controls", nargs="+", default=CONTROLS, choices=CONTROLS)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    proto = ROOT / f"fair_repo/fair_multimodal_sentiment-main/data/mvsa_{args.dataset}"
    featdir = EXP / ("features" if args.dataset == "single" else "features_multiple")
    pairs = pd.read_csv(proto / "valid_pairlist.txt", header=None, names=["id", "y", "yt", "yi"])
    tx = np.load(featdir / "text_features.npz"); vx = np.load(featdir / "image_features.npz")
    assert np.array_equal(tx["ids"], pairs.id.values) and np.array_equal(vx["ids"], pairs.id.values)
    XT, XV = tx["x"], vx["x"]
    Y, YT, YI = pairs.y.values.astype(int), pairs.yt.values.astype(int), pairs.yi.values.astype(int)
    for fold in args.folds:
        metric_path = OUT / f"{args.dataset}_fold{fold}_metrics.csv"
        pred_path = OUT / f"{args.dataset}_fold{fold}_predictions.csv"
        history_path = OUT / f"{args.dataset}_fold{fold}_history.json"
        if args.resume and metric_path.exists() and pred_path.exists() and history_path.exists():
            print(f"skip completed {args.dataset} fold {fold}", flush=True)
            continue
        tr = pd.read_csv(proto / f"splits/train_{fold}.txt", header=None)[0].values.astype(int)
        va = pd.read_csv(proto / f"splits/val_{fold}.txt", header=None)[0].values.astype(int)
        te = pd.read_csv(proto / f"splits/test_{fold}.txt", header=None)[0].values.astype(int)
        (xtt, (xtr, xta, xte), vart), (xvv, (xvr, xva, xve), varv) = base.project_features(
            tr, [tr, va, te], XT, XV)
        data = (xtt, xvv, Y[tr], YT[tr], YI[tr], xta, xva, Y[va], YT[va], YI[va])
        records, prediction_frames, histories = [], [], {}
        for control in args.controls:
            started = time.perf_counter()
            model, info = train_control(control, data, seed=1000 + fold, max_epochs=args.epochs)
            pout = base.predict(model, xte, xve); vout = base.predict(model, xta, xva)
            p, pv = pout["p"], vout["p"]
            T = base.fit_temperature(Y[va], pv); pc = base.temperature_scale(p, T)
            for cal, pp in [("raw", p), ("ts", pc)]:
                m = base.metric_dict(Y[te], pp); m["ece"] = base.ece(Y[te], pp)
                m.update({"dataset": args.dataset, "fold": fold, "model": control,
                          "calibration": cal, "temperature": T, "analysis_role": "post_hoc_reviewer_requested"})
                records.append(m)
            prediction_frames.append(pd.DataFrame({
                "dataset": args.dataset, "fold": fold, "row": te, "id": pairs.id.values[te],
                "y": Y[te], "yt": YT[te], "yi": YI[te], "model": control,
                "p0": p[:, 0], "p1": p[:, 1], "p2": p[:, 2], "temperature": T}))
            info["wall_seconds_including_validation_and_temperature"] = time.perf_counter() - started
            histories[control] = info
            print(f"{args.dataset} fold={fold} {control} epoch={info['best_epoch']} "
                  f"testF1={records[-1]['macro_f1']:.6f} total={info['total_seconds']:.2f}s", flush=True)
        atomic_csv(pd.DataFrame(records), metric_path)
        atomic_csv(pd.concat(prediction_frames, ignore_index=True), pred_path)
        atomic_json({"dataset": args.dataset, "fold": fold, "seed": 1000 + fold,
                     "train_size": len(tr), "val_size": len(va), "test_size": len(te),
                     "pca_explained_variance": {"text": float(vart), "image": float(varv)},
                     "controls": histories}, history_path)
    # Combine every available fold, requiring exactly the requested folds for final names.
    metrics = pd.concat([pd.read_csv(OUT / f"{args.dataset}_fold{f}_metrics.csv") for f in args.folds],
                        ignore_index=True)
    preds = pd.concat([pd.read_csv(OUT / f"{args.dataset}_fold{f}_predictions.csv") for f in args.folds],
                      ignore_index=True)
    atomic_csv(metrics, OUT / f"{args.dataset}_controls_metrics.csv")
    atomic_csv(preds, OUT / f"{args.dataset}_controls_predictions.csv")
    manifest = {"analysis_role": "post_hoc_reviewer_requested", "dataset": args.dataset,
                "folds": args.folds, "controls": args.controls, "locked_outputs_modified": False,
                "code_sha256": sha256(Path(__file__)),
                "base_code_sha256": sha256(Path(base.__file__)),
                "text_feature_sha256": sha256(featdir / "text_features.npz"),
                "image_feature_sha256": sha256(featdir / "image_features.npz")}
    atomic_json(manifest, OUT / f"{args.dataset}_controls_manifest.json")
    print(metrics[metrics.calibration == "ts"].groupby("model").macro_f1.agg(["mean", "std"]), flush=True)


if __name__ == "__main__":
    main()
