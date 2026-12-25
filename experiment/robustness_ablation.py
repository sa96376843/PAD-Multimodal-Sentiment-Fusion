"""Leakage-controlled robustness and PAD ablation experiments.
Clean validation labels alone select early stopping and temperature. Test labels are
used only after prediction to compute reported metrics. Corruptions are applied to
projected test features with fixed, recorded seeds.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import run_experiments as R


def corrupt(xt, xv, condition, seed):
    rng = np.random.default_rng(seed)
    mt = np.ones(len(xt), dtype=np.float32)
    mv = np.ones(len(xt), dtype=np.float32)
    if condition.startswith('missing_text_'):
        rate = float(condition.rsplit('_', 1)[1]) / 100
        mt = (rng.random(len(xt)) >= rate).astype(np.float32)
    elif condition.startswith('missing_image_'):
        rate = float(condition.rsplit('_', 1)[1]) / 100
        mv = (rng.random(len(xt)) >= rate).astype(np.float32)
    elif condition.startswith('noise_'):
        sigma = float(condition.rsplit('_', 1)[1]) / 100
        xt = xt + rng.normal(0, sigma, xt.shape).astype(np.float32)
        xv = xv + rng.normal(0, sigma, xv.shape).astype(np.float32)
    return xt, xv, mt, mv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['single', 'multiple'], default='single')
    ap.add_argument('--folds', type=int, nargs='+', default=list(range(1, 11)))
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--tag', default='single_robust')
    ap.add_argument('--resume', action='store_true', help='Resume only folds complete in partial metrics')
    args = ap.parse_args()
    proto = R.ROOT / f'fair_repo/fair_multimodal_sentiment-main/data/mvsa_{args.dataset}'
    featdir = R.EXP / ('features' if args.dataset == 'single' else 'features_multiple')
    pairs = pd.read_csv(proto / 'valid_pairlist.txt', header=None, names=['id', 'y', 'yt', 'yi'])
    tx = np.load(featdir / 'text_features.npz')
    vx = np.load(featdir / 'image_features.npz')
    assert np.array_equal(tx['ids'], pairs.id.values) and np.array_equal(vx['ids'], pairs.id.values)
    XT, XV = tx['x'], vx['x']
    Y, YT, YI = [pairs[c].values.astype(int) for c in ['y', 'yt', 'yi']]
    conditions = (['clean'] + [f'missing_text_{r}' for r in [25, 50, 75, 100]]
                  + [f'missing_image_{r}' for r in [25, 50, 75, 100]]
                  + [f'noise_{s}' for s in [25, 50, 100]])
    kinds = ['early', 'gated', 'ds', 'mtlopt', 'lcef', 'pad']
    metrics, predictions, timings, ablations = [], [], [], []
    completed_folds = set()
    if args.resume:
        metric_path = R.OUT / f'{args.tag}_metrics_partial.csv'
        pred_path = R.OUT / f'{args.tag}_predictions_partial.csv.gz'
        timing_path = R.OUT / f'{args.tag}_timings_partial.csv'
        ablation_path = R.OUT / f'{args.tag}_ablations_partial.csv'
        if metric_path.exists():
            old = pd.read_csv(metric_path)
            metrics = old.to_dict('records'); completed_folds = set(old.fold.astype(int).unique())
            predictions = [pd.read_csv(pred_path)]
            timings = pd.read_csv(timing_path).to_dict('records')
            ablations = pd.read_csv(ablation_path).to_dict('records')
            print('resume completed folds', sorted(completed_folds), flush=True)
    start_all = time.time()
    for fold in args.folds:
        if fold in completed_folds:
            print('skip completed fold', fold, flush=True)
            continue
        tr = pd.read_csv(proto / f'splits/train_{fold}.txt', header=None)[0].values.astype(int)
        va = pd.read_csv(proto / f'splits/val_{fold}.txt', header=None)[0].values.astype(int)
        te = pd.read_csv(proto / f'splits/test_{fold}.txt', header=None)[0].values.astype(int)
        (xtt, (_, xta, xte), _), (xvv, (_, xva, xve), _) = R.project_features(tr, [tr, va, te], XT, XV)
        data = (xtt, xvv, Y[tr], YT[tr], YI[tr], xta, xva, Y[va], YT[va], YI[va])
        for kind in kinds:
            t0 = time.time()
            model, info = R.train_model(kind, data, seed=1000 + fold, max_epochs=args.epochs,
                                        aux_weight=(.5 if kind in ['mtlopt', 'pad'] else .35), distill_weight=.4)
            train_seconds = time.time() - t0
            val_p = R.predict(model, xta, xva)['p']
            temperature = R.fit_temperature(Y[va], val_p)
            # Timing excludes data loading and uses the identical complete test batch.
            inference = []
            for _ in range(5):
                q0 = time.time(); R.predict(model, xte, xve); inference.append(time.time() - q0)
            timings.append({'dataset': args.dataset, 'fold': fold, 'model': kind,
                            'train_seconds': train_seconds, 'best_epoch': info['best_epoch'],
                            'inference_ms_per_sample': 1000 * float(np.median(inference)) / len(te),
                            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)})
            for condition in conditions:
                ct, cv, mt, mv = corrupt(xte.copy(), xve.copy(), condition, 81000 + fold)
                p = R.predict(model, ct, cv, mt, mv)['p']
                p = R.temperature_scale(p, temperature)
                row = R.metric_dict(Y[te], p); row['ece'] = R.ece(Y[te], p)
                row.update({'dataset': args.dataset, 'fold': fold, 'model': kind,
                            'condition': condition, 'temperature': temperature})
                metrics.append(row)
                predictions.append(pd.DataFrame({'dataset': args.dataset, 'fold': fold,
                    'row': te, 'id': pairs.id.values[te], 'y': Y[te], 'yt': YT[te], 'yi': YI[te],
                    'model': kind, 'condition': condition, 'p0': p[:, 0], 'p1': p[:, 1], 'p2': p[:, 2]}))
            print(args.dataset, 'fold', fold, kind, 'epoch', info['best_epoch'],
                  'cleanF1', metrics[-len(conditions)]['macro_f1'], flush=True)
        # Two additional controlled ablations. PAD without distillation is mtlopt above.
        for name, dropout, aux, distill in [('pad_noaux', .1, 0., .4), ('pad_nodrop', 0., .5, .4)]:
            t0 = time.time()
            model, info = R.train_pad(data, seed=1000 + fold, max_epochs=args.epochs,
                                      dropout=dropout, aux_weight=aux, distill_weight=distill)
            val_p = R.predict(model, xta, xva)['p']; temperature = R.fit_temperature(Y[va], val_p)
            p = R.temperature_scale(R.predict(model, xte, xve)['p'], temperature)
            row = R.metric_dict(Y[te], p); row['ece'] = R.ece(Y[te], p)
            row.update({'dataset': args.dataset, 'fold': fold, 'model': name,
                        'condition': 'clean', 'temperature': temperature,
                        'train_seconds': time.time() - t0, 'best_epoch': info['best_epoch']})
            ablations.append(row)
            print(args.dataset, 'fold', fold, name, 'F1', row['macro_f1'], flush=True)
        pd.DataFrame(metrics).to_csv(R.OUT / f'{args.tag}_metrics_partial.csv', index=False)
        pd.concat(predictions, ignore_index=True).to_csv(R.OUT / f'{args.tag}_predictions_partial.csv.gz', index=False, compression='gzip')
        pd.DataFrame(timings).to_csv(R.OUT / f'{args.tag}_timings_partial.csv', index=False)
        pd.DataFrame(ablations).to_csv(R.OUT / f'{args.tag}_ablations_partial.csv', index=False)
    pd.DataFrame(metrics).to_csv(R.OUT / f'{args.tag}_metrics.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(R.OUT / f'{args.tag}_predictions.csv.gz', index=False, compression='gzip')
    pd.DataFrame(timings).to_csv(R.OUT / f'{args.tag}_timings.csv', index=False)
    pd.DataFrame(ablations).to_csv(R.OUT / f'{args.tag}_ablations.csv', index=False)
    print('total seconds', time.time() - start_all, flush=True)


if __name__ == '__main__':
    main()
