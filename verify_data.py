"""Check archived files, fixed splits and prediction counts with the Python standard library."""
import csv, gzip, hashlib, statistics
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
for line in manifest:
    digest, key = line.split("  ", 1)
    p = root / key
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected content in {key}")
print(len(manifest), "file digests checked")
for dataset, count in [("single",4511), ("multiple",17025)]:
    src = root / "fair_repo/fair_multimodal_sentiment-main/data" / ("mvsa_"+dataset)
    results = root / "experiment/results"
    with (src / "valid_pairlist.txt").open() as stream:
        labels = [tuple(map(int,row)) for row in csv.reader(stream)]
    assert len({row[0] for row in labels}) == len(labels) == count
    assert all(all(k in (0,1,2) for k in row[1:]) for row in labels)
    tested = []
    for fold in range(1,11):
        parts = []
        for role in ["train","val","test"]:
            data = (src / "splits" / f"{role}_{fold}.txt").read_text()
            parts.append([int(item) for item in data.split()])
        assert sorted(sum(parts,[])) == list(range(count))
        tested.extend(parts[-1])
    assert sorted(tested) == list(range(count))
    with (results / (dataset+"_full_predictions.csv")).open("rb") as stream:
        n_clean = sum(1 for _ in stream)-1
    with gzip.open(results / (dataset+"_robust_predictions.csv.gz")) as stream:
        n_robust = sum(1 for _ in stream)-1
    assert n_clean == 12*count and n_robust == 6*12*count
    with (results / (dataset+"_full_metrics.csv")).open() as stream:
        scores = {(r["model"],int(r["fold"])):float(r["macro_f1"])
                  for r in csv.DictReader(stream) if r["calibration"]=="raw"}
    gap = statistics.mean(scores["pad",i]-scores["mtlopt",i] for i in range(1,11))
    print(f"{dataset}: {count} pairs, {n_clean} clean and {n_robust} stress-test rows, PAD minus MTLopt {gap:+.6f}")

