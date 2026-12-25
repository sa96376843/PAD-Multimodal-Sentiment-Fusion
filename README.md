# PAD · Image–text sentiment fusion

Code and experimental data for **Auditing Privileged Annotation Distillation for Image–Text Sentiment Fusion under Missing and Noisy Modalities**.

PAD trains a fusion student with post labels, per-view labels and teacher distributions. The hard-label comparator (MTLopt) shares the same student, encoders and splits. The difference in mean macro-F1 (PAD minus MTLopt) was +0.0032 on exploratory MVSA-Single and −0.0033 on locked MVSA-Multiple. Neither comparison established a significant benefit.

## Check the archived data

From the repository root, use Python 3.10 or later. These checks need only the standard library.

~~~sh
python verify_data.py
python detail_tables.py --check
python diagram_source/evidence.py
~~~

The first command checks file hashes, all fold partitions, prediction counts and the mean paired differences. The second checks seven result tables. The third regenerates the numeric inputs to Figure 1.

| Dataset | Valid pairs | Clean predictions | Stress-test records |
| --- | ---: | ---: | ---: |
| MVSA-Single | 4,511 | 54,132 | 324,792 |
| MVSA-Multiple | 17,025 | 204,300 | 1,225,800 |

- [Labels and splits](fair_repo/fair_multimodal_sentiment-main/data) follow [Cheema et al.](https://github.com/cleopatra-itn/fair_multimodal_sentiment). Each valid-pair row contains a local file index and three sentiment labels (post, text, image). Label values are 0 neutral, 1 positive and 2 negative. Split files index rows starting at zero.
- [Experiment code](experiment) includes the feature extractors, training code, comparisons, perturbations and sensitivity tests.
- [Saved results](experiment/results) contain fold metrics, predicted class probabilities, training histories, audit records and the locked protocol. The compressed robustness files are gzip CSVs. Post hoc tests are under [reviewer_posthoc](experiment/results/reviewer_posthoc).
- [Analyses](analysis) include paired tests, calibration, class metrics, selective risk, subgroup results and ablations. [Tables](paper/tables) contain the reported summaries.
- [Data provenance](DATA_PROVENANCE.md) records source checksums, encoder revisions and split rules. The [upstream license](fair_repo/fair_multimodal_sentiment-main/LICENSE) covers the upstream software. Dataset access is subject to the providers' terms. This repository excludes raw posts, images and model weights.

## Reproduce figures and analyses

Use a fresh copy to avoid overwriting archived outputs. Install the recorded environment from [reproducibility_requirements.txt](reproducibility_requirements.txt). The plotting scripts also require fontTools and use Arial and DejaVu Sans. Set the workspace to this directory before running the original analysis and training scripts. On PowerShell, use `$env:MVSA_WORK = (Get-Location).Path`.

~~~sh
export MVSA_WORK="$PWD"
python -m pip install -r reproducibility_requirements.txt fonttools
PYTHONHASHSEED=42 python thematic.py
python plot.py
~~~

The two plotting scripts read archived records. They produce the seven thematic figures (Figures 3 to 9) and the supplementary figures under `paper/figures`. For Figures 1 and 2, run the evidence script above and compile `pad_contributions.tex` and `pad_framework.tex` with pdfLaTeX from [diagram_source](diagram_source). The earlier `combined.py` renders the original twelve-panel overview. The older `make_figures.py` is retained for provenance. To regenerate the original statistical analyses in a separate copy, run `python analyze_results.py` followed by `PYTHONPATH=experiment python reviewer_analysis.py`. These scripts can replace formatted tables. Original timing measurements precede the inference change documented in [presentation_changes.json](presentation_changes.json).

## Obtain the original datasets and train

The download script retrieves [MVSA-Single](https://www.kaggle.com/datasets/vincemarcs/mvsasingle) and [MVSA-Multiple](https://www.kaggle.com/datasets/vincemarcs/mvsamultiple) from their upstream hosts and checks the archives against recorded sizes and SHA-256 values. Review the original terms before using either dataset. The following commands use Bash with the workspace variable set as above.

~~~sh
python experiment/download_sources.py --output-dir source_data
python experiment/prepare_features_resumable.py --dataset single --mode all --archive source_data/mvsa_single.zip --fixed-through-chunk 999
python experiment/prepare_features_resumable.py --dataset multiple --mode all --archive source_data/mvsa_multiple.zip --fixed-through-chunk 8
for ds in single multiple
do
  python experiment/run_experiments.py --dataset "$ds" --folds {1..10} --models text_lr image_lr text image early gated ds mtl mtlopt lcef pad --epochs 100 --tag "$ds"_full
  python experiment/robustness_ablation.py --dataset "$ds" --folds {1..10} --tag "$ds"_robust
  python experiment/reviewer_sensitivity.py --dataset "$ds" --folds {1..10}
done
python experiment/pca_sensitivity.py --folds 2 3
~~~

Single informed development. Multiple is a within-domain evaluation with a fixed protocol. The post hoc controls do not retune the locked model. The ordinary paired equivalence decision on Multiple changes when accounting for training-fold overlap.
