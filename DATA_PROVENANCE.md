# Data, protocol, and model provenance

## Public source archives

| Resource | Public download endpoint | Bytes | SHA-256 |
|---|---|---:|---|
| MVSA-Single | `https://www.kaggle.com/api/v1/datasets/download/vincemarcs/mvsasingle` | 211,155,647 | `743963706a9d5722180ccfd156a165245a526d5f18a58a419ae867d5c5b69fc4` |
| MVSA-Multiple | `https://www.kaggle.com/api/v1/datasets/download/vincemarcs/mvsamultiple` | 945,195,530 | `1775dacfb8d2a71de6ff2a41f6631033c37fb52565aa383ebccc0b0406dfea7e` |

The archives are downloaded from their original public hosts by `download_sources.py`. Raw tweets and images are **not** included in this manuscript package. Users must comply with the upstream terms and with any applicable restrictions on redistributing social-media content. No explicit open-data license was identified in the audited materials, so this package makes no CC-license or unrestricted-redistribution claim.

## Fixed comparison protocol

- Repository: `https://github.com/cleopatra-itn/fair_multimodal_sentiment`
- Associated article: Cheema et al., *A Fair and Comprehensive Comparison of Multimodal Tweet Sentiment Analysis Methods*, ACM ICMR 2021, DOI `10.1145/3463945.3469058`.
- Archived protocol ZIP SHA-256: `110dd5d36588c09a94dbb91724fde06eaee1fb6434fe3428de1944563f258e03`.
- Valid pairs: 4,511 Single and 17,025 Multiple unique IDs.
- Combined labels: Single 470 neutral / 2,683 positive / 1,358 negative; Multiple 4,408 / 11,318 / 1,299.
- View-label agreement: 57.4595% Single and 74.0029% Multiple.
- The public train/validation/test files for all ten folds are included under `fair_repo/fair_multimodal_sentiment-main/data/*/splits/`. No new split is generated.

## Frozen encoders

### Text

- Model: `cardiffnlp/twitter-roberta-base-sentiment-latest`
- Hugging Face revision: `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7`
- Base architecture: RoBERTa; classification head is not used for the main feature vector.
- Features: final-layer CLS concatenated with attention-masked mean pooling, 1,536 dimensions.
- Text preprocessing: HTML unescape; URL and user-mention replacement; whitespace normalization; truncation at 96 tokens.
- Dynamic batch padding used for Multiple recovery was checked against fixed length 96 on 240 examples. Maximum absolute feature difference: `1.5258789e-05`; mean absolute difference: approximately `1.3401656e-07`. Fixed-length recomputation was bit-identical to the saved original chunk.

### Image

- Model: Torchvision ResNet-18, `IMAGENET1K_V1`.
- Weight URL: `https://download.pytorch.org/models/resnet18-f37072fd.pth`.
- Features: 512-dimensional penultimate output after replacing the classification layer with identity.
- Preprocessing: RGB conversion, resize to 256, center crop to 224, and the standard ImageNet channel normalization.

## Leakage boundaries

1. Encoders are frozen and process examples independently; no test labels enter extraction.
2. Each fold's scaler and PCA are fitted on that fold's training partition only.
3. Student and teacher checkpoints use validation macro-F1; no test labels select an epoch or hyperparameter.
4. Temperature scaling minimizes validation NLL only.
5. Test missingness/noise is applied after model selection with fixed recorded seeds.
6. Single was exploratory. Multiple was not run until the configuration and analysis plan had been frozen. This is a locked within-domain analysis, not an independent-domain claim.
7. Reviewer-requested controls were run afterward and are stored separately as post hoc analyses. Their multimodal target, student validation target, and test labels were never permuted; they did not retune the locked configuration.

## Integrity checks in the delivered package

- `protocol_freeze.json`: selected configuration, analysis plan, timestamps, and code hashes.
- `padding_equivalence.json`: fixed-versus-dynamic padding comparison.
- Fold-level metrics and sample-level probabilities for all reported clean and corrupted conditions.
- Generated CSV analyses used by every statistical figure and LaTeX macro.
- `single_experiment_integrity_audit.json`, `multiple_full_integrity_audit.json`, and `multiple_experiment_integrity_audit.json`: row counts, ID/label consistency, finite normalized probabilities, and exact clean-run agreement.
- `review/post_freeze_presentation.json`: presentation-only changes and reproducibility hardening, including old/new hashes. The release feature scripts explicitly pin the text revision above; no features or model results were recomputed for that documentation-level change.
- `experiment/results/reviewer_posthoc/`: per-fold Direct-only, Soft-permuted, All-privileged-permuted, and instrumented PAD-audit outputs, plus PCA sensitivity runs and manifests.
- `analysis/reviewer/pad_audit_integrity.json`: exact agreement of all locked PAD metrics and maximum raw-probability difference below `3e-08` on both datasets.
- `analysis/reviewer/comparison_families.json`: original and post hoc Holm families, kept separate by dataset and analysis role.
