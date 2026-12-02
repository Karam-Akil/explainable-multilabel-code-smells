# Probabilistic Explainable Multi-Label Code Smell Detection for Long Source Files

Research code for the manuscript of the same name by Karam Akeel, Walid M Abdel
Moez and Manar M Hafez (College of Computing and Information Technology, Arab
Academy for Science, Technology and Maritime Transport). **The manuscript is
under review; this repository is the implementation, released so the method and
the reported numbers can be inspected and re-run.**

The pipeline detects four code smells — God Class, Data Class, Feature Envy and
Long Method — as a multi-label problem over source elements that exceed a
transformer's input limit. It does four things that are usually done separately,
under one leakage-controlled protocol:

1. **Windowing.** Long elements are split into overlapping windows and predicted
   per window.
2. **Aggregation.** Window probabilities are combined into one file-level
   probability by four explicitly defined operators (max, mean, noisy-OR,
   softmax-weighted), treated as a modelling choice rather than a detail.
3. **Calibration.** Temperature scaling fitted on validation data, scored by
   both Brier score and expected calibration error, because the two can
   disagree.
4. **Explanation.** Six attribution methods across five families, compared under
   one perturbation protocol with identical target labels, token maps and
   budgets, so differences are attributable to the attribution procedure.

The package is named `cmes_pipeline` after the project's internal name. It is
kept as it was run, so that what is published is what produced the results.

## Data

Neither corpus is redistributed here. Both are public:

| Corpus | Repository | Link |
|---|---|---|
| SmellyCode++ | figshare | https://doi.org/10.6084/m9.figshare.28519385.v1 |
| DACOS / DACOSExtended | Zenodo | https://doi.org/10.5281/zenodo.7570428 |

`cmes_pipeline/fetch.py` will download them; alternatively place the files under
`<root>/data/` yourself.

**The reported results use SmellyCode++ only.** DACOS was acquired and processed
but excluded from the reported results: its `smellPresented` decoding is
unverified and its validation and test partitions hold one project each. The
loaders and diagnostics for it are included because the exclusion is a finding,
not an omission.

## Reproducing the paper

```bash
pip install -r requirements.txt
python tests/run_all.py                     # GPU-free self-test, seconds
python run_pipeline.py --profile deadline --root <dir> --budget-hours 1.75
```

`deadline` is the profile the reported run used. It sets SmellyCode++ only,
three encoders (CodeBERT, GraphCodeBERT, RoBERTa-base), seeds 13 and 29, two
epochs, 5,000 training elements, stride 192, at most three windows per element,
majority-vote conflict resolution, 36 (element, label) pairs for the
faithfulness subset and 1,000 bootstrap resamples — that is, every value in
Table 4 of the paper. The test partition is never subsampled by any code path.

Other profiles exist for development: `smoke` (minutes, validates the pipeline),
`fast`, `lean` and `full`. **They do not reproduce the paper.** `smoke` in
particular trains on 400 elements with one encoder and will produce different
numbers throughout.

The driver is resumable and budget-aware: it times the first fit and schedules
the rest against the measured cost, checkpointing work that will not fit rather
than truncating it. Re-running the identical command continues where it stopped.

## What is not in this repository

Run artifacts — fold-level outputs, per-sample attributions and the statistical
test tables — are not included. They are available from the corresponding author
on reasonable request, as stated in the manuscript.

## Environment

The reported run used a single NVIDIA T4 (16 GB, 3.68 GB peak) under:

```
python 3.13.15   torch 2.11.0+cu128   cuda 12.8      transformers 4.57.6
sklearn 1.6.1    numpy 2.1.3          scipy 1.16.3   captum 0.9.0   shap 0.52.0
```

`requirements.txt` gives the version ranges the code is written against.

## Correctness checks

A set of invariants halts the run on violation rather than reporting a number
that cannot be right:

- micro-averaged F1 must lie between the minimum and maximum per-label F1, as
  the mediant inequality requires;
- no normalised element hash may appear in more than one partition;
- the test partition is never subsampled;
- a calibration temperature fitted onto a search bound raises a warning instead
  of being reported as converged.

These were added after an early draft was found to report a micro-average
exceeding every per-label value it averaged. That result set was withdrawn and
rebuilt. `tests/` covers every GPU-free component, including a regression test
pinning the missing-value-aware metrics against their predecessors on data
containing no missing values, where the two must agree exactly.

## Layout

```
run_pipeline.py            stage driver (R0-R9), resumable
cmes_pipeline/
  config.py                every value that can change a reported number
  fetch.py                 corpus download
  data.py                  loading, schema detection, dedup, project-wise splits
  features.py              tokenisation and overlapping windows
  models.py                encoder + multi-label head, training loop
  baselines.py             logistic regression and random forest on 14 metrics
  postproc.py              aggregation, thresholds, temperature scaling
  explain.py               explainers and the faithfulness protocol
  metrics.py               multi-label metrics, bootstrap CIs, the micro-F1 guard
  stats.py                 paired bootstrap, Wilcoxon, Holm, Cliff's delta
  tables.py                LaTeX table fragments
  dacos_extended.py        DACOSExtended SQL loader
tests/                     offline test suite
notebooks/                 single-run Colab notebook
docs/PIPELINE.md           working notes from development
```

## Licence

MIT — see [LICENSE](LICENSE). The corpora are governed by their own licences at
the links above.

## Citation

See [CITATION.cff](CITATION.cff). The manuscript is under review; this entry
will be updated with the publication reference once it is available.
