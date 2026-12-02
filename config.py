"""Central configuration.

Every value that can change a reported number lives here, so that a run can be
reproduced from a single serialised config. `Config.to_dict()` is written to
disk beside every artifact and is the source for manuscript Table 8.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# --------------------------------------------------------------------------
# Label spaces. These are NEVER merged. Each dataset keeps its native head.
# --------------------------------------------------------------------------
SMELLYCODE_LABELS: List[str] = ["God Class", "Data Class", "Feature Envy", "Long Method"]

# DACOS carries three smells but at two granularities: multifaceted abstraction
# is class level, while complex method and long parameter list are method level.
# See DACOS_GRANULARITY below and the note in README_PIPELINE.md.
DACOS_LABELS: List[str] = ["Complex Method", "Long Parameter List", "Multifaceted Abstraction"]

DACOS_GRANULARITY: Dict[str, str] = {
    "Complex Method": "method",
    "Long Parameter List": "method",
    "Multifaceted Abstraction": "class",
}

ENCODERS: Dict[str, str] = {
    "codebert": "microsoft/codebert-base",
    "graphcodebert": "microsoft/graphcodebert-base",
    "deberta-v3-base": "microsoft/deberta-v3-base",
    "roberta-base": "roberta-base",
    "distilroberta": "distilroberta-base",
}

AGGREGATORS: List[str] = ["max", "mean", "noisy_or", "softmax"]

EXPLAINERS: List[str] = [
    "integrated_gradients",
    "expected_gradients",
    "deepshap",
    "shap",
    "lime",
    "cem",
    "counterfactual_deletion",
]


@dataclass
class Config:
    # ---------------- profile ----------------
    # smoke : tiny subsample, 1 seed, 1 epoch. Validates the pipeline in minutes.
    # fast  : ~2 h on a free-tier T4. 3 encoders x 2 seeds, capped train and
    #         eval sizes. Enough for every hypothesis, with wider intervals.
    # lean  : capped subsample, 5 seeds, small epochs. Several T4 sessions.
    # full  : all data, 5 seeds. Needs A100 or many chained sessions.
    profile: str = "lean"

    # Hard wall-clock ceiling for the whole run, in hours. The driver measures
    # actual fit times and STOPS starting new work once the projection would
    # exceed this, rather than estimating up front and hoping. Completed fits
    # are checkpointed, so a budgeted run resumes and continues next session.
    # None disables the guard.
    budget_hours: Optional[float] = None

    # ---------------- paths ----------------
    root: str = "/content/drive/MyDrive/cmes_run"
    smellycode_csv: str = ""          # local path to SmellyCode++.csv
    dacos_main_sql: str = ""          # local path to DACOSMain.sql
    dacos_extended_sql: str = ""      # optional, DACOSX
    dacos_csv: str = ""               # pre-exported CSV, bypasses the SQL parser
    dacos_files_zip: str = ""         # files.zip from the Zenodo record; holds the source
    # "extended" uses DACOSExtended.sql: the `entry` table gives a clean
    # present/absent code per smell, so no annotator aggregation is needed.  This
    # is the variant the manuscript calls DACOSX and the recommended default.
    # "main" uses DACOSMain.sql and majority-votes the `annotations` table.
    dacos_variant: str = "extended"

    # ---------------- data ----------------
    datasets: List[str] = field(default_factory=lambda: ["smellycode", "dacos"])
    split_seed: int = 20260819
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    dedup_normalised: bool = True
    # "merge": duplicate code is collapsed by taking the union of its labels,
    #          so no verdict is lost (default; see clean_and_audit).
    # "first": legacy drop_duplicates(keep="first"), which discards the other
    #          rows' labels. Kept only for reproducing an older run.
    dedup_strategy: str = "merge"
    # How to resolve duplicate groups whose labels DISAGREE (identical code,
    # one copy positive and another negative for the same label). Measured
    # rates are high: 31% of Feature Envy and 38% of Long Method positives on
    # SmellyCode++, and 40-43% on every DACOS label.
    #
    #   "union"     max over the group. Recovers every positive, but forces a
    #               positive onto copies that were annotated negative. Wrong
    #               for context-dependent smells such as Feature Envy, where
    #               identical method text genuinely is not the same smell in a
    #               different class.
    #   "majority"  the value most copies carry; ties are dropped as
    #               unresolvable. The conventional treatment of annotation
    #               noise and the easiest to defend.
    #   "drop"      exclude conflicting groups entirely. Cleanest labels, but
    #               discards 31-43% of positives.
    #   "separate"  do not merge conflicting groups; keep them as distinct
    #               elements. Preserves context, but identical code then sits
    #               in more than one partition unless grouping holds it
    #               together -- inspect cross_split_hash_overlap if you use it.
    dedup_conflict_policy: str = "union"
    min_code_chars: int = 20
    dacos_vote_threshold: float = 0.5   # fraction of annotators required for a positive

    # ---------------- windows ----------------
    max_length: int = 256      # 512 only after the pipeline is stable
    stride: int = 128
    max_windows_per_element: int = 8   # guards VRAM on pathological files

    # ---------------- training ----------------
    encoders: List[str] = field(default_factory=lambda: list(ENCODERS.keys()))
    seeds: List[int] = field(default_factory=lambda: [13, 21, 34, 55, 89])
    epochs: int = 3
    batch_size: int = 16
    grad_accum: int = 2
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    fp16: bool = True
    # Chunk-level supervision: each window inherits the element label. This is
    # the cheaper of the two designs allowed by the manuscript (Section 3.6,
    # sentence following Eq. 11) and MUST be reported as the training design.
    supervision: str = "chunk"        # "chunk" | "element"
    pos_weight_cap: float = 20.0      # caps BCE positive weighting on rare labels
    max_train_elements: Optional[int] = None   # set by profile
    # Cap on VALIDATION elements only. Validation exists to fit thresholds and
    # a calibration temperature, and both converge on a few thousand elements,
    # so capping it buys inference time cheaply.
    #
    # The TEST split is deliberately never capped. Test support is what every
    # reported per-label F1 rests on, and the rare labels have so few positives
    # that subsampling destroys them: capping test at 6,000 left Long Method
    # with 16 positives, which is not an estimate of anything. Keeping test
    # whole costs roughly two minutes per fit.
    #
    # Subsampling is a plain random draw, not stratified, because precision and
    # calibration are only interpretable at the true positive rate.
    max_eval_elements: Optional[int] = None      # validation only
    max_test_elements: Optional[int] = None      # leave None; see above
    early_stopping_patience: int = 2

    # ---------------- inference / post-processing ----------------
    eval_batch_size: int = 64
    aggregators: List[str] = field(default_factory=lambda: list(AGGREGATORS))
    softmax_tau_grid: List[float] = field(
        default_factory=lambda: [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    )
    threshold_grid_steps: int = 199    # 0.005 .. 0.995
    threshold_objective: str = "f1"    # per-label F1 on validation
    calibration: str = "temperature"   # scalar temperature scaling
    calibration_label_wise: bool = True   # also fit and report per-label temperatures
    ece_bins: int = 15
    prob_clip: float = 1e-6

    # ---------------- explainability ----------------
    explainers: List[str] = field(default_factory=lambda: list(EXPLAINERS))
    explain_subset_n: int = 120        # stratified test elements
    explain_max_tokens: int = 256
    perturbation_steps: int = 10       # Q in Eqs. 13-16
    ig_steps: int = 32
    eg_samples: int = 16
    shap_nsamples: int = 200
    lime_nsamples: int = 200
    lime_kernel_width: float = 25.0
    cem_iterations: int = 30
    stability_variants: int = 3
    explain_seed: int = 7

    # ---------------- statistics ----------------
    bootstrap_n: int = 2000
    ci_level: float = 0.95
    multiplicity: str = "holm"

    # ---------------- misc ----------------
    num_workers: int = 2
    log_every: int = 100

    def __post_init__(self) -> None:
        self._apply_profile()
        # Which stages this invocation will run; set by the driver so that R3
        # knows whether to reserve budget for R7. Not part of to_dict().
        self._active_stages: List[str] = []

    def _apply_profile(self) -> None:
        if self.profile == "smoke":
            self.encoders = ["distilroberta"]
            self.seeds = [13]
            self.epochs = 1
            self.max_train_elements = 400
            self.explain_subset_n = 8
            self.bootstrap_n = 200
            self.shap_nsamples = 32
            self.lime_nsamples = 32
        elif self.profile == "deadline":
            # One command, SmellyCode++ only, everything preset. Sized to
            # finish inside ~90 min on a T4 with margin, so there is time left
            # to actually write the paper.
            #
            # DACOS is excluded deliberately: its smellPresented decoding is
            # unverified, and its val/test partitions hold one project each,
            # which is the single most attackable thing in the study. One
            # clean dataset beats two where half is shaky.
            self.datasets = ["smellycode"]
            self.encoders = ["codebert", "graphcodebert", "roberta-base"]
            self.seeds = [13, 29]
            self.epochs = 2
            self.max_train_elements = 5000
            self.max_eval_elements = 4000    # validation only
            self.max_test_elements = None    # test stays whole: rare labels need it
            self.stride = 192
            self.max_windows_per_element = 3
            # Identical code carrying contradictory labels is 31-43% of
            # method-level positives. Majority vote with ties left undefined is
            # the conventional treatment of annotation noise and the easiest
            # to defend in review.
            self.dedup_conflict_policy = "majority"
            self.explain_subset_n = 36
            self.perturbation_steps = 8
            self.shap_nsamples = 64
            self.lime_nsamples = 64
            self.stability_variants = 2
            self.bootstrap_n = 1000
            self.budget_hours = 1.75
        elif self.profile == "fast":
            # Sized for ~2 h end-to-end on a T4: 3 encoders x 2 seeds x 2
            # datasets = 12 fits. Cuts encoders and seeds before it cuts data
            # volume, because rare labels (Long Method at 0.56% positive) lose
            # their positives fastest when the corpus shrinks.
            self.encoders = ["codebert", "graphcodebert", "roberta-base"]
            self.seeds = [13, 29]
            self.epochs = 2
            self.max_train_elements = 5000
            self.max_eval_elements = 6000
            self.stride = 192          # less window overlap -> fewer chunks
            # Measured on the real corpus: 26,940 chunks for 5,000 elements
            # (5.4 each) because SmellyCode++ classes reach 7,590 tokens.
            # That is why a fit took 17 min, not the ~7 estimated. Capping
            # windows bounds the cost of the longest elements.
            self.max_windows_per_element = 3
            self.explain_subset_n = 36
            self.perturbation_steps = 8
            self.shap_nsamples = 64
            self.lime_nsamples = 64
            self.stability_variants = 2
            self.bootstrap_n = 1000
            self.budget_hours = 2.0
        elif self.profile == "lean":
            self.max_train_elements = 30000
            self.epochs = 3
        elif self.profile == "full":
            self.max_train_elements = None
            self.epochs = 4
        else:
            raise ValueError(f"unknown profile: {self.profile}")

    # ---------------- paths ----------------
    @property
    def dir_data(self) -> str:
        return os.path.join(self.root, "data")

    @property
    def dir_runs(self) -> str:
        return os.path.join(self.root, "runs")

    @property
    def dir_artifacts(self) -> str:
        return os.path.join(self.root, "artifacts")

    @property
    def dir_tables(self) -> str:
        return os.path.join(self.root, "tables")

    def ensure_dirs(self) -> None:
        for d in (self.dir_data, self.dir_runs, self.dir_artifacts, self.dir_tables):
            os.makedirs(d, exist_ok=True)

    def labels_for(self, dataset: str) -> List[str]:
        if dataset == "smellycode":
            return SMELLYCODE_LABELS
        if dataset == "dacos":
            return DACOS_LABELS
        raise ValueError(f"unknown dataset: {dataset}")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("_active_stages", None)
        return d

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in payload.items() if k in known})


def environment_record() -> dict:
    """Software/hardware record for manuscript Table 8."""
    import platform
    import sys

    rec = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import torch

        rec["torch"] = torch.__version__
        rec["cuda"] = torch.version.cuda
        rec["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            rec["gpu_total_mem_gb"] = round(props.total_memory / 1024 ** 3, 2)
    except Exception:
        rec["torch"] = "not installed"
    for mod in ("transformers", "sklearn", "numpy", "scipy", "captum", "shap", "lime"):
        try:
            m = __import__(mod)
            rec[mod] = getattr(m, "__version__", "?")
        except Exception:
            rec[mod] = "not installed"
    return rec
