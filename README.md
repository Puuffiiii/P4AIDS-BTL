# Japanese News Robustness

Config-driven implementation of the research plan **“Investigating Spurious
Textual Features and Their Impact on Japanese News Category Classification.”**
The project audits a verified Livedoor News Corpus copy, prevents duplicate
leakage, trains interpretable TF-IDF baselines, and runs the controlled E0–E5
field/representation/stress/mitigation experiments.

The repository does **not** contain the licensed article corpus, fabricated
measurements, pretrained weights, or an assumed Kaggle schema. Runtime outputs
are produced only from the dataset path supplied by the user.

## What is implemented

- Recursive YAML `_base_` inheritance, deep merge, circular-reference checks,
  attribute/dictionary access, and repeatable `--set KEY=VALUE` overrides.
- Auto-discovery of CSV, JSON/JSONL, Parquet, or original LDCC `.txt` trees.
- Explicit source-column mapping when the downloaded Kaggle schema differs.
- SHA-256 dataset/file manifest, conservative Japanese Unicode normalization,
  script ratios, missing/HTML/URL/encoding audit, and exact-duplicate grouping.
- Optional label-agnostic char-shingle near-duplicate grouping; it is disabled
  until its threshold has been checked manually on the actual corpus.
- Stratified train/validation/test split with duplicate groups kept disjoint.
- E0 majority baseline; E1 char TF-IDF + LinearSVC; E2 title/body/concat
  ablation; E3 char/Sudachi A/B/C representation ablation.
- Strict marker approval gate and paired E4 marker-removal stress evaluation.
- E5 original-train versus masked-train four-cell comparison.
- Macro-F1, balanced accuracy, worst-class recall, per-class metrics, PRG,
  EFR, C2W, W2C, NHR, per-class recall degradation, CleanCost, SRD, and paired
  bootstrap confidence intervals.
- License-safe prediction artifacts containing IDs and decisions, not article
  title/body text.
- Unit and integration tests using temporary fixture records. Fixture metrics
  are software checks and must never be reported as research findings.

## 1. Install

Run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,sudachi]'
```

Sudachi is optional. Without the `sudachi` extra, E3 Sudachi rows are recorded
as `skipped` with an explanatory note; char-level E0–E2/E4–E5 still run.
Conda users can instead use:

```bash
conda env create -f environment.yaml
conda activate japanese-news-robustness
python -m pip install -e .
```

### Google Colab quickstart

Use
[`notebooks/livedoor_complete_pipeline_colab.ipynb`](notebooks/livedoor_complete_pipeline_colab.ipynb)
as the canonical Colab workflow. It contains the complete data audit, EDA,
feature engineering and extraction, exploratory diagnostics, all figures and
metrics, and one non-duplicated E0–E5 run across the configured seeds. In its
first configuration cell, set:

- `REPO_URL` to the GitHub/GitLab clone URL;
- `DATA_PATH` to a Livedoor dataset file or directory, normally in Google
  Drive; and
- `OUTPUT_ROOT` to a persistent Google Drive directory.

The notebook mounts Drive, installs the project, and downloads the public
Kaggle dataset anonymously with `kagglehub` when `DATA_PATH` is empty. It does
not use `kaggle.json`, an API token, or Colab Secrets. Public resources that
Kaggle marks as requiring user consent must still be accepted on Kaggle first
or placed in `DATA_PATH` manually.

The official runner loads `configs/e5_mitigation.yaml` once, which executes the
inherited E0–E5 matrix without repeatedly retraining cumulative configurations.
The default seeds are `[1, 2, 67]`. E4 and E5 additionally require a configured,
semantically reviewed marker file with `locked=true`; without one they are
recorded as `skipped` while E0–E3 still complete. The supplied reviewed rule
file is AI-assisted and must not be described as independent human validation.

The older notebooks remain available as legacy focused entry points:

- `notebooks/text_dataset_deep_analysis.ipynb`: EDA/exploratory analysis only;
- `notebooks/colab_quickstart.ipynb`: previous experiment-only Colab runner;
- `notebooks/livedoor_research.ipynb`: minimal local package runner.

## 2. Prepare the actual dataset

The blueprint prioritizes the Kaggle dataset
`vochicong/livedoor-news`, but its current file inventory and schema must be
verified after download. One possible acquisition command is:

```bash
kaggle datasets download -d vochicong/livedoor-news -p data/raw --unzip
find data/raw -maxdepth 3 -type f | sort
```

Do not commit `data/raw`, `data/interim`, or `data/processed`. If the Kaggle
copy is unsuitable, place the official LDCC category folders under `data/raw`.
The original text parser expects URL on line 1, timestamp on line 2, title on
line 3, and body on subsequent lines.

For a tabular copy, common aliases such as `label/category`, `title/headline`,
and `content/body/text` are detected. If the columns differ, set them explicitly:

```bash
jnr audit --config configs/experiments.yaml --out outputs/first_audit \
  --set data.path=data/raw/news.csv \
  --set data.columns.category=channel \
  --set data.columns.title_raw=headline_ja \
  --set data.columns.body_raw=article_text
```

The audit writes `dataset_manifest.json`, `dataset_audit.json`,
`data_quality_summary.csv`, and `class_distribution.csv`. Confirm the number of
rows/classes, labels, checksum, missing text, source license, and example parses
before training.

## 3. Validate configuration

```bash
jnr validate-config --config configs/experiments.yaml \
  --out /tmp/livedoor_resolved.yaml
```

Examples of safe overrides:

```bash
jnr validate-config --config configs/e1_char_svm.yaml \
  --set data.path=data/raw \
  --set model.vectorizer.min_df=3 \
  --set model.linear_svc.C=0.1 \
  --set train.seeds='[17, 42, 73]'
```

Values after `=` are parsed as YAML. Quote lists in the shell.

## 4. Run E0–E3 before approving markers

Start with the data audit and non-interventional experiments:

```bash
jnr run --config configs/e3_representation.yaml \
  --set data.path=data/raw
```

E2 and E3 variants are evaluated on **validation**, not repeatedly selected on
the final test. `top_features_e1.csv` and the E3 feature tables contain marker
candidates, not proof of shortcut learning.

Near-duplicate grouping is optional because a similarity threshold must be
validated on real example pairs. After review, enable it and split by the
generated group:

```bash
jnr audit --config configs/experiments.yaml --out outputs/near_dup_audit \
  --set data.near_duplicates.enabled=true \
  --set data.split.group_column=near_duplicate_group
```

Inspect pairs/groups before accepting the default `0.92` cosine threshold.

## 5. Review and lock marker rules

Copy `configs/templates/marker_rules.example.json` to a separate reviewed file.
For every enabled regex:

1. Discover it using train/validation evidence, not test labels.
2. Confirm with a Japanese reader that the matched span is editorial
   boilerplate and its removal does not change article meaning/category.
3. Set `approved: true` and
   `semantic_review: "editorial_non_semantic"`.
4. Freeze the list with top-level `locked: true` before E4/E5.

An enabled rule without approval is a hard error. A non-empty but unlocked rule
set is also rejected for E4/E5. With no approved rule, E4/E5 are explicitly
`skipped`, and eligible metrics remain undefined rather than being written as 0.

## 6. Run the complete E0–E5 matrix

```bash
jnr run --config configs/e5_mitigation.yaml \
  --set data.path=data/raw \
  --set markers.rules_path=configs/marker_rules.reviewed.json \
  --set train.seeds='[17, 42, 73]'
```

## 7. Output contract

Each run is stored below `output.root/<experiment_name>`:

```text
outputs/<experiment_name>/
├── config.yaml
├── dataset_manifest.json
├── dataset_audit.json
├── data_quality_summary.csv
├── class_distribution.csv
├── experiment_results.csv
├── marker_rule_manifest.json
├── summary.json
├── summary.md
└── seed<seed>/
    ├── config.yaml
    ├── split_manifest.csv
    ├── split_manifest.json
    ├── experiment_results.csv
    ├── evaluation.json
    ├── e4_bootstrap.json                 # when E4 is eligible
    ├── e5_comparison_bootstrap.json      # when E5 is eligible
    ├── predictions_e1.csv
    ├── predictions_e5.csv                # when E5 is eligible
    ├── top_features_*.csv
    ├── models/*.joblib                   # unless disabled
    ├── figures/*.png                     # unless disabled
    ├── environment.json
    ├── run.log
    └── summary.md
```

`experiment_results.csv` uses `NaN` for not-applicable/undefined stress
statistics. It never silently turns `eligible_n=0` into a 0% flip rate.

## 8. Run tests

```bash
source .venv/bin/activate
python -m pytest -q
python -m pytest --cov=japanese_news_robustness --cov-report=term-missing
```

The tests cover recursive configuration, original LDCC parsing, group-disjoint
splits, marker safety, paired metric identities, undefined eligible metrics,
and the complete E0–E5 artifact flow.

## 9. Project structure

```text
configs/                       resolved experiment and review templates
data/                          ignored raw/interim/processed local data
notebooks/                     canonical complete Colab notebook and legacy runners
reports/final.pdf              compiled submission report
src/japanese_news_robustness/  loaders, audit, split, models, metrics, runner
tests/                         unit and end-to-end software tests
tools/                         thin source-tree command wrappers
outputs/                       ignored generated results
```

The canonical notebook is generated deterministically from the maintained EDA
notebook and the Colab/pipeline wrapper:

```bash
python tools/build_complete_pipeline_notebook.py
python tools/build_complete_pipeline_notebook.py --check
```

## 10. Reproducibility and interpretation rules

- Keep the dataset SHA-256, resolved config, split ID, seed, environment file,
  and exact marker rule file with every reported result.
- Never put category, URL, source filename, or dates into model text.
- Keep vocabulary/IDF/model fitting on train only. Use validation for choices;
  reserve test for the locked final protocol.
- A positive PRG is sensitivity to the specific reviewed transformation, not
  the percentage of model reasoning that is “shortcut.”
- Report absolute clean/stress Macro-F1, eligible support, EFR/C2W/W2C/NHR,
  per-class support, and uncertainty together.
- If the actual corpus contains no semantics-preserving editorial marker, keep
  E4/E5 skipped and report the negative audit result honestly.

See [VERIFICATION.md](VERIFICATION.md) for the line-by-line implementation
assessment against the two governing Markdown files.
