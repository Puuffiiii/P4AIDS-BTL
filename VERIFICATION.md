# Verification against the two specifications

## Resolution of scope

`PROMPT.md` is a generic Deep Learning scaffold prompt whose own placeholders
were never filled. `Japanese_NLP_Livedoor_Research_Blueprint.md` is the concrete
research specification and explicitly selects classical TF-IDF/LinearSVC as the
main controlled model. Therefore this repository uses the generic prompt for
configuration, CLI, path, output, documentation, and extension conventions,
while the blueprint governs dataset and experimental logic. A PyTorch image
trainer/backbone/loss scaffold would not execute the stated Japanese NLP E0–E5
protocol and was not added merely to match an inapplicable generic tree.

## Acceptance matrix

| Requirement | Implementation | Status |
|---|---|---|
| Recursive YAML `_base_`, deep merge, dotted override, cycle detection | `config.py` | Complete |
| Clear missing-field errors and resolved config | `validate_config`, `dump_config` | Complete |
| Actual schema not assumed | alias discovery + explicit `data.columns` | Complete |
| Kaggle tabular and original LDCC loaders | `data.py` | Complete |
| Dataset hash/inventory and runtime manifest | `load_dataset`, runner artifacts | Complete |
| Preserve raw text and conservative normalization | `preprocessing.py` | Complete |
| Missing/duplicate/HTML/URL/encoding/class audit | `audit.py` | Complete |
| Exact and optional near-duplicate groups | `preprocessing.py`, `duplicates.py` | Complete; threshold requires real-data review |
| Group-disjoint stratified train/validation/test | `splitting.py` assertions | Complete |
| Metadata/target leakage prevention | `compose_text`, allowed-field assertion | Complete |
| E0 dummy baseline | runner | Complete |
| E1 char TF-IDF + LinearSVC | runner/model factory | Complete |
| E2 title/body/concat ablation | validation-only runner branch | Complete |
| E3 char and Sudachi A/B/C | optional Sudachi factory + explicit skip | Complete |
| Feature coefficient audit | `top_linear_features` CSV | Complete |
| Human-approved, locked marker rules | strict JSON gate | Complete |
| E4 paired stress test | same IDs/order/labels and frozen E1 model | Complete |
| E5 four-cell mitigation | original/masked train × original/masked test | Complete |
| Macro-F1, class metrics, WCR, confusion | `metrics.py` | Complete |
| PRG, EFR, C2W, W2C, NHR | exact blueprint denominators/identity assertion | Complete |
| Per-class recall degradation | paired metric payload | Complete |
| CleanCost, SRD, C2W reduction | mitigation comparison | Complete |
| Paired bootstrap CIs | E4 and E5 comparison bootstrap | Complete |
| Multi-seed mean/std | root `summary.json` aggregation | Complete |
| Machine result/prediction tables | standard CSV schema; no raw article text | Complete |
| Figures | class distribution and normalized E1 confusion | Complete |
| Tests and CLI help | pytest suite and `jnr` subcommands | Complete |
| Real empirical findings | requires user-provided licensed dataset and reviewed markers | Intentionally pending |

## Deliberately conditional items

- Near-duplicate detection is disabled until sample pairs validate the threshold.
- Sudachi needs the optional packages and dictionary.
- E4/E5 require a non-empty, approved, semantically reviewed, locked rule set.
- BERT, calibration, AURC, external-domain testing, placebo masking, and human
  inter-annotator agreement are optional/full-scope extensions in the blueprint,
  not prerequisites for the E0–E5 minimum implementation.
- No result claims or corpus counts are committed because the actual Kaggle copy
  was not present in the workspace.

