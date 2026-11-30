"""Build the canonical Colab notebook for the complete Livedoor workflow.

The detailed EDA cells are reused from the legacy analysis notebook so there is
one maintained copy of that analysis.  This builder adds the public Colab
bootstrap, anonymous Kaggle download, official E0-E5 run, and cross-seed result
summaries around those cells.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
EDA_SOURCE = ROOT / "notebooks" / "text_dataset_deep_analysis.ipynb"
DESTINATION = ROOT / "notebooks" / "livedoor_complete_pipeline_colab.ipynb"


def _lines(source: str) -> list[str]:
    return (dedent(source).strip("\n") + "\n").splitlines(keepends=True)


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(source)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _eda_cells() -> list[dict]:
    """Return clean legacy EDA cells without its local-only configuration."""

    with EDA_SOURCE.open(encoding="utf-8") as handle:
        notebook = json.load(handle)
    cells = deepcopy(notebook["cells"])
    for cell in cells:
        if cell.get("cell_type") == "code":
            cell["execution_count"] = None
            cell["outputs"] = []

    overview = cells[0]
    overview["source"] = _lines(
        """
        # Phần A — EDA, feature engineering và exploratory modeling

        Phần này thực hiện quy trình **data analysis end-to-end** cho phân loại tin tức tiếng Nhật:

        1. xác minh schema, checksum và chất lượng dữ liệu;
        2. phân tích feature thô và feature suy ra từ văn bản;
        3. kiểm tra missing, outlier, duplicate, encoding, HTML/URL và leakage;
        4. phân tích độ dài, hệ chữ Nhật, thời gian, nguồn và character n-gram;
        5. đo quan hệ feature–target bằng thống kê, mutual information và $\\chi^2$;
        6. field ablation, supervised feature selection và TF–IDF + Linear SVM;
        7. confusion matrix, per-class metrics, ROC/PR, bootstrap CI và error analysis;
        8. xuất toàn bộ bảng/biểu đồ vào Google Drive.

        **Phân biệt kết quả:** phần A dùng một seed để phân tích sâu và được ghi nhãn
        *exploratory*. Phần B phía dưới mới là ma trận E0–E5 chính thức với ba seed.

        **Nguyên tắc khoa học:** metadata/label không được đưa vào model; duplicate
        không đi qua nhiều split; validation dùng để chọn feature, test chỉ dùng sau
        khi đã khóa cấu hình.
        """
    )
    # Drop the legacy configuration heading and cell; the master configuration
    # above defines the same variables with persistent Colab paths.
    return [overview, *cells[3:]]


def build_notebook() -> dict:
    cells = [
        markdown(
            """
            # Livedoor News — Complete EDA, Feature Engineering & E0–E5 Pipeline

            Notebook Colab chính của project. Chạy các cell từ trên xuống để tải
            dataset public, thực hiện toàn bộ EDA/feature engineering, chạy mô hình
            exploratory và sau đó chạy ma trận thí nghiệm E0–E5 chính thức.

            Dataset và output không được commit vào Git. Notebook nguồn cũng không
            lưu execution output; mọi artifact được ghi vào Google Drive.
            """
        ),
        markdown("## 0. Cấu hình người dùng"),
        code(
            r"""
            # Chỉ cần sửa các đường dẫn này khi cấu trúc Google Drive khác.
            REPO_URL = "https://github.com/Puuffiiii/P4AIDS-BTL.git"
            REPO_DIR = "/content/drive/MyDrive/HCMUT/P4AIDS/P4AIDS-BTL"
            DATA_PATH = "/content/drive/MyDrive/HCMUT/P4AIDS/datasets/livedoor_news"
            OUTPUT_ROOT = "/content/drive/MyDrive/HCMUT/P4AIDS/outputs/livedoor_complete"

            KAGGLE_DATASET = "vochicong/livedoor-news"
            MARKER_RULES_PATH = f"{REPO_DIR}/configs/marker_rules.reviewed.json"

            SEEDS = [1, 2, 67]
            EXPLORATORY_SEED = 1
            DEMO_MODE = False          # True chỉ để smoke-test; không dùng số liệu để báo cáo
            SHOW_TEXT_EXAMPLES = False # Giữ False để không phát tán nội dung bài báo
            DOWNLOAD_IF_MISSING = True
            """
        ),
        markdown("## 1. Chuẩn bị Google Colab và public repository"),
        code(
            r"""
            from google.colab import drive
            drive.mount("/content/drive")
            """
        ),
        code(
            r"""
            from pathlib import Path
            import os
            import subprocess
            import sys

            repo_dir = Path(REPO_DIR).expanduser()
            if not repo_dir.exists():
                repo_dir.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(repo_dir)], check=True)
            elif not (repo_dir / "pyproject.toml").is_file():
                raise FileNotFoundError(f"REPO_DIR tồn tại nhưng không phải project hợp lệ: {repo_dir}")

            os.chdir(repo_dir)
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-e", ".[sudachi,colab]"],
                check=True,
            )
            print(f"Project root: {repo_dir.resolve()}")
            """
        ),
        markdown(
            """
            ## 2. Tải dataset Kaggle public không cần credential

            `kagglehub` tải anonymous đối với public resource không yêu cầu consent.
            Notebook không đọc API token, `kaggle.json` hay Colab Secrets. Nếu Kaggle
            thay đổi quyền truy cập/đòi consent, hãy mở trang dataset để xác nhận điều
            khoản hoặc tự đặt dữ liệu public vào `DATA_PATH`.
            """
        ),
        code(
            r"""
            supported_suffixes = {".csv", ".json", ".jsonl", ".ndjson", ".parquet", ".txt"}
            data_dir = Path(DATA_PATH).expanduser()
            data_dir.mkdir(parents=True, exist_ok=True)

            def discover_dataset_files(root):
                return sorted(
                    p for p in root.rglob("*")
                    if p.is_file() and p.suffix.lower() in supported_suffixes
                )

            dataset_files = discover_dataset_files(data_dir)
            if not dataset_files and not DEMO_MODE:
                if not DOWNLOAD_IF_MISSING:
                    raise FileNotFoundError(f"Không tìm thấy dataset trong {data_dir}")
                import kagglehub
                try:
                    downloaded_path = kagglehub.dataset_download(
                        KAGGLE_DATASET,
                        output_dir=str(data_dir),
                    )
                except Exception as exc:
                    raise RuntimeError(
                        "Không thể tải dataset public ẩn danh. Dataset có thể yêu cầu consent "
                        "hoặc quyền truy cập đã thay đổi. Hãy kiểm tra trang Kaggle hoặc tự đặt "
                        f"dữ liệu vào {data_dir}. Lỗi gốc: {exc}"
                    ) from exc
                print(f"KaggleHub download path: {downloaded_path}")
                dataset_files = discover_dataset_files(data_dir)

            if not dataset_files and not DEMO_MODE:
                raise FileNotFoundError(f"Không có file dữ liệu được hỗ trợ trong {data_dir}")
            if DEMO_MODE:
                print("DEMO_MODE=True — dùng fixture synthetic, tuyệt đối không báo cáo các metric này.")
            else:
                print(f"Dataset: {data_dir}")
                print(f"Số file dữ liệu: {len(dataset_files):,}")
                for path in dataset_files[:20]:
                    print("-", path.relative_to(data_dir))
            """
        ),
        markdown("## 3. Thiết lập đường dẫn phân tích và khả năng tái lập"),
        code(
            r"""
            REPO_ROOT = repo_dir.resolve()
            DATA_PATH = Path(DATA_PATH).expanduser().resolve()
            OUTPUT_ROOT = Path(OUTPUT_ROOT).expanduser().resolve()
            OUTPUT_DIR = OUTPUT_ROOT / "eda_exploratory"
            EXPERIMENT_OUTPUT_ROOT = OUTPUT_ROOT / "official_experiments"
            MASTER_SUMMARY_DIR = OUTPUT_ROOT / "master_summary"

            RANDOM_STATE = EXPLORATORY_SEED
            TEST_SIZE = 0.15
            VALIDATION_SIZE = 0.15
            MAX_EDA_ROWS = 20_000
            MAX_TFIDF_FEATURES = 60_000
            FEATURE_BUDGETS = [5_000, 15_000, 30_000, 60_000]
            TOP_N = 20
            BOOTSTRAP_REPLICATES = 1_000

            for directory in [
                OUTPUT_DIR / "figures", OUTPUT_DIR / "tables",
                EXPERIMENT_OUTPUT_ROOT,
                MASTER_SUMMARY_DIR / "figures", MASTER_SUMMARY_DIR / "tables",
            ]:
                directory.mkdir(parents=True, exist_ok=True)

            print(f"REPO_ROOT             : {REPO_ROOT}")
            print(f"DATA_PATH             : {DATA_PATH}")
            print(f"EDA OUTPUT            : {OUTPUT_DIR}")
            print(f"OFFICIAL OUTPUT ROOT  : {EXPERIMENT_OUTPUT_ROOT}")
            print(f"SEEDS                 : {SEEDS}")
            print(f"DEMO_MODE             : {DEMO_MODE}")
            """
        ),
        *_eda_cells(),
        markdown(
            """
            # Phần B — Ma trận thí nghiệm chính thức E0–E5

            Phần này gọi runner đã được kiểm thử trong `src/` đúng **một lần** bằng
            config E5. Vì config E5 kế thừa E0–E4, một lần gọi sẽ chạy toàn bộ ma trận
            cho mỗi seed mà không lặp lại các config tích lũy.

            - E0: majority baseline
            - E1: character TF–IDF + LinearSVC
            - E2: title/body/concat ablation trên validation
            - E3: character/Sudachi representation ablation trên validation
            - E4: paired marker-removal stress test
            - E5: masked-training mitigation
            """
        ),
        markdown("## 21. Kiểm tra marker rules và tạo resolved config"),
        code(
            r"""
            import json
            from japanese_news_robustness.config import load_config
            from japanese_news_robustness.experiments import run_experiment
            from japanese_news_robustness.perturbation import load_marker_rules

            marker_candidate = Path(MARKER_RULES_PATH).expanduser()
            if marker_candidate.is_file():
                marker_rules, marker_metadata = load_marker_rules(
                    marker_candidate,
                    require_semantic_review=True,
                )
                if marker_rules and not marker_metadata.get("locked", False):
                    raise ValueError("Marker rules có rule được bật nhưng chưa locked=true.")
                selected_marker_path = marker_candidate.resolve()
                print(f"Dùng reviewed marker rules: {selected_marker_path}")
                print(f"Số rule hợp lệ: {len(marker_rules)}")
            else:
                selected_marker_path = REPO_ROOT / "configs" / "marker_rules.json"
                print(
                    "Không tìm thấy reviewed marker rules; dùng rule set rỗng. "
                    "E0–E3 vẫn chạy, E4/E5 sẽ được ghi trạng thái skipped nếu không có eligible rows."
                )

            def yaml_string(value):
                return json.dumps(str(value), ensure_ascii=False)

            official_overrides = [
                f"data.path={yaml_string(DATA_PATH)}",
                f"output.root={yaml_string(EXPERIMENT_OUTPUT_ROOT)}",
                f"train.seeds={json.dumps(SEEDS)}",
                f"markers.rules_path={yaml_string(selected_marker_path)}",
                "experiments.enabled=[e0,e1,e2,e3,e4,e5]",
            ]
            if DEMO_MODE:
                official_overrides.extend([
                    "model.vectorizer.max_features=5000",
                    "eval.bootstrap_replicates=20",
                    "output.save_models=false",
                ])

            official_config = load_config(
                REPO_ROOT / "configs" / "e5_mitigation.yaml",
                official_overrides,
            )
            display(official_config.to_dict())
            """
        ),
        markdown("## 22. Chạy E0–E5 một lần cho toàn bộ seed"),
        code(
            r"""
            if DEMO_MODE:
                # Runner cần một data path thật. Ghi fixture synthetic do phần A tạo
                # vào vùng output tạm thời; file này không phải dữ liệu nghiên cứu.
                demo_path = OUTPUT_ROOT / "synthetic_demo_for_runner.csv"
                raw_df.to_csv(demo_path, index=False)
                official_config = load_config(
                    REPO_ROOT / "configs" / "e5_mitigation.yaml",
                    [
                        f"data.path={yaml_string(demo_path)}",
                        f"output.root={yaml_string(EXPERIMENT_OUTPUT_ROOT)}",
                        f"train.seeds={json.dumps(SEEDS)}",
                        f"markers.rules_path={yaml_string(REPO_ROOT / 'configs' / 'marker_rules.json')}",
                        "experiments.enabled=[e0,e1,e2,e3,e4,e5]",
                        "model.vectorizer.max_features=5000",
                        "eval.bootstrap_replicates=20",
                        "output.save_models=false",
                    ],
                )

            official_summary = run_experiment(official_config)
            print(json.dumps(official_summary, ensure_ascii=False, indent=2, default=str))
            """
        ),
        markdown("## 23. Bảng tổng hợp metric và trạng thái E0–E5"),
        code(
            r"""
            official_dir = Path(official_summary["output_directory"])
            official_results = pd.read_csv(official_dir / "experiment_results.csv")
            metric_columns = [
                "macro_f1_clean", "macro_f1_stress", "robustness_gap",
                "eligible_flip_rate", "c2w", "w2c", "net_harm",
                "worst_class_recall_clean", "worst_class_recall_stress",
                "fit_seconds", "inference_seconds",
            ]
            display(official_results)

            aggregate_rows = []
            for experiment_id, part in official_results.groupby("experiment_id", sort=True):
                row = {
                    "experiment_id": experiment_id,
                    "runs": len(part),
                    "completed": int(part["status"].eq("completed").sum()),
                    "skipped": int(part["status"].eq("skipped").sum()),
                    "evaluation_split": ",".join(sorted(part["evaluation_split"].dropna().astype(str).unique())),
                }
                for metric in metric_columns:
                    values = pd.to_numeric(part[metric], errors="coerce").dropna()
                    row[f"{metric}_mean"] = values.mean() if len(values) else np.nan
                    row[f"{metric}_std"] = values.std(ddof=1) if len(values) > 1 else (0.0 if len(values) else np.nan)
                aggregate_rows.append(row)
            official_aggregate = pd.DataFrame(aggregate_rows)
            display(official_aggregate.round(5))

            official_results.to_csv(
                MASTER_SUMMARY_DIR / "tables" / "official_results_all_seeds.csv", index=False
            )
            official_aggregate.to_csv(
                MASTER_SUMMARY_DIR / "tables" / "official_metrics_mean_std.csv", index=False
            )
            """
        ),
        markdown("## 24. Biểu đồ so sánh E0–E3 và robustness E4–E5"),
        code(
            r"""
            completed_results = official_results[official_results["status"] == "completed"].copy()

            clean_plot = completed_results.dropna(subset=["macro_f1_clean"])
            if not clean_plot.empty:
                clean_summary = clean_plot.groupby("experiment_id").agg(
                    macro_f1=("macro_f1_clean", "mean"),
                    macro_f1_std=("macro_f1_clean", "std"),
                    worst_recall=("worst_class_recall_clean", "mean"),
                ).sort_values("macro_f1")
                fig, ax = plt.subplots(figsize=(12, max(5, .5 * len(clean_summary))))
                y = np.arange(len(clean_summary))
                ax.barh(y - .18, clean_summary["macro_f1"], height=.36, label="Macro-F1")
                ax.barh(y + .18, clean_summary["worst_recall"], height=.36, label="Worst-class recall")
                ax.set_yticks(y, clean_summary.index)
                ax.set_xlim(0, 1.05)
                ax.set_xlabel("Mean score across seeds")
                ax.set_title("Official E0–E5 clean performance")
                ax.legend()
                fig.tight_layout()
                fig.savefig(MASTER_SUMMARY_DIR / "figures" / "official_clean_metrics.png", dpi=170, bbox_inches="tight")
                plt.show()

            robust_columns = ["robustness_gap", "eligible_flip_rate", "c2w", "w2c", "net_harm"]
            robust_plot = completed_results.dropna(subset=["robustness_gap"])
            if not robust_plot.empty:
                robust_summary = robust_plot.groupby("experiment_id")[robust_columns].mean()
                fig, ax = plt.subplots(figsize=(11, 5))
                robust_summary.plot(kind="bar", ax=ax)
                ax.axhline(0, color="black", linewidth=.8)
                ax.set_title("Official marker robustness and mitigation metrics")
                ax.set_ylabel("Mean across seeds")
                ax.tick_params(axis="x", rotation=15)
                ax.legend(ncol=3)
                fig.tight_layout()
                fig.savefig(MASTER_SUMMARY_DIR / "figures" / "official_robustness_metrics.png", dpi=170, bbox_inches="tight")
                plt.show()
            else:
                print("Không có robustness metric hợp lệ; E4/E5 đã skipped hoặc không có eligible rows.")
            """
        ),
        markdown("## 25. Per-class metric, recall degradation và bootstrap CI"),
        code(
            r"""
            per_class_rows = []
            bootstrap_rows = []
            for seed in SEEDS:
                seed_dir = official_dir / f"seed{seed}"
                evaluation_path = seed_dir / "evaluation.json"
                if not evaluation_path.is_file():
                    continue
                evaluations = json.loads(evaluation_path.read_text(encoding="utf-8"))
                for experiment_id, payload in evaluations.items():
                    if "per_class" in payload:
                        for label, metrics in payload["per_class"].items():
                            per_class_rows.append({
                                "seed": seed, "experiment_id": experiment_id,
                                "condition": "clean", "category": label, **metrics,
                            })
                    if "clean" in payload and "stress" in payload:
                        degradation = payload.get("per_class_recall_degradation", {})
                        for condition in ["clean", "stress"]:
                            for label, metrics in payload[condition]["per_class"].items():
                                per_class_rows.append({
                                    "seed": seed, "experiment_id": experiment_id,
                                    "condition": condition, "category": label,
                                    **metrics,
                                    "recall_degradation": degradation.get(label, np.nan),
                                })

                for filename, family in [
                    ("e4_bootstrap.json", "e4"),
                    ("e5_comparison_bootstrap.json", "e5_comparison"),
                ]:
                    path = seed_dir / filename
                    if not path.is_file():
                        continue
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    for metric, interval in payload.get("intervals", {}).items():
                        if interval is not None:
                            bootstrap_rows.append({
                                "seed": seed, "family": family, "metric": metric, **interval
                            })

            per_class_official = pd.DataFrame(per_class_rows)
            bootstrap_intervals = pd.DataFrame(bootstrap_rows)
            if not per_class_official.empty:
                display(per_class_official)
                per_class_official.to_csv(
                    MASTER_SUMMARY_DIR / "tables" / "official_per_class_metrics.csv", index=False
                )
            if not bootstrap_intervals.empty:
                display(bootstrap_intervals)
                bootstrap_intervals.to_csv(
                    MASTER_SUMMARY_DIR / "tables" / "official_bootstrap_intervals.csv", index=False
                )
            """
        ),
        markdown("## 26. Kiểm kê toàn bộ artifact"),
        code(
            r"""
            all_artifacts = []
            for path in sorted(OUTPUT_ROOT.rglob("*")):
                if path.is_file():
                    all_artifacts.append({
                        "file": str(path.relative_to(OUTPUT_ROOT)),
                        "size_kb": path.stat().st_size / 1024,
                    })
            all_artifact_table = pd.DataFrame(all_artifacts)
            display(all_artifact_table.round({"size_kb": 1}))
            all_artifact_table.to_csv(
                MASTER_SUMMARY_DIR / "tables" / "artifact_inventory.csv", index=False
            )
            print(f"Tổng cộng: {len(all_artifact_table):,} artifact trong {OUTPUT_ROOT}")
            """
        ),
        markdown(
            """
            ## Checklist trước khi dùng kết quả trong báo cáo

            - `DEMO_MODE=False` và manifest/hash đúng dataset đã chọn.
            - Không có duplicate group đi qua nhiều split.
            - Exploratory metrics và official E0–E5 metrics được trình bày riêng.
            - E2/E3 chỉ được dùng để lựa chọn trên validation; không chọn lại bằng test.
            - E4/E5 chỉ được diễn giải khi marker rules đã được human-review, locked và có eligible support.
            - Báo cáo mean/std qua ba seed, per-class support và bootstrap CI; không chỉ báo cáo accuracy.
            - Không commit dataset, raw article text, model weights hoặc notebook execution output.
            """
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def serialize_notebook() -> str:
    return json.dumps(build_notebook(), ensure_ascii=False, indent=1) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the committed notebook differs from the deterministic build.",
    )
    args = parser.parse_args()
    content = serialize_notebook()
    if args.check:
        if not DESTINATION.is_file() or DESTINATION.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Notebook is stale; run {Path(__file__).name}")
        print(f"Notebook is up to date: {DESTINATION}")
        return
    DESTINATION.write_text(content, encoding="utf-8")
    print(f"Wrote {DESTINATION} with {len(build_notebook()['cells'])} cells")


if __name__ == "__main__":
    main()
