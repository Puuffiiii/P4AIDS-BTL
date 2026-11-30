"""Build the comprehensive Vietnamese text-dataset EDA notebook.

The notebook is generated from plain Python strings so that its fairly large
JSON document remains maintainable and reviewable in source control.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks" / "text_dataset_deep_analysis.ipynb"


def _lines(source: str) -> list[str]:
    text = dedent(source).strip("\n") + "\n"
    return text.splitlines(keepends=True)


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


cells = [
    markdown(
        r"""
        # Phân tích chuyên sâu dataset văn bản Livedoor News

        Notebook này thực hiện một quy trình **data analysis end-to-end** cho bài toán phân loại tin tức tiếng Nhật:

        1. xác minh schema, checksum và chất lượng dữ liệu;
        2. phân tích từng feature thô và feature được suy ra từ văn bản;
        3. kiểm tra missing, outlier, duplicate, lỗi encoding, HTML/URL và nguy cơ leakage;
        4. phân tích độ dài, hệ chữ Nhật, thời gian, nguồn, miền URL và character n-gram;
        5. đo quan hệ feature–target bằng kiểm định thống kê, effect size, mutual information và $\chi^2$;
        6. feature ablation, supervised feature selection, baseline và mô hình TF–IDF + Linear SVM;
        7. confusion matrix, per-class metrics, ROC/PR, bootstrap CI, độ tự tin và error analysis;
        8. xuất toàn bộ bảng/biểu đồ để dùng cho báo cáo.

        **Nguyên tắc khoa học:** không suy diễn kết quả khi chưa chạy trên dataset thật; không đưa metadata/label vào model; duplicate không được đi qua nhiều split; validation dùng để chọn feature, test chỉ dùng một lần sau khi đã chốt cấu hình.

        > Dataset bài báo không nằm trong Git vì điều kiện giấy phép. Đặt CSV/JSON/Parquet hoặc cây thư mục LDCC `.txt` vào `data/raw`, hoặc truyền biến môi trường `JNR_DATA_PATH`.
        """
    ),
    markdown(
        """
        ## 0. Cấu hình

        Có thể chỉnh trực tiếp các biến dưới đây. `DEMO_MODE=True` chỉ tạo dữ liệu nhỏ để kiểm tra notebook có chạy; mọi con số ở chế độ này **không phải kết quả nghiên cứu**.
        """
    ),
    code(
        r"""
        from pathlib import Path
        import os

        # Tự tìm project root dù notebook được mở từ thư mục gốc hay notebooks/.
        _cwd = Path.cwd().resolve()
        REPO_ROOT = next(
            (p for p in [_cwd, *_cwd.parents] if (p / "pyproject.toml").exists()),
            _cwd.parent if _cwd.name == "notebooks" else _cwd,
        )

        DATA_PATH = Path(os.getenv("JNR_DATA_PATH", str(REPO_ROOT / "data" / "raw"))).expanduser()
        OUTPUT_DIR = Path(os.getenv("JNR_EDA_OUTPUT", str(REPO_ROOT / "outputs" / "eda"))).expanduser()
        DEMO_MODE = os.getenv("JNR_DEMO_MODE", "0") == "1"
        SHOW_TEXT_EXAMPLES = False  # chỉ bật khi giấy phép/quyền riêng tư cho phép
        RANDOM_STATE = 42
        TEST_SIZE = 0.15
        VALIDATION_SIZE = 0.15
        MAX_EDA_ROWS = 20_000       # sample có seed cho các phép vector hóa EDA nặng
        MAX_TFIDF_FEATURES = 60_000
        FEATURE_BUDGETS = [5_000, 15_000, 30_000, 60_000]
        TOP_N = 20
        BOOTSTRAP_REPLICATES = 1_000

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "figures").mkdir(exist_ok=True)
        (OUTPUT_DIR / "tables").mkdir(exist_ok=True)

        print(f"REPO_ROOT : {REPO_ROOT}")
        print(f"DATA_PATH : {DATA_PATH}")
        print(f"OUTPUT_DIR: {OUTPUT_DIR}")
        print(f"DEMO_MODE : {DEMO_MODE}")
        """
    ),
    markdown("## 1. Import thư viện và thiết lập tái lập"),
    code(
        r"""
        import json
        import math
        import re
        import sys
        import time
        import warnings
        from collections import Counter
        from urllib.parse import urlparse

        os.environ.setdefault("MPLCONFIGDIR", "/tmp/jnr-matplotlib-cache")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        import numpy as np
        import pandas as pd
        try:
            from IPython.display import Markdown, display
        except ImportError:  # cho phép smoke-test bằng Python thuần
            class Markdown(str):
                pass
            def display(value):
                print(value)
        from scipy.stats import kruskal
        from sklearn.dummy import DummyClassifier
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
        from sklearn.feature_selection import chi2, mutual_info_classif
        from sklearn.metrics import (
            ConfusionMatrixDisplay, accuracy_score, average_precision_score,
            balanced_accuracy_score, classification_report, cohen_kappa_score,
            confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve,
            roc_auc_score, roc_curve,
        )
        from sklearn.preprocessing import label_binarize
        from sklearn.svm import LinearSVC

        sys.path.insert(0, str(REPO_ROOT / "src"))
        from japanese_news_robustness.audit import audit_dataset
        from japanese_news_robustness.data import load_dataset, normalize_columns
        from japanese_news_robustness.preprocessing import prepare_dataset
        from japanese_news_robustness.splitting import create_split

        np.random.seed(RANDOM_STATE)
        pd.set_option("display.max_columns", 100)
        pd.set_option("display.max_colwidth", 100)
        plt.style.use("seaborn-v0_8-whitegrid")
        _font_names = {font.name for font in font_manager.fontManager.ttflist}
        _jp_font = next((name for name in ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Hiragino Sans"] if name in _font_names), None)
        if _jp_font:
            plt.rcParams["font.family"] = _jp_font
        else:
            warnings.warn("Không tìm thấy font tiếng Nhật; cài Noto Sans CJK JP nếu nhãn biểu đồ bị ô vuông.")
        plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold", "axes.unicode_minus": False})
        warnings.filterwarnings("ignore", category=FutureWarning)

        def save_show(name, fig=None):
            # Lưu figure với tên ổn định rồi hiển thị.
            fig = fig or plt.gcf()
            fig.tight_layout()
            path = OUTPUT_DIR / "figures" / f"{name}.png"
            fig.savefig(path, dpi=170, bbox_inches="tight")
            plt.show()
            print(f"Đã lưu: {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}")

        def safe_divide(a, b):
            return np.divide(a, b, out=np.zeros_like(np.asarray(a, dtype=float)), where=np.asarray(b) != 0)
        """
    ),
    markdown("## 2. Nạp dữ liệu và xác minh nguồn"),
    code(
        r"""
        def make_demo_frame(n_per_class=30):
            # Fixture kỹ thuật có chủ đích; không dùng để báo cáo kết quả.
            rng = np.random.default_rng(RANDOM_STATE)
            templates = {
                "sports-watch": ("スポーツ速報", "試合 選手 チーム 得点 優勝 大会"),
                "it-life-hack": ("テクノロジー情報", "スマートフォン アプリ 技術 開発 デジタル"),
                "kaden-channel": ("暮らしと家電", "新製品 家庭 生活 便利 デザイン レビュー"),
            }
            rows = []
            for label, (title_seed, body_seed) in templates.items():
                for i in range(n_per_class):
                    noise = " ".join(rng.choice(["東京", "発表", "今日", "人気", "最新"], size=3))
                    rows.append({
                        "article_id": f"{label}-{i:03d}", "category": label,
                        "title_raw": f"{title_seed} {i}",
                        "body_raw": f"{body_seed}。{noise}。記事番号{i}です。",
                        "url": f"https://example.jp/{label}/{i}",
                        "date_raw": f"2012-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}",
                        "source_file": f"{label}/{i}.txt",
                    })
            return normalize_columns(pd.DataFrame(rows)), {
                "dataset_name": "SYNTHETIC TECHNICAL FIXTURE — NOT RESEARCH DATA",
                "rows": len(rows), "number_of_classes": len(templates), "sha256": None,
                "source_format": "generated_demo", "parse_errors": [],
            }

        if DEMO_MODE:
            raw_df, manifest = make_demo_frame()
        else:
            supported = {".csv", ".json", ".jsonl", ".ndjson", ".parquet", ".txt"}
            available = DATA_PATH.is_file() or (
                DATA_PATH.is_dir() and any(p.suffix.lower() in supported for p in DATA_PATH.rglob("*"))
            )
            if not available:
                raise FileNotFoundError(
                    f"Không tìm thấy dataset ở {DATA_PATH}. Hãy đặt dữ liệu vào data/raw, "
                    "đặt JNR_DATA_PATH=/duong/dan/dataset, hoặc JNR_DEMO_MODE=1 để smoke test."
                )
            raw_df, manifest = load_dataset({
                "path": str(DATA_PATH), "format": "auto", "encoding": "utf-8",
                "recursive": True, "columns": {},
            })

        df = prepare_dataset(raw_df, {"unicode_form": "NFC", "collapse_whitespace": True})
        print(json.dumps(manifest, ensure_ascii=False, indent=2, default=str)[:5000])
        print(f"\nKích thước sau chuẩn hóa: {df.shape[0]:,} dòng × {df.shape[1]:,} cột")
        display(df.head(3).drop(columns=["title_raw", "body_raw", "title_norm", "body_norm"], errors="ignore"))
        """
    ),
    markdown(
        """
        ### Ý nghĩa schema chuẩn

        | Feature | Vai trò | Có đưa vào model? | Lưu ý |
        |---|---|---:|---|
        | `article_id` | định danh ổn định | Không | dùng để truy vết/split |
        | `category` | nhãn chủ đề | Target | không được xuất hiện trong input |
        | `title_raw`, `body_raw` | văn bản gốc | Không trực tiếp | giữ nguyên để audit |
        | `title_norm`, `body_norm` | NFC + chuẩn hóa khoảng trắng | Có | nguồn feature chính |
        | `url`, `date_raw`, `source_file` | metadata | Không | chỉ EDA; có nguy cơ leakage |
        | `*_char_count`, `*_ratio` | feature mô tả | Chỉ phân tích | đo cấu trúc/phong cách |
        | `exact_duplicate_group` | nhóm văn bản trùng | Không | bảo vệ split khỏi leakage |
        """
    ),
    markdown("## 3. Tổng quan schema, kiểu dữ liệu, cardinality và chất lượng"),
    code(
        r"""
        schema = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "non_null": df.notna().sum(),
            "missing_n": df.isna().sum(),
            "missing_pct": df.isna().mean().mul(100),
            "n_unique": df.nunique(dropna=True),
        }).sort_values(["missing_pct", "n_unique"], ascending=[False, False])
        schema["unique_pct"] = 100 * schema["n_unique"] / len(df)
        display(schema.round(3))
        schema.to_csv(OUTPUT_DIR / "tables" / "schema_profile.csv", encoding="utf-8-sig")

        audit_summary, quality_checks, class_distribution = audit_dataset(df)
        display(pd.DataFrame({
            "metric": ["Số bài", "Số lớp", "Lớp nhỏ nhất", "Entropy nhãn (nats)", "Bản ghi thuộc nhóm trùng"],
            "value": [audit_summary["rows"], audit_summary["number_of_classes"],
                      audit_summary["minimum_class_support"], audit_summary["class_entropy_nats"],
                      audit_summary["exact_duplicate_records"]],
        }))
        display(quality_checks.round({"percent": 3}))
        quality_checks.to_csv(OUTPUT_DIR / "tables" / "quality_checks.csv", index=False, encoding="utf-8-sig")
        """
    ),
    code(
        r"""
        # Missing thực tế với text rỗng được tính riêng vì loader chuẩn hóa NaN thành chuỗi rỗng.
        missing_profile = pd.DataFrame({
            "feature": ["title_raw", "body_raw", "url", "date_raw", "source_file"],
            "empty_n": [df[c].astype(str).str.strip().eq("").sum() for c in ["title_raw", "body_raw", "url", "date_raw", "source_file"]],
        })
        missing_profile["empty_pct"] = 100 * missing_profile["empty_n"] / len(df)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        bars = ax.barh(missing_profile["feature"], missing_profile["empty_pct"], color="#D55E00")
        ax.bar_label(bars, fmt="%.2f%%", padding=3)
        ax.set(xlabel="Tỷ lệ rỗng (%)", title="Missing/empty theo feature nguồn")
        ax.set_xlim(0, max(1, missing_profile["empty_pct"].max() * 1.18))
        save_show("01_missing_by_feature", fig)
        display(missing_profile)
        """
    ),
    markdown("## 4. Feature engineering phục vụ EDA (không làm thay đổi văn bản gốc)"),
    code(
        r"""
        URL_RE = re.compile(r"https?://|www\.", re.I)
        HTML_RE = re.compile(r"<[^>]{1,200}>")
        EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
        EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF]")
        SENTENCE_RE = re.compile(r"[。！？!?]+")

        combined = (df["title_norm"].fillna("") + "\n" + df["body_norm"].fillna("")).astype(str)
        df["total_char_count"] = df["title_char_count"] + df["body_char_count"]
        df["title_body_length_ratio"] = safe_divide(df["title_char_count"], df["body_char_count"])
        df["line_count"] = combined.str.count("\n") + 1
        df["sentence_count"] = combined.map(lambda s: len(SENTENCE_RE.findall(s)))
        df["punctuation_count"] = combined.str.count(r"[、。！？!?.,:;：；]")
        df["punctuation_ratio"] = safe_divide(df["punctuation_count"], df["total_char_count"])
        df["whitespace_ratio"] = combined.map(lambda s: sum(ch.isspace() for ch in s)) / combined.str.len().clip(lower=1)
        df["has_url_in_text"] = combined.str.contains(URL_RE, na=False)
        df["has_html"] = combined.str.contains(HTML_RE, na=False)
        df["has_email"] = combined.str.contains(EMAIL_RE, na=False)
        df["has_emoji"] = combined.str.contains(EMOJI_RE, na=False)
        df["replacement_char_count"] = combined.str.count("�")
        df["published_at"] = pd.to_datetime(df["date_raw"], errors="coerce", utc=True)
        df["year_month"] = df["published_at"].dt.to_period("M").astype(str)
        df.loc[df["published_at"].isna(), "year_month"] = "NaT"
        df["url_domain"] = df["url"].map(lambda x: urlparse(str(x)).netloc.lower() or "(missing)")

        engineered = [
            "title_char_count", "body_char_count", "total_char_count", "title_body_length_ratio",
            "line_count", "sentence_count", "punctuation_count", "punctuation_ratio", "whitespace_ratio",
            "kanji_ratio", "hiragana_ratio", "katakana_ratio", "latin_ratio", "digit_ratio", "other_ratio",
        ]
        display(df[engineered].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T.round(4))
        """
    ),
    markdown("## 5. Target: phân bố lớp, imbalance và entropy"),
    code(
        r"""
        counts = df["category"].value_counts().sort_values(ascending=True)
        priors = counts / counts.sum()
        entropy = -(priors * np.log2(priors)).sum()
        normalized_entropy = entropy / np.log2(len(counts)) if len(counts) > 1 else 0
        imbalance_ratio = counts.max() / counts.min()
        gini_impurity = 1 - np.square(priors).sum()

        target_metrics = pd.DataFrame({
            "metric": ["n_classes", "majority_prior", "minority_prior", "imbalance_ratio_max/min",
                       "entropy_bits", "normalized_entropy", "gini_impurity"],
            "value": [len(counts), priors.max(), priors.min(), imbalance_ratio,
                      entropy, normalized_entropy, gini_impurity],
        })
        display(target_metrics.round(5))

        fig, axes = plt.subplots(1, 2, figsize=(15, max(5, len(counts) * .45)))
        colors = plt.cm.viridis(np.linspace(.15, .85, len(counts)))
        bars = axes[0].barh(counts.index.astype(str), counts.values, color=colors)
        axes[0].bar_label(bars, fmt="%d", padding=3)
        axes[0].set(title="Số bài theo category", xlabel="Số bài")
        axes[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)
        axes[1].set_title("Tỷ trọng category")
        save_show("02_class_distribution", fig)
        class_distribution.to_csv(OUTPUT_DIR / "tables" / "class_distribution.csv", index=False, encoding="utf-8-sig")
        """
    ),
    markdown("## 6. Phân bố độ dài: title, body, outlier và quan hệ với category"),
    code(
        r"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        for ax, col, color in zip(axes[0], ["title_char_count", "body_char_count"], ["#0072B2", "#009E73"]):
            cap = df[col].quantile(.99)
            ax.hist(df[col].clip(upper=cap), bins=50, color=color, alpha=.85)
            ax.axvline(df[col].median(), color="black", linestyle="--", label=f"median={df[col].median():.0f}")
            ax.set(title=f"Phân bố {col} (clip P99)", xlabel="Số ký tự", ylabel="Số bài")
            ax.legend()

        labels = sorted(df["category"].astype(str).unique())
        for ax, col in zip(axes[1], ["title_char_count", "body_char_count"]):
            values = [np.log1p(df.loc[df["category"] == label, col]) for label in labels]
            ax.boxplot(values, tick_labels=labels, showfliers=False)
            ax.tick_params(axis="x", rotation=40)
            ax.set(title=f"log1p({col}) theo category", ylabel="log(1 + số ký tự)")
        save_show("03_length_distributions", fig)

        length_by_class = df.groupby("category")[["title_char_count", "body_char_count", "total_char_count"]].agg(
            ["count", "mean", "median", "std", lambda s: s.quantile(.95)]
        )
        length_by_class.columns = [f"{a}_{'p95' if b == '<lambda_0>' else b}" for a, b in length_by_class.columns]
        display(length_by_class.round(2))
        length_by_class.to_csv(OUTPUT_DIR / "tables" / "length_by_class.csv", encoding="utf-8-sig")
        """
    ),
    code(
        r"""
        # IQR outlier chỉ để gắn cờ, không tự động xóa vì bài dài có thể hoàn toàn hợp lệ.
        outlier_rows = []
        for col in ["title_char_count", "body_char_count", "total_char_count"]:
            q1, q3 = df[col].quantile([.25, .75])
            iqr = q3 - q1
            lower, upper = max(0, q1 - 1.5 * iqr), q3 + 1.5 * iqr
            mask = (df[col] < lower) | (df[col] > upper)
            outlier_rows.append({"feature": col, "lower": lower, "upper": upper,
                                 "outlier_n": mask.sum(), "outlier_pct": 100 * mask.mean()})
        outlier_summary = pd.DataFrame(outlier_rows)
        display(outlier_summary.round(3))

        # Kruskal–Wallis (phi tham số) + epsilon-squared effect size cho từng feature số.
        stat_rows = []
        labels = sorted(df["category"].astype(str).unique())
        for col in engineered:
            groups = [df.loc[df["category"] == label, col].dropna().values for label in labels]
            if all(len(g) > 0 for g in groups) and sum(np.std(g) > 0 for g in groups) >= 1:
                h, p = kruskal(*groups)
                n, k = sum(map(len, groups)), len(groups)
                epsilon_sq = max(0, (h - k + 1) / max(1, n - k))
                stat_rows.append({"feature": col, "H": h, "p_value": p, "epsilon_squared": epsilon_sq})
        feature_tests = pd.DataFrame(stat_rows).sort_values("epsilon_squared", ascending=False)
        feature_tests["p_bonferroni"] = np.minimum(1, feature_tests["p_value"] * len(feature_tests))
        display(feature_tests.round(6))
        feature_tests.to_csv(OUTPUT_DIR / "tables" / "numeric_feature_tests.csv", index=False, encoding="utf-8-sig")
        """
    ),
    markdown("## 7. Thành phần hệ chữ Nhật và dấu hiệu phong cách"),
    code(
        r"""
        script_cols = ["kanji_ratio", "hiragana_ratio", "katakana_ratio", "latin_ratio", "digit_ratio", "other_ratio"]
        script_means = df.groupby("category")[script_cols].mean()
        fig, ax = plt.subplots(figsize=(11, max(4.5, len(script_means) * .55)))
        image = ax.imshow(script_means.values, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(script_cols)), [c.replace("_ratio", "") for c in script_cols], rotation=30, ha="right")
        ax.set_yticks(range(len(script_means)), script_means.index)
        ax.set_title("Tỷ lệ hệ chữ trung bình theo category")
        for i in range(script_means.shape[0]):
            for j in range(script_means.shape[1]):
                ax.text(j, i, f"{script_means.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=ax, label="Tỷ lệ")
        save_show("04_script_ratio_heatmap", fig)
        display(script_means.round(4))
        """
    ),
    code(
        r"""
        artifact_cols = ["has_url_in_text", "has_html", "has_email", "has_emoji"]
        artifact_rates = df.groupby("category")[artifact_cols].mean().mul(100)
        artifact_rates.loc["ALL"] = df[artifact_cols].mean().mul(100)
        fig, ax = plt.subplots(figsize=(11, max(4.5, len(artifact_rates) * .5)))
        im = ax.imshow(artifact_rates.values, cmap="OrRd", aspect="auto", vmin=0)
        ax.set_xticks(range(len(artifact_cols)), [c.replace("has_", "") for c in artifact_cols], rotation=25)
        ax.set_yticks(range(len(artifact_rates)), artifact_rates.index)
        ax.set_title("Tỷ lệ artifact trong text (%)")
        for i in range(len(artifact_rates)):
            for j in range(len(artifact_cols)):
                ax.text(j, i, f"{artifact_rates.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, label="% bài")
        save_show("05_text_artifacts", fig)
        display(artifact_rates.round(3))
        """
    ),
    markdown("## 8. Thời gian và nguồn dữ liệu (chỉ EDA, không đưa vào model)"),
    code(
        r"""
        date_valid_rate = df["published_at"].notna().mean()
        print(f"Tỷ lệ parse được date: {date_valid_rate:.2%}")
        if date_valid_rate >= .20 and df.loc[df["published_at"].notna(), "year_month"].nunique() > 1:
            time_table = pd.crosstab(df["year_month"], df["category"])
            time_table = time_table.drop(index="NaT", errors="ignore").sort_index()
            fig, ax = plt.subplots(figsize=(15, 6))
            time_table.plot(ax=ax, marker="o", linewidth=1.5)
            ax.set(title="Số bài theo thời gian và category", xlabel="Tháng", ylabel="Số bài")
            ax.tick_params(axis="x", rotation=60)
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
            save_show("06_time_distribution", fig)
            display(time_table.tail(12))
        else:
            print("Không đủ date hợp lệ/biến thiên để vẽ time series.")

        domain_table = pd.crosstab(df["url_domain"], df["category"])
        display(domain_table.sort_values(domain_table.columns.tolist(), ascending=False).head(20))
        print(f"Số domain: {df['url_domain'].nunique():,}; số source_file: {df['source_file'].nunique():,}")
        """
    ),
    markdown("## 9. Exact duplicate, xung đột nhãn và nguy cơ leakage"),
    code(
        r"""
        dup_sizes = df.groupby("exact_duplicate_group").size().sort_values(ascending=False)
        duplicate_groups = dup_sizes[dup_sizes > 1]
        label_conflicts = df.groupby("exact_duplicate_group")["category"].nunique()
        conflict_groups = label_conflicts[label_conflicts > 1]
        duplicate_summary = pd.DataFrame({
            "metric": ["unique_text_groups", "duplicate_groups", "rows_in_duplicate_groups",
                       "largest_group", "cross_label_duplicate_groups"],
            "value": [len(dup_sizes), len(duplicate_groups), int(duplicate_groups.sum()),
                      int(dup_sizes.max()), len(conflict_groups)],
        })
        display(duplicate_summary)
        if len(duplicate_groups):
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.hist(duplicate_groups.values, bins=range(2, int(duplicate_groups.max()) + 2), align="left", color="#CC79A7")
            ax.set(title="Kích thước các nhóm exact duplicate", xlabel="Số bài trong nhóm", ylabel="Số nhóm")
            save_show("07_duplicate_group_sizes", fig)
        if len(conflict_groups):
            display(Markdown(f"**Cảnh báo:** có {len(conflict_groups)} nhóm text giống nhau nhưng mang nhiều nhãn. Cần review nhãn trước modeling."))
        else:
            print("Không phát hiện exact duplicate mang nhãn xung đột.")
        """
    ),
    markdown(
        """
        ## 10. Character n-gram: feature tự nhiên cho tiếng Nhật

        Character n-gram không đòi hỏi tokenizer tiếng Nhật, chịu được biến thể từ/cách viết và là baseline dễ giải thích. Các bảng dưới đây chỉ là **association**, chưa đủ để khẳng định quan hệ nhân quả hay “shortcut”.
        """
    ),
    code(
        r"""
        eda_df = df if len(df) <= MAX_EDA_ROWS else df.sample(MAX_EDA_ROWS, random_state=RANDOM_STATE)
        eda_text = (eda_df["title_norm"] + "\n[BODY]\n" + eda_df["body_norm"]).astype(str)
        min_df_eda = 2 if len(eda_df) >= 100 else 1
        count_vec = CountVectorizer(analyzer="char", ngram_range=(2, 4), min_df=min_df_eda, max_features=30_000)
        X_count = count_vec.fit_transform(eda_text)
        terms = np.asarray(count_vec.get_feature_names_out())
        term_frequency = np.asarray(X_count.sum(axis=0)).ravel()
        document_frequency = np.asarray((X_count > 0).sum(axis=0)).ravel()
        top_idx = np.argsort(term_frequency)[-TOP_N:][::-1]
        top_ngrams = pd.DataFrame({
            "ngram": terms[top_idx], "term_frequency": term_frequency[top_idx],
            "document_frequency": document_frequency[top_idx],
            "document_pct": 100 * document_frequency[top_idx] / len(eda_df),
        })
        display(top_ngrams)
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.barh(top_ngrams["ngram"][::-1], top_ngrams["term_frequency"][::-1], color="#56B4E9")
        ax.set(title=f"Top {TOP_N} character n-gram toàn corpus", xlabel="Tần suất")
        save_show("08_global_top_ngrams", fig)
        top_ngrams.to_csv(OUTPUT_DIR / "tables" / "global_top_ngrams.csv", index=False, encoding="utf-8-sig")
        """
    ),
    code(
        r"""
        # Chi-square one-vs-rest: n-gram phân biệt từng category mạnh nhất.
        distinctive_rows = []
        y_eda = eda_df["category"].astype(str).to_numpy()
        for label in sorted(np.unique(y_eda)):
            scores, p_values = chi2(X_count, y_eda == label)
            valid = np.nan_to_num(scores, nan=-np.inf)
            for rank, idx in enumerate(np.argsort(valid)[-TOP_N:][::-1], 1):
                distinctive_rows.append({
                    "category": label, "rank": rank, "ngram": terms[idx],
                    "chi2": scores[idx], "p_value": p_values[idx],
                    "doc_frequency": int(document_frequency[idx]),
                })
        distinctive = pd.DataFrame(distinctive_rows)
        display(distinctive.pivot(index="rank", columns="category", values="ngram").head(15))

        n_classes = distinctive["category"].nunique()
        fig, axes = plt.subplots(math.ceil(n_classes / 3), 3, figsize=(17, 4.5 * math.ceil(n_classes / 3)), squeeze=False)
        for ax, (label, part) in zip(axes.flat, distinctive.groupby("category")):
            part = part.head(12).sort_values("chi2")
            ax.barh(part["ngram"], part["chi2"], color="#E69F00")
            ax.set_title(str(label)); ax.set_xlabel("chi-square")
        for ax in axes.flat[n_classes:]: ax.axis("off")
        fig.suptitle("N-gram liên quan mạnh nhất với từng category", y=1.01, fontsize=14, fontweight="bold")
        save_show("09_distinctive_ngrams_chi2", fig)
        distinctive.to_csv(OUTPUT_DIR / "tables" / "distinctive_ngrams_chi2.csv", index=False, encoding="utf-8-sig")
        """
    ),
    markdown("## 11. Tương quan giữa feature số và Mutual Information với target"),
    code(
        r"""
        numeric_df = df[engineered].replace([np.inf, -np.inf], np.nan).fillna(0)
        corr = numeric_df.corr(method="spearman")
        fig, ax = plt.subplots(figsize=(13, 11))
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=75, ha="right", fontsize=8)
        ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
        ax.set_title("Spearman correlation giữa feature mô tả")
        fig.colorbar(im, ax=ax, label="rho")
        save_show("10_numeric_spearman_correlation", fig)

        discrete_mask = np.array([c.endswith("_count") or c in {"line_count", "sentence_count"} for c in engineered])
        mi_values = mutual_info_classif(
            numeric_df.to_numpy(), df["category"].astype(str), discrete_features=discrete_mask,
            random_state=RANDOM_STATE,
        )
        numeric_mi = pd.DataFrame({"feature": engineered, "mutual_information": mi_values}).sort_values(
            "mutual_information", ascending=False
        )
        display(numeric_mi)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(numeric_mi["feature"][::-1], numeric_mi["mutual_information"][::-1], color="#009E73")
        ax.set(title="Mutual Information: feature mô tả ↔ category", xlabel="MI (nats, ước lượng)")
        save_show("11_numeric_mutual_information", fig)
        numeric_mi.to_csv(OUTPUT_DIR / "tables" / "numeric_mutual_information.csv", index=False, encoding="utf-8-sig")
        """
    ),
    markdown(
        """
        ## 12. Split chống leakage và baseline

        Split 70/15/15 được stratify theo category và **group theo exact duplicate**. Validation dùng cho title/body ablation và chọn số feature. Test được giữ kín cho đến cấu hình cuối.
        """
    ),
    code(
        r"""
        split_df, split_manifest = create_split(df, {
            "train_size": 1 - VALIDATION_SIZE - TEST_SIZE,
            "validation_size": VALIDATION_SIZE,
            "test_size": TEST_SIZE,
            "group_column": "exact_duplicate_group",
        }, seed=RANDOM_STATE)
        display(pd.crosstab(split_df["split"], split_df["category"], margins=True))
        print(json.dumps(split_manifest, ensure_ascii=False, indent=2))

        labels = sorted(split_df["category"].astype(str).unique())
        train = split_df[split_df["split"] == "train"].copy()
        validation = split_df[split_df["split"] == "validation"].copy()
        test = split_df[split_df["split"] == "test"].copy()

        dummy = DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
        dummy.fit(np.zeros((len(train), 1)), train["category"])
        dummy_pred = dummy.predict(np.zeros((len(validation), 1)))
        baseline_metrics = pd.DataFrame([{
            "model": "majority_baseline", "accuracy": accuracy_score(validation["category"], dummy_pred),
            "balanced_accuracy": balanced_accuracy_score(validation["category"], dummy_pred),
            "macro_f1": f1_score(validation["category"], dummy_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(validation["category"], dummy_pred, average="weighted", zero_division=0),
        }])
        display(baseline_metrics.round(4))
        """
    ),
    markdown("## 13. Field ablation: title vs body vs kết hợp"),
    code(
        r"""
        def compose(frame, mode):
            if mode == "title": return frame["title_norm"].astype(str)
            if mode == "body": return frame["body_norm"].astype(str)
            if mode == "title+body": return frame["title_norm"].astype(str) + "\n[BODY]\n" + frame["body_norm"].astype(str)
            raise ValueError(mode)

        def metric_row(y_true, y_pred, name, seconds=np.nan):
            return {
                "model": name, "accuracy": accuracy_score(y_true, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
                "mcc": matthews_corrcoef(y_true, y_pred), "cohen_kappa": cohen_kappa_score(y_true, y_pred),
                "fit_seconds": seconds,
            }

        ablation_rows = []
        ablation_models = {}
        min_df_model = 2 if len(train) >= 100 else 1
        for mode in ["title", "body", "title+body"]:
            started = time.perf_counter()
            vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=min_df_model,
                                         sublinear_tf=True, max_features=MAX_TFIDF_FEATURES, dtype=np.float32)
            X_train = vectorizer.fit_transform(compose(train, mode))
            X_val = vectorizer.transform(compose(validation, mode))
            classifier = LinearSVC(C=1.0, random_state=RANDOM_STATE)
            classifier.fit(X_train, train["category"])
            pred = classifier.predict(X_val)
            elapsed = time.perf_counter() - started
            ablation_rows.append(metric_row(validation["category"], pred, mode, elapsed))
            ablation_models[mode] = (vectorizer, classifier, pred)

        ablation_results = pd.concat([baseline_metrics, pd.DataFrame(ablation_rows)], ignore_index=True)
        display(ablation_results.sort_values("macro_f1", ascending=False).round(4))
        selected_field = pd.DataFrame(ablation_rows).sort_values("macro_f1", ascending=False).iloc[0]["model"]
        print(f"Field được chọn hoàn toàn trên validation: {selected_field}")

        fig, ax = plt.subplots(figsize=(10, 5))
        plot_df = ablation_results.set_index("model")[["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]]
        plot_df.plot(kind="bar", ax=ax)
        ax.set(title="Validation metrics — field ablation", ylabel="Score", ylim=(0, 1.05))
        ax.tick_params(axis="x", rotation=20)
        ax.legend(ncol=2)
        save_show("12_field_ablation", fig)
        """
    ),
    markdown(
        r"""
        ## 14. Supervised feature selection bằng $\chi^2$

        Vectorizer được fit **chỉ trên train**. $\chi^2$ xếp hạng n-gram theo quan hệ với nhãn train; số feature $k$ được chọn bằng Macro-F1 trên validation. Cách này tách biệt rõ feature extraction, selection và final test.
        """
    ),
    code(
        r"""
        selector_vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), min_df=min_df_model, sublinear_tf=True,
            max_features=MAX_TFIDF_FEATURES, dtype=np.float32,
        )
        X_train_full = selector_vectorizer.fit_transform(compose(train, selected_field))
        X_val_full = selector_vectorizer.transform(compose(validation, selected_field))
        chi_scores, chi_p = chi2(X_train_full, train["category"].astype(str))
        ranking = np.argsort(np.nan_to_num(chi_scores, nan=-np.inf))[::-1]
        actual_budgets = sorted(set(min(k, X_train_full.shape[1]) for k in FEATURE_BUDGETS + [X_train_full.shape[1]]))

        selection_rows, selection_models = [], {}
        for k in actual_budgets:
            idx = np.sort(ranking[:k])
            clf = LinearSVC(C=1.0, random_state=RANDOM_STATE)
            started = time.perf_counter()
            clf.fit(X_train_full[:, idx], train["category"])
            pred = clf.predict(X_val_full[:, idx])
            row = metric_row(validation["category"], pred, f"chi2_top_{k}", time.perf_counter() - started)
            row["n_features"] = k
            selection_rows.append(row)
            selection_models[k] = (idx, clf, pred)
        selection_results = pd.DataFrame(selection_rows).sort_values("n_features")
        display(selection_results.round(4))
        best_k = int(selection_results.sort_values(["macro_f1", "n_features"], ascending=[False, True]).iloc[0]["n_features"])
        print(f"Số feature được chọn trên validation: k={best_k:,} / {X_train_full.shape[1]:,}")

        fig, ax = plt.subplots(figsize=(10, 5))
        for metric in ["macro_f1", "balanced_accuracy", "accuracy"]:
            ax.plot(selection_results["n_features"], selection_results[metric], marker="o", label=metric)
        ax.axvline(best_k, color="black", linestyle="--", alpha=.6, label=f"selected k={best_k:,}")
        ax.set(title="Feature-selection curve trên validation", xlabel="Số character n-gram", ylabel="Score", ylim=(0, 1.05))
        ax.legend()
        save_show("13_feature_selection_curve", fig)
        selection_results.to_csv(OUTPUT_DIR / "tables" / "feature_selection_validation.csv", index=False, encoding="utf-8-sig")
        """
    ),
    markdown("## 15. Final model và đánh giá duy nhất trên test"),
    code(
        r"""
        trainval = split_df[split_df["split"].isin(["train", "validation"])].copy()
        final_vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), min_df=min_df_model, sublinear_tf=True,
            max_features=MAX_TFIDF_FEATURES, dtype=np.float32,
        )
        started = time.perf_counter()
        X_trainval = final_vectorizer.fit_transform(compose(trainval, selected_field))
        X_test = final_vectorizer.transform(compose(test, selected_field))
        final_chi_scores, final_chi_p = chi2(X_trainval, trainval["category"].astype(str))
        final_ranking = np.argsort(np.nan_to_num(final_chi_scores, nan=-np.inf))[::-1]
        final_idx = np.sort(final_ranking[:min(best_k, X_trainval.shape[1])])
        final_classifier = LinearSVC(C=1.0, random_state=RANDOM_STATE)
        final_classifier.fit(X_trainval[:, final_idx], trainval["category"])
        test_pred = final_classifier.predict(X_test[:, final_idx])
        decision = final_classifier.decision_function(X_test[:, final_idx])
        fit_seconds = time.perf_counter() - started

        final_metrics = metric_row(test["category"], test_pred, "selected_char_tfidf_linear_svc", fit_seconds)
        final_metrics.update({"selected_field": selected_field, "selected_features": len(final_idx),
                              "trainval_rows": len(trainval), "test_rows": len(test)})
        display(pd.DataFrame([final_metrics]).T.rename(columns={0: "value"}))

        report = pd.DataFrame(classification_report(
            test["category"], test_pred, labels=labels, output_dict=True, zero_division=0
        )).T
        display(report.round(4))
        report.to_csv(OUTPUT_DIR / "tables" / "test_classification_report.csv", encoding="utf-8-sig")
        """
    ),
    code(
        r"""
        cm = confusion_matrix(test["category"], test_pred, labels=labels)
        cm_norm = safe_divide(cm, cm.sum(axis=1, keepdims=True))
        fig, axes = plt.subplots(1, 2, figsize=(17, 7))
        for ax, matrix, title, fmt in [
            (axes[0], cm, "Confusion matrix — số lượng", "d"),
            (axes[1], cm_norm, "Confusion matrix — chuẩn hóa theo nhãn thật", ".2f"),
        ]:
            im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if fmt == ".2f" else None)
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            ax.set(xlabel="Dự đoán", ylabel="Nhãn thật", title=title)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, format(matrix[i, j], fmt), ha="center", va="center", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=.046)
        save_show("14_test_confusion_matrices", fig)

        per_class = report.loc[labels, ["precision", "recall", "f1-score", "support"]]
        fig, ax = plt.subplots(figsize=(11, max(5, len(labels) * .55)))
        metric_matrix = per_class[["precision", "recall", "f1-score"]]
        im = ax.imshow(metric_matrix.values, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(3), metric_matrix.columns)
        ax.set_yticks(range(len(labels)), labels)
        for i in range(len(labels)):
            for j in range(3): ax.text(j, i, f"{metric_matrix.iloc[i, j]:.2f}", ha="center", va="center")
        fig.colorbar(im, ax=ax)
        ax.set_title("Per-class test metrics")
        save_show("15_test_per_class_metrics", fig)
        """
    ),
    markdown("## 16. ROC, Precision–Recall và khoảng tin cậy bootstrap"),
    code(
        r"""
        classes = final_classifier.classes_.astype(str)
        if np.ndim(decision) == 1:
            score_matrix = np.column_stack([-decision, decision])
        else:
            score_matrix = np.asarray(decision)
        y_bin = label_binarize(test["category"].astype(str), classes=classes)
        if len(classes) == 2 and y_bin.shape[1] == 1:
            y_bin = np.column_stack([1 - y_bin[:, 0], y_bin[:, 0]])

        curve_rows = []
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for i, label in enumerate(classes):
            if len(np.unique(y_bin[:, i])) < 2: continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], score_matrix[:, i])
            precision, recall, _ = precision_recall_curve(y_bin[:, i], score_matrix[:, i])
            auc = np.trapezoid(tpr, fpr)
            ap = average_precision_score(y_bin[:, i], score_matrix[:, i])
            axes[0].plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
            axes[1].plot(recall, precision, label=f"{label} (AP={ap:.3f})")
            curve_rows.append({"category": label, "roc_auc": auc, "average_precision": ap})
        axes[0].plot([0, 1], [0, 1], "k--", alpha=.5)
        axes[0].set(title="One-vs-rest ROC", xlabel="False Positive Rate", ylabel="True Positive Rate")
        axes[1].set(title="One-vs-rest Precision–Recall", xlabel="Recall", ylabel="Precision")
        for ax in axes: ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        save_show("16_test_roc_pr_curves", fig)
        display(pd.DataFrame(curve_rows).round(4))

        rng = np.random.default_rng(RANDOM_STATE)
        truth = test["category"].astype(str).to_numpy()
        pred = np.asarray(test_pred)
        bootstrap = []
        for _ in range(BOOTSTRAP_REPLICATES):
            idx = rng.integers(0, len(test), len(test))
            bootstrap.append({
                "accuracy": accuracy_score(truth[idx], pred[idx]),
                "macro_f1": f1_score(truth[idx], pred[idx], labels=labels, average="macro", zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(truth[idx], pred[idx]),
            })
        bootstrap_df = pd.DataFrame(bootstrap)
        ci = bootstrap_df.quantile([.025, .5, .975]).T
        ci.columns = ["ci_2.5%", "median", "ci_97.5%"]
        display(ci.round(4))
        ci.to_csv(OUTPUT_DIR / "tables" / "test_bootstrap_ci.csv", encoding="utf-8-sig")
        """
    ),
    markdown("## 17. Độ tự tin, lỗi thường gặp và error analysis an toàn"),
    code(
        r"""
        sorted_scores = np.sort(score_matrix, axis=1)
        margins = sorted_scores[:, -1] - sorted_scores[:, -2]
        errors = test[["article_id", "category", "title_char_count", "body_char_count", "url_domain"]].copy()
        errors["prediction"] = test_pred
        errors["correct"] = errors["category"].astype(str).to_numpy() == np.asarray(test_pred)
        errors["decision_margin"] = margins

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].hist(errors.loc[errors["correct"], "decision_margin"], bins=30, alpha=.7, label="Đúng", color="#009E73")
        axes[0].hist(errors.loc[~errors["correct"], "decision_margin"], bins=30, alpha=.7, label="Sai", color="#D55E00")
        axes[0].set(title="Decision margin theo đúng/sai", xlabel="Top-1 score − top-2 score", ylabel="Số bài")
        axes[0].legend()
        error_rate = errors.groupby("category")["correct"].agg(lambda s: 100 * (1 - s.mean())).sort_values()
        axes[1].barh(error_rate.index, error_rate.values, color="#CC79A7")
        axes[1].set(title="Error rate theo category", xlabel="Error rate (%)")
        save_show("17_error_and_confidence", fig)

        error_summary = errors.groupby(["category", "prediction"]).agg(
            n=("article_id", "size"), median_margin=("decision_margin", "median"),
            median_body_chars=("body_char_count", "median"),
        ).reset_index().sort_values("n", ascending=False)
        display(error_summary.head(25))
        display(errors.loc[~errors["correct"]].sort_values("decision_margin").head(20))
        if SHOW_TEXT_EXAMPLES:
            preview_ids = errors.loc[~errors["correct"]].sort_values("decision_margin").head(10)["article_id"]
            display(test[test["article_id"].isin(preview_ids)][["article_id", "category", "title_raw", "body_raw"]])
        else:
            print("SHOW_TEXT_EXAMPLES=False: không hiển thị nội dung bài để tránh phát tán dữ liệu có giấy phép.")
        errors.to_csv(OUTPUT_DIR / "tables" / "test_error_analysis_no_text.csv", index=False, encoding="utf-8-sig")
        """
    ),
    markdown("## 18. Giải thích mô hình: top hệ số dương theo category"),
    code(
        r"""
        selected_names = final_vectorizer.get_feature_names_out()[final_idx]
        coef = np.asarray(final_classifier.coef_)
        if coef.shape[0] == 1 and len(classes) == 2:
            coef = np.vstack([-coef[0], coef[0]])
        coefficient_rows = []
        for class_i, label in enumerate(classes):
            for rank, local_i in enumerate(np.argsort(coef[class_i])[-TOP_N:][::-1], 1):
                coefficient_rows.append({"category": label, "rank": rank, "ngram": selected_names[local_i],
                                         "coefficient": coef[class_i, local_i]})
        coefficients = pd.DataFrame(coefficient_rows)
        display(coefficients.pivot(index="rank", columns="category", values="ngram").head(15))

        n_classes = len(classes)
        fig, axes = plt.subplots(math.ceil(n_classes / 3), 3, figsize=(17, 4.5 * math.ceil(n_classes / 3)), squeeze=False)
        for ax, (label, part) in zip(axes.flat, coefficients.groupby("category")):
            part = part.head(12).sort_values("coefficient")
            ax.barh(part["ngram"], part["coefficient"], color="#0072B2")
            ax.set_title(str(label)); ax.set_xlabel("Linear SVM coefficient")
        for ax in axes.flat[n_classes:]: ax.axis("off")
        fig.suptitle("Top feature đóng góp dương theo category", y=1.01, fontsize=14, fontweight="bold")
        save_show("18_top_model_coefficients", fig)
        coefficients.to_csv(OUTPUT_DIR / "tables" / "top_model_coefficients.csv", index=False, encoding="utf-8-sig")
        """
    ),
    markdown("## 19. Tổng hợp phát hiện tự động và khuyến nghị"),
    code(
        r"""
        strongest_numeric = feature_tests.iloc[0]
        weakest_class = per_class["f1-score"].idxmin()
        strongest_class = per_class["f1-score"].idxmax()
        summary_lines = [
            f"- Dataset có **{len(df):,} bài**, **{df['category'].nunique()} category**; imbalance ratio max/min = **{imbalance_ratio:.2f}**.",
            f"- Missing title = **{df['title_raw'].str.strip().eq('').mean():.2%}**; missing body = **{df['body_raw'].str.strip().eq('').mean():.2%}**.",
            f"- Có **{len(duplicate_groups):,} nhóm exact duplicate**, trong đó **{len(conflict_groups):,} nhóm xung đột nhãn**.",
            f"- Feature mô tả có effect size lớn nhất với category: **{strongest_numeric['feature']}** (epsilon²={strongest_numeric['epsilon_squared']:.4f}).",
            f"- Field được chọn trên validation: **{selected_field}**; số n-gram được chọn: **{best_k:,}**.",
            f"- Test Macro-F1 = **{final_metrics['macro_f1']:.4f}**, balanced accuracy = **{final_metrics['balanced_accuracy']:.4f}**, MCC = **{final_metrics['mcc']:.4f}**.",
            f"- Category tốt nhất theo F1: **{strongest_class}** ({per_class.loc[strongest_class, 'f1-score']:.4f}); yếu nhất: **{weakest_class}** ({per_class.loc[weakest_class, 'f1-score']:.4f}).",
            "- Top coefficient/chi-square chỉ là tín hiệu tương quan. Marker có vẻ là boilerplate phải được người đọc tiếng Nhật review trước khi xóa hay gọi là shortcut.",
            "- Không dùng URL, source_file, date hay feature thống kê vào classifier chính vì chúng dễ mã hóa nguồn/nhãn và làm kết quả lạc quan giả.",
        ]
        display(Markdown("\n".join(summary_lines)))

        summary_payload = {
            "demo_mode": DEMO_MODE, "dataset_manifest": manifest,
            "rows": len(df), "classes": labels, "imbalance_ratio": float(imbalance_ratio),
            "duplicates": duplicate_summary.set_index("metric")["value"].to_dict(),
            "selected_field": selected_field, "selected_features": best_k,
            "test_metrics": final_metrics,
            "bootstrap_ci": ci.to_dict(orient="index"),
            "limitations": [
                "Association is not causation", "Test estimates depend on this dataset copy and split",
                "Near-duplicate detection beyond exact matches requires manual threshold validation",
                "Human Japanese review is required before removing editorial markers",
            ],
        }
        with (OUTPUT_DIR / "analysis_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, ensure_ascii=False, indent=2, default=str)
        (OUTPUT_DIR / "analysis_summary.md").write_text(
            "# Tóm tắt EDA\n\n" + "\n".join(summary_lines) + "\n", encoding="utf-8"
        )
        """
    ),
    markdown("## 20. Kiểm kê artifact đã xuất"),
    code(
        r"""
        artifacts = []
        for path in sorted(OUTPUT_DIR.rglob("*")):
            if path.is_file():
                artifacts.append({"file": str(path.relative_to(OUTPUT_DIR)), "size_kb": path.stat().st_size / 1024})
        artifact_table = pd.DataFrame(artifacts)
        display(artifact_table.round({"size_kb": 1}))
        print(f"Tổng cộng: {len(artifact_table)} artifact trong {OUTPUT_DIR}")
        """
    ),
    markdown(
        """
        ## Checklist diễn giải trước khi viết báo cáo

        - Xác minh `manifest.sha256`, số dòng/lớp và schema đúng bản dataset cần nghiên cứu.
        - Đảm bảo `DEMO_MODE=False`; không dùng smoke-test/demo metrics.
        - Review missing, encoding replacement character, HTML, URL và cross-label duplicates.
        - Chỉ báo cáo test metric sau khi field và số feature đã được chọn trên validation.
        - Báo cáo cả Macro-F1, balanced accuracy, MCC, per-class F1 và bootstrap CI; không chỉ accuracy.
        - Kiểm tra confusion pairs và lỗi có decision margin cao (mô hình sai nhưng tự tin).
        - Nhờ người biết tiếng Nhật review top n-gram/coefficient trước khi kết luận shortcut/boilerplate.
        - Nếu thử thêm mô hình/hyperparameter, không tiếp tục nhìn test; tạo test cuối mới hoặc nested CV.
        - Ghi rõ giới hạn: character n-gram thiếu phân tích hình thái; association không phải causation; corpus có thể bị domain/time shift.
        """
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {DESTINATION} with {len(cells)} cells")
