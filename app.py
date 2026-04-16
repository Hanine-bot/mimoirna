import html
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from calculator_agent import CalculatorAgent
from orchestrator import (
    build_mode_compatibility_error,
    ensure_study_keys,
    extract_effect_sizes,
    filter_effect_sizes,
    inspect_dataset_schema,
    load_full_effect_size_dataset,
    load_text_records,
    preview_effect_size_dataset,
    screen_records,
    select_screened_studies,
)
from plotting_agent import PlottingAgent

BASE_OUTPUT = Path("outputs")
PREVIEW_ROWS = 100
PREVIEW_LIMIT = 20
STEP_PROGRESS = {
    "STEP 1": 12,
    "STEP 2": 34,
    "STEP 3": 58,
    "STEP 4": 82,
    "STEP 5": 94,
}
EFFECT_TYPE_OPTIONS = ["Any", "HR", "RR", "OR", "IRR", "MD", "WMD", "SMD"]


def _save_upload(uploaded, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(uploaded.getbuffer())
    return target


def _split_terms(value: str):
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def _score_tier(value):
    try:
        score = float(value)
    except Exception:
        return "unknown"
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def _chip(value, label=None):
    tier = _score_tier(value)
    try:
        text = label or f"{float(value):.2f}"
    except Exception:
        text = label or "--"
    return f'<span class="score-chip score-{tier}">{text}</span>'


def _safe_read(path: str, nrows: int = PREVIEW_ROWS):
    if not path:
        return None

    file_path = Path(path)
    if not file_path.exists():
        return None

    try:
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(file_path, nrows=nrows)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(file_path, nrows=nrows)
        if suffix == ".json":
            return pd.read_json(file_path).head(nrows)
        if suffix == ".jsonl":
            return pd.read_json(file_path, lines=True, nrows=nrows)
        if suffix == ".parquet":
            return pd.read_parquet(file_path).head(nrows)
    except Exception:
        return None
    return None


def _cache_token(path: str) -> int:
    file_path = Path(path)
    if not file_path.exists():
        return 0
    return int(file_path.stat().st_mtime_ns)


def _path_signature(path: str) -> dict:
    if not path:
        return {"path": "", "exists": False}

    target = Path(path)
    if not target.exists():
        return {"path": str(target), "exists": False}

    if target.is_file():
        stat = target.stat()
        return {
            "path": str(target.resolve()),
            "exists": True,
            "kind": "file",
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

    files = [file_path for file_path in target.rglob("*") if file_path.is_file()]
    latest_mtime = max((file_path.stat().st_mtime_ns for file_path in files), default=target.stat().st_mtime_ns)
    total_size = sum(file_path.stat().st_size for file_path in files)
    return {
        "path": str(target.resolve()),
        "exists": True,
        "kind": "dir",
        "file_count": len(files),
        "total_size": total_size,
        "latest_mtime_ns": latest_mtime,
    }


def _cache_key(dataset_path: str, column_map_path: str, analysis_mode: str, topic_terms: list, pico_payload: dict):
    payload = {
        "dataset": _path_signature(dataset_path),
        "column_map": _path_signature(column_map_path),
        "analysis_mode": analysis_mode,
        "topic_terms": topic_terms or [],
        "pico_payload": pico_payload or {},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


@st.cache_data(show_spinner=False)
def _load_effect_preview(dataset_path: str, cache_token: int, effect_type: str = ""):
    del cache_token
    return preview_effect_size_dataset(dataset_path, max_preview=PREVIEW_LIMIT, effect_type=effect_type or None)


@st.cache_data(show_spinner=False)
def _load_dataset_preview(dataset_path: str, cache_token: int):
    del cache_token
    return _safe_read(dataset_path, nrows=PREVIEW_LIMIT)


def ensure_display_columns(df: pd.DataFrame):
    if df is None or df.empty:
        return df

    df = df.copy()

    # Create/fix Title
    if "Title" not in df.columns:
        if "title" in df.columns:
            df["Title"] = df["title"]
        elif "pmid" in df.columns:
            df["Title"] = "PMID: " + df["pmid"].astype(str)
        elif "Study_ID" in df.columns:
            df["Title"] = "Study_ID: " + df["Study_ID"].astype(str)
        elif "study_id" in df.columns:
            df["Title"] = "Study_ID: " + df["study_id"].astype(str)
        else:
            df["Title"] = [f"Study {i+1}" for i in range(len(df))]

    df["Title"] = df["Title"].astype(str)
    df["Title"] = df["Title"].replace(["None", "nan", "NaN", ""], pd.NA)

    if "pmid" in df.columns:
        df["Title"] = df["Title"].fillna("PMID: " + df["pmid"].astype(str))
    elif "Study_ID" in df.columns:
        df["Title"] = df["Title"].fillna("Study_ID: " + df["Study_ID"].astype(str))
    elif "study_id" in df.columns:
        df["Title"] = df["Title"].fillna("Study_ID: " + df["study_id"].astype(str))
    else:
        df["Title"] = df["Title"].fillna(pd.Series([f"Study {i+1}" for i in range(len(df))], index=df.index))

    if "study_rank" not in df.columns:
        df["study_rank"] = range(1, len(df) + 1)

    return df


def color_confidence_row(row):
    score = row.get("confidence_score", None)

    if score is None or pd.isna(score):
        return [""] * len(row)

    try:
        score = float(score)
    except Exception:
        return [""] * len(row)

    if score >= 0.75:
        color = "background-color: rgba(76, 175, 80, 0.18);"
    elif score >= 0.45:
        color = "background-color: rgba(255, 193, 7, 0.18);"
    else:
        color = "background-color: rgba(244, 67, 54, 0.18);"

    return [color] * len(row)


def _format_metric(value, digits: int = 3):
    try:
        number = float(value)
    except Exception:
        return "--"
    if abs(number) >= 1000:
        return f"{number:,.0f}"
    if abs(number) >= 100:
        return f"{number:,.1f}"
    return f"{number:.{digits}f}"


def _confidence_label(value):
    tier = _score_tier(value)
    return {
        "high": "High confidence",
        "medium": "Medium confidence",
        "low": "Low confidence",
    }.get(tier, "Unscored")


def _badge_html(value, prefix: str = ""):
    tier = _score_tier(value)
    numeric = _format_metric(value, digits=2)
    text = f"{prefix}{numeric}".strip()
    return f'<span class="score-chip score-{tier}">{html.escape(text)}</span>'


def _render_log_entries(entries, empty_message: str):
    if not entries:
        st.caption(empty_message)
        return
    content = "".join(f'<div class="log-item">{html.escape(str(entry))}</div>' for entry in entries)
    st.markdown(f'<div class="log-list">{content}</div>', unsafe_allow_html=True)


def _render_summary_metrics(summary: dict):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Input", summary.get("input_records", 0))
    c2.metric("After cleaning", summary.get("after_basic_cleaning", 0))
    c3.metric("Included", summary.get("included", 0))
    c4.metric("Uncertain", summary.get("uncertain", 0))
    c5.metric("Excluded", summary.get("excluded", 0))


def _render_stage_metrics(stage_counts: dict):
    if not stage_counts:
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected for extraction", stage_counts.get("selected", 0))
    c2.metric("Extracted effect sizes", stage_counts.get("extracted", 0))
    c3.metric("Pooled in meta", stage_counts.get("pooled", 0))


def _render_ranking_table(df: pd.DataFrame):
    if df is None or df.empty:
        st.info("No ranked studies are available to display.")
        return

    display = ensure_display_columns(df)
    rows = []
    for _, row in display.iterrows():
        tier = _score_tier(row.get("confidence_score"))
        decision = str(row.get("decision", "--")).strip() or "--"
        reason = str(row.get("reason", "--")).strip() or "--"
        rows.append(
            "<tr>"
            f"<td class='rank-cell rank-{tier}'>{html.escape(str(row.get('study_rank', '--')))}</td>"
            f"<td><div class='rank-title'>{html.escape(str(row.get('Title', '--')))}</div>"
            f"<div class='rank-subtle'>{html.escape(str(row.get('Study_ID', '--')))}</div></td>"
            f"<td>{_badge_html(row.get('confidence_score'), 'Confidence ')}</td>"
            f"<td>{_badge_html(row.get('pico_score'), 'Match ')}</td>"
            f"<td>{html.escape(decision.title())}</td>"
            f"<td>{html.escape(reason)}</td>"
            "</tr>"
        )

    st.markdown(
        """
        <div class="rank-table-wrap">
          <table class="rank-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Study</th>
                <th>Confidence</th>
                <th>Match</th>
                <th>Decision</th>
                <th>Reason</th>
              </tr>
            </thead>
            <tbody>
        """
        + "".join(rows)
        + """
            </tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_meta_summary(meta: dict):
    if not meta:
        st.info("No meta-analysis summary is available.")
        return

    ci_text = f"{_format_metric(meta.get('low'))} to {_format_metric(meta.get('high'))}"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Studies pooled", meta.get("k", 0))
    c2.metric("Pooled effect", _format_metric(meta.get("pooled_effect")))
    c3.metric("95% CI", ci_text)
    c4.metric("Model", meta.get("model", "--"))

    details = pd.DataFrame(
        [
            {"Metric": "Effect type", "Value": meta.get("effect_type", "--")},
            {"Metric": "Heterogeneity (I²)", "Value": f"{_format_metric(meta.get('i2'), 1)}%"},
            {"Metric": "Tau²", "Value": _format_metric(meta.get("tau2"), 3)},
            {"Metric": "Q statistic", "Value": _format_metric(meta.get("q_stat"), 3)},
            {"Metric": "Heterogeneity p-value", "Value": _format_metric(meta.get("heterogeneity_p_value"), 4)},
            {"Metric": "Overall p-value", "Value": _format_metric(meta.get("p_value"), 4)},
            {"Metric": "Mixed metric exclusions", "Value": meta.get("mixed_type_excluded", 0)},
            {"Metric": "Excluded during pooling", "Value": meta.get("excluded", 0)},
        ]
    )
    st.dataframe(details, hide_index=True, use_container_width=True)


def _build_error_result(output_dir: Path, stage: str, message: str, screening_summary=None, tips=None, stage_counts=None, screening_results_path=None, selected_for_meta=None, stats_path=None):
    return {
        "ok": False,
        "stage": stage,
        "message": message,
        "output_dir": str(output_dir),
        "screening_summary": screening_summary,
        "tips": tips or [],
        "stage_counts": stage_counts or {},
        "screening_results_path": screening_results_path,
        "selected_for_meta": selected_for_meta,
        "stats_path": stats_path,
    }


def _finalize_analysis(output_dir: Path, screening_df: pd.DataFrame, selected_df: pd.DataFrame, stats_df: pd.DataFrame, screening_summary: dict, model: str, logger, memory_note: str = ""):
    output_dir.mkdir(parents=True, exist_ok=True)

    screening_results_path = None
    if screening_df is not None and not screening_df.empty:
        screening_df = ensure_study_keys(screening_df)
        screening_results_path = output_dir / "screening_results.csv"
        screening_df.to_csv(screening_results_path, index=False)

    selected_df = ensure_study_keys(selected_df)
    stats_df = ensure_study_keys(stats_df)
    selected_path = output_dir / "selected_for_meta.csv"
    stats_path = output_dir / "extracted_statistics.csv"
    selected_df.to_csv(selected_path, index=False)
    stats_df.to_csv(stats_path, index=False)
    (output_dir / "screening_summary.json").write_text(json.dumps(screening_summary, indent=2), encoding="utf-8")

    stage_counts = {
        "selected": int(len(selected_df)),
        "extracted": int(len(stats_df)),
        "pooled": 0,
    }

    if stats_df.empty:
        return _build_error_result(
            output_dir=output_dir,
            stage="extract",
            message="No studies with usable effect sizes are available for meta-analysis.",
            screening_summary=screening_summary,
            tips=[
                "Some selected studies may not report an effect size with a confidence interval.",
                "Try a larger study limit or broader screening criteria.",
                "Use abstracts that report HR/RR/OR/MD/SMD with 95% CI.",
            ],
            stage_counts=stage_counts,
            screening_results_path=str(screening_results_path) if screening_results_path else None,
            selected_for_meta=str(selected_path),
            stats_path=str(stats_path),
        )

    logger("STEP 4: Meta-analysis")
    meta = CalculatorAgent().run(stats_df, model=model)
    if meta is None:
        return _build_error_result(
            output_dir=output_dir,
            stage="meta",
            message="Meta-analysis could not be computed.",
            screening_summary=screening_summary,
            stage_counts=stage_counts,
            screening_results_path=str(screening_results_path) if screening_results_path else None,
            selected_for_meta=str(selected_path),
            stats_path=str(stats_path),
        )

    meta_df = ensure_study_keys(meta["df"])
    stage_counts["pooled"] = int(len(meta_df))
    meta_df.to_csv(output_dir / "meta_analysis_dataset.csv", index=False)
    meta_serializable = {key: value for key, value in meta.items() if key != "df"}
    (output_dir / "meta_result.json").write_text(json.dumps(meta_serializable, indent=2), encoding="utf-8")

    logger("STEP 5: Plotting")
    plotter = PlottingAgent()
    forest_path = output_dir / "forest_plot.png"
    funnel_path = output_dir / "funnel_plot.png"
    plotter.render_forest(meta_df, meta, save_path=forest_path)
    plotter.render_funnel(meta_df, meta, save_path=funnel_path)

    return {
        "ok": True,
        "output_dir": str(output_dir),
        "screening_summary": screening_summary,
        "screening_results_path": str(screening_results_path) if screening_results_path else None,
        "selected_for_meta": str(selected_path),
        "stats_path": str(stats_path),
        "meta": meta_serializable,
        "forest_plot": str(forest_path),
        "funnel_plot": str(funnel_path),
        "stage_counts": stage_counts,
        "memory_note": memory_note,
    }


st.set_page_config(page_title="Meta-Analysis Studio", layout="wide")
st.markdown(
    """
<style>
:root {
    --ink: #122033;
    --muted: #5f6b7a;
    --line: rgba(18, 32, 51, 0.12);
    --paper: #f5f2ea;
    --card: rgba(255, 255, 255, 0.88);
    --hero-a: #11335d;
    --hero-b: #0c7c86;
}
.stApp {
    background:
        radial-gradient(circle at top left, rgba(17, 51, 93, 0.12), transparent 26%),
        radial-gradient(circle at top right, rgba(12, 124, 134, 0.10), transparent 22%),
        linear-gradient(180deg, #fbfaf6 0%, var(--paper) 100%);
}
.hero {
    background: linear-gradient(125deg, var(--hero-a), var(--hero-b));
    padding: 28px 30px;
    border-radius: 22px;
    color: white;
    margin-bottom: 18px;
    box-shadow: 0 18px 42px rgba(17, 51, 93, 0.20);
}
.hero h1 {
    margin: 0 0 8px 0;
    font-size: 2.1rem;
    letter-spacing: -0.03em;
}
.hero p {
    margin: 0;
    color: rgba(255, 255, 255, 0.86);
    max-width: 900px;
    font-size: 1rem;
}
.score-chip {
    display: inline-block;
    padding: 6px 10px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 13px;
    border: 1px solid transparent;
    margin-right: 6px;
}
.score-high {
    background: #dcfce7;
    color: #166534;
    border-color: #86efac;
}
.score-medium {
    background: #fef3c7;
    color: #92400e;
    border-color: #fcd34d;
}
.score-low {
    background: #fee2e2;
    color: #991b1b;
    border-color: #fca5a5;
}
.score-unknown {
    background: #e5e7eb;
    color: #374151;
    border-color: #cbd5e1;
}
.study-card {
    background: rgba(255, 255, 255, 0.90);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 16px 18px;
    box-shadow: 0 10px 20px rgba(18, 32, 51, 0.05);
}
.study-title {
    font-weight: 700;
    font-size: 17px;
    color: var(--ink);
    margin-bottom: 10px;
}
.study-meta {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 12px;
}
.legend-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin: 8px 0 12px 0;
}
.log-list {
    display: grid;
    gap: 8px;
    margin-top: 10px;
}
.log-item {
    background: rgba(17, 51, 93, 0.06);
    border-left: 4px solid #0c7c86;
    border-radius: 12px;
    padding: 10px 12px;
    color: var(--ink);
    font-size: 0.95rem;
}
.rank-table-wrap {
    overflow-x: auto;
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid var(--line);
    border-radius: 18px;
}
.rank-table {
    width: 100%;
    border-collapse: collapse;
}
.rank-table th,
.rank-table td {
    padding: 12px 14px;
    border-bottom: 1px solid var(--line);
    text-align: left;
    vertical-align: top;
}
.rank-table th {
    color: var(--muted);
    font-size: 0.84rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.rank-title {
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 4px;
}
.rank-subtle {
    color: var(--muted);
    font-size: 0.86rem;
}
.rank-cell {
    font-weight: 700;
    width: 72px;
}
.rank-high {
    background: rgba(76, 175, 80, 0.14);
}
.rank-medium {
    background: rgba(255, 193, 7, 0.16);
}
.rank-low {
    background: rgba(244, 67, 54, 0.14);
}
.rank-unknown {
    background: rgba(148, 163, 184, 0.16);
}
</style>
""",
    unsafe_allow_html=True,
)
st.markdown(
    """
<div class="hero">
  <h1>Meta-Analysis Studio</h1>
  <p>Run direct effect-size meta-analysis or screen titles and abstracts with topic keywords or manual PICO from one English-only interface with live progress updates.</p>
</div>
""",
    unsafe_allow_html=True,
)

st.session_state.setdefault("result", None)
st.session_state.setdefault("logs", [])
st.session_state.setdefault("pipeline_cache", {})

with st.sidebar:
    st.header("Dataset")
    source = st.radio("Source", ["Upload file", "Local path"], index=0)
    dataset_file = None
    dataset_path = ""
    column_map_file = None
    column_map_path = ""

    if source == "Upload file":
        dataset_file = st.file_uploader("Dataset file", type=["csv", "xlsx", "xls", "json", "jsonl", "parquet"])
        column_map_file = st.file_uploader("Optional column map", type=["json"])
    else:
        dataset_path = st.text_input("Dataset path")
        column_map_path = st.text_input("Optional column map path")

    st.header("Analysis Mode")
    analysis_mode = st.radio("Mode", ["Direct effect sizes", "Titles and abstracts"], index=0)

    pico_payload = None
    topic_terms = []
    decision_filter = "include+uncertain"

    if analysis_mode == "Titles and abstracts":
        screen_mode = st.radio("Screening method", ["Topic keywords", "Manual PICO"], index=0)
        if screen_mode == "Topic keywords":
            topic_terms = _split_terms(st.text_area("Topic keywords", value="heart failure, liver function"))
        else:
            population = st.text_input("Population", value="heart failure, adult")
            intervention = st.text_input("Intervention", value="treatment, therapy")
            comparison = st.text_input("Comparison", value="")
            outcome = st.text_input("Outcome", value="liver function, LFT, survival")
            pico_payload = {
                "target_pico": {
                    "population": _split_terms(population),
                    "intervention": _split_terms(intervention),
                    "comparison": _split_terms(comparison),
                    "outcome": _split_terms(outcome),
                },
                "weights": {"population": 0.4, "intervention": 0.25, "comparison": 0.0, "outcome": 0.35},
                "include_threshold": 0.30,
                "uncertain_threshold": 0.15,
            }
        decision_filter = st.selectbox("Studies passed to meta-analysis", ["include+uncertain", "include"], index=0)
    else:
        st.caption("Direct mode skips text screening and uses effect sizes and confidence intervals from the dataset.")

    st.header("Run Settings")
    effect_type_choice = st.selectbox("Effect type filter", EFFECT_TYPE_OPTIONS, index=0)
    effect_type = None if effect_type_choice == "Any" else effect_type_choice
    model = st.selectbox("Meta-analysis model", ["auto", "fixed", "random"], index=0)
    max_studies = st.number_input("Maximum studies", min_value=10, max_value=2000, value=100, step=10)
    run_button = st.button("Run Analysis", type="primary", use_container_width=True)
    st.caption("Live pipeline logs stream in the main panel and are also printed to the terminal.")

if source == "Upload file" and dataset_file:
    upload_dir = BASE_OUTPUT / "uploads"
    dataset_path = str(_save_upload(dataset_file, upload_dir / dataset_file.name))
    if column_map_file:
        column_map_path = str(_save_upload(column_map_file, upload_dir / column_map_file.name))

if dataset_path:
    st.subheader("Dataset Preview")
    st.write(f"Current dataset: {Path(dataset_path).name}")
    cache_token = _cache_token(dataset_path)

    if analysis_mode == "Direct effect sizes":
        try:
            preview = _load_effect_preview(dataset_path, cache_token, effect_type or "")
            schema = inspect_dataset_schema(dataset_path)
            c1, c2 = st.columns(2)
            c1.metric("Usable rows", preview["usable_rows"])
            c2.metric("Preview rows", len(preview["preview"]))
            if not preview["preview"].empty:
                st.dataframe(preview["preview"], use_container_width=True)
            elif not schema.get("effect_size_compatible"):
                missing = ", ".join(schema.get("missing_effect_columns") or [])
                columns = ", ".join(schema.get("sample_columns") or [])
                st.warning(
                    "This dataset is not empty, but it is not compatible with Direct effect sizes mode. "
                    f"Missing columns: {missing}. Detected columns: {columns or 'none'}"
                )
            else:
                st.info("No valid effect-size rows were found in the current dataset.")
        except Exception as exc:
            st.warning(f"Preview could not be generated: {exc}")
    else:
        try:
            preview_df = _load_dataset_preview(dataset_path, cache_token)
            schema = inspect_dataset_schema(dataset_path)
            if preview_df is not None and not preview_df.empty:
                st.dataframe(preview_df, use_container_width=True)
            if not schema.get("text_compatible"):
                columns = ", ".join(schema.get("sample_columns") or [])
                st.warning(
                    "This dataset is not empty, but it does not contain recognizable Title or Abstract columns for screening. "
                    f"Detected columns: {columns or 'none'}"
                )
            elif preview_df is None or preview_df.empty:
                st.info("No preview rows are available for this dataset.")
        except Exception as exc:
            st.warning(f"Preview could not be generated: {exc}")

if run_button:
    if not dataset_path:
        st.error("Choose a dataset before running the analysis.")
    else:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = BASE_OUTPUT / f"run_{run_id}"
        logs = []
        progress_value = [4]

        status_box = st.status("Starting analysis...", expanded=True)
        with status_box:
            step_placeholder = st.empty()
            progress_bar = st.progress(progress_value[0])
            log_placeholder = st.empty()

            def _render_logs():
                with log_placeholder.container():
                    _render_log_entries(logs[-14:], "Pipeline updates will appear here while the job is running.")

            def _set_progress(percent: int, message: str):
                progress_value[0] = max(progress_value[0], percent)
                progress_bar.progress(progress_value[0])
                step_placeholder.caption(message)

            def _logger(message: str):
                entry = str(message)
                logs.append(entry)
                print(entry, flush=True)
                mapped_progress = next((value for prefix, value in STEP_PROGRESS.items() if entry.startswith(prefix)), None)
                if mapped_progress is None:
                    mapped_progress = min(progress_value[0] + 3, 97)
                _set_progress(mapped_progress, entry)
                status_box.update(label=entry, state="running", expanded=True)
                _render_logs()

            _render_logs()
            pico_file_path = None

            if pico_payload:
                output_dir.mkdir(parents=True, exist_ok=True)
                pico_file_path = output_dir / "pico_config.json"
                pico_file_path.write_text(json.dumps(pico_payload, indent=2), encoding="utf-8")
            pipeline_cache = st.session_state.get("pipeline_cache", {})
            cache_key = _cache_key(
                dataset_path=dataset_path,
                column_map_path=column_map_path,
                analysis_mode=analysis_mode,
                topic_terms=topic_terms if analysis_mode == "Titles and abstracts" else [],
                pico_payload=pico_payload if analysis_mode == "Titles and abstracts" else {},
            )
            cache_entry = pipeline_cache.get(cache_key)
            memory_messages = []

            if analysis_mode == "Direct effect sizes":
                if cache_entry is None:
                    _logger("STEP 1: Load effect-size dataset")
                    schema_error = build_mode_compatibility_error(dataset_path, effect_size_dataset=True)
                    if schema_error:
                        result = _build_error_result(
                            output_dir=output_dir,
                            stage=schema_error.get("stage", "load"),
                            message=schema_error.get("message", "Dataset is incompatible with Direct effect sizes mode."),
                            tips=schema_error.get("tips", []),
                        )
                    else:
                        direct_df = load_full_effect_size_dataset(dataset_path)
                        if direct_df is None or direct_df.empty:
                            result = _build_error_result(
                                output_dir=output_dir,
                                stage="load",
                                message="Effect-size dataset has no usable rows after numeric cleaning. Make sure some rows have dispo>0 and valid es/lci/hci/orhrrr values.",
                            )
                        else:
                            cache_entry = {"mode": "direct", "direct_df": direct_df}
                            pipeline_cache[cache_key] = cache_entry
                            st.session_state["pipeline_cache"] = pipeline_cache
                            memory_messages.append("Built a reusable cache of all valid effect-size rows for this dataset.")
                else:
                    _logger("STEP 1: Reusing cached effect-size dataset")
                    memory_messages.append("Reused cached effect-size rows, so changing the study limit does not reload the dataset.")

                if cache_entry is not None:
                    direct_df = ensure_study_keys(cache_entry.get("direct_df", pd.DataFrame()))
                    working_df = direct_df.copy()
                    if effect_type:
                        _logger(f"STEP 2: Filtering loaded effects to {effect_type}")
                        working_df = filter_effect_sizes(working_df, effect_type)
                    else:
                        _logger("STEP 2: Using all loaded effect types")

                    if working_df.empty:
                        suffix = f" for effect type {effect_type}" if effect_type else ""
                        result = _build_error_result(
                            output_dir=output_dir,
                            stage="load",
                            message=f"Effect-size dataset has no usable rows{suffix} after filtering.",
                        )
                    else:
                        selected_df = working_df.head(int(max_studies)).copy()
                        screening_summary = {
                            "input_records": int(len(direct_df)),
                            "after_basic_cleaning": int(len(working_df)),
                            "included": int(len(selected_df)),
                            "uncertain": 0,
                            "excluded": int(max(len(working_df) - len(selected_df), 0)),
                        }
                        result = _finalize_analysis(
                            output_dir=output_dir,
                            screening_df=working_df,
                            selected_df=selected_df,
                            stats_df=selected_df.copy(),
                            screening_summary=screening_summary,
                            model=model,
                            logger=_logger,
                            memory_note=" ".join(memory_messages),
                        )
            else:
                if cache_entry is None:
                    _logger("STEP 1: Load abstract dataset")
                    schema_error = build_mode_compatibility_error(dataset_path, effect_size_dataset=False)
                    if schema_error:
                        result = _build_error_result(
                            output_dir=output_dir,
                            stage=schema_error.get("stage", "load"),
                            message=schema_error.get("message", "Dataset is incompatible with screening mode."),
                            tips=schema_error.get("tips", []),
                        )
                    else:
                        records = load_text_records(
                            dataset_path=dataset_path,
                            column_map_path=column_map_path or None,
                            topic_terms=topic_terms if topic_terms else None,
                        )
                        screened = screen_records(
                            records=records,
                            pico_path=str(pico_file_path) if pico_file_path else None,
                            topic_terms=topic_terms if topic_terms else None,
                            logger=_logger,
                        )
                        if not screened.get("ok"):
                            result = _build_error_result(
                                output_dir=output_dir,
                                stage=screened.get("stage", "load"),
                                message=screened.get("message", "Screening failed."),
                                tips=screened.get("tips", []),
                            )
                        else:
                            cache_entry = {
                                "mode": "text",
                                "screening_df": ensure_study_keys(screened["full_df"]),
                                "screening_summary": screened["screening_summary"],
                                "extracted_df": pd.DataFrame(),
                            }
                            pipeline_cache[cache_key] = cache_entry
                            st.session_state["pipeline_cache"] = pipeline_cache
                            memory_messages.append("Built a reusable screening cache for this dataset and screening setup.")
                else:
                    _logger("STEP 1: Reusing cached abstract dataset")
                    _logger("STEP 2: Reusing cached screening results")
                    memory_messages.append("Reused cached screening results, so changing the study limit does not re-rank the dataset from scratch.")

                if cache_entry is not None:
                    screening_df = ensure_study_keys(cache_entry.get("screening_df", pd.DataFrame()))
                    screening_summary = cache_entry.get("screening_summary", {})
                    selected_df = select_screened_studies(
                        full_df=screening_df,
                        decision_filter=decision_filter,
                        max_studies=max_studies,
                        logger=_logger,
                    )

                    if selected_df.empty:
                        result = _build_error_result(
                            output_dir=output_dir,
                            stage="filter",
                            message="No studies passed screening for the current filter.",
                            screening_summary=screening_summary,
                            tips=[
                                "Try simpler topic keywords.",
                                "For PICO, leave Comparison empty first.",
                                "Use Population and Outcome terms that match your dataset.",
                            ],
                            stage_counts={"selected": 0, "extracted": 0, "pooled": 0},
                            screening_results_path=str(output_dir / "screening_results.csv"),
                        )
                    else:
                        extracted_cache = ensure_study_keys(cache_entry.get("extracted_df", pd.DataFrame()))
                        cached_keys = set(extracted_cache["study_key"]) if not extracted_cache.empty and "study_key" in extracted_cache.columns else set()
                        missing_df = selected_df[~selected_df["study_key"].isin(cached_keys)].copy()

                        if missing_df.empty:
                            _logger("STEP 3: Reusing cached effect sizes for current study set")
                            memory_messages.append("Reused cached effect-size extraction for the current study set.")
                        else:
                            if extracted_cache.empty:
                                _logger("STEP 3: Effect size extraction")
                            else:
                                _logger(f"STEP 3: Extracting effect sizes for {len(missing_df)} newly requested studies")
                            new_stats = extract_effect_sizes(missing_df, logger=_logger)
                            if extracted_cache.empty:
                                extracted_cache = new_stats
                            elif not new_stats.empty:
                                extracted_cache = pd.concat([extracted_cache, new_stats], ignore_index=True, sort=False)
                                extracted_cache = extracted_cache.drop_duplicates(subset=["study_key"], keep="first")
                            cache_entry["extracted_df"] = ensure_study_keys(extracted_cache)
                            pipeline_cache[cache_key] = cache_entry
                            st.session_state["pipeline_cache"] = pipeline_cache
                            memory_messages.append("Extended the cached effect-size extraction with the newly requested studies.")

                        extracted_cache = ensure_study_keys(cache_entry.get("extracted_df", pd.DataFrame()))
                        if extracted_cache is None or extracted_cache.empty:
                            stats_df = pd.DataFrame()
                        else:
                            stats_df = extracted_cache[extracted_cache["study_key"].isin(set(selected_df["study_key"]))].copy()

                        if effect_type and not stats_df.empty:
                            _logger(f"Filtering extracted effects to {effect_type}")
                            stats_df = filter_effect_sizes(stats_df, effect_type)

                        result = _finalize_analysis(
                            output_dir=output_dir,
                            screening_df=screening_df,
                            selected_df=selected_df,
                            stats_df=stats_df,
                            screening_summary=screening_summary,
                            model=model,
                            logger=_logger,
                            memory_note=" ".join(memory_messages),
                        )

            if result.get("ok"):
                _set_progress(100, "Analysis completed successfully.")
                status_box.update(label="Analysis completed successfully.", state="complete", expanded=False)
            else:
                _set_progress(100, result.get("message", "Analysis stopped with an error."))
                status_box.update(label=result.get("message", "Analysis stopped with an error."), state="error", expanded=True)

        st.session_state["result"] = result
        st.session_state["logs"] = logs

result = st.session_state.get("result")
logs = st.session_state.get("logs", [])

if result:
    if not result.get("ok"):
        st.error(result.get("message", "An unexpected error occurred."))
        if result.get("screening_summary"):
            _render_summary_metrics(result["screening_summary"])
        if result.get("stage_counts"):
            _render_stage_metrics(result["stage_counts"])
        for tip in result.get("tips", []):
            st.info(tip)
    else:
        st.success("Analysis completed successfully.")
        if result.get("memory_note"):
            st.info(result["memory_note"])

        summary = result.get("screening_summary") or {}
        _render_summary_metrics(summary)
        _render_stage_metrics(result.get("stage_counts") or {})

        tabs = st.tabs(["Ranking", "Study rationale", "Extraction", "Meta-analysis", "Files"])

        with tabs[0]:
            st.markdown(
                '<div class="legend-row">'
                + _chip(0.9, "High confidence")
                + _chip(0.55, "Medium confidence")
                + _chip(0.2, "Low confidence")
                + "</div>",
                unsafe_allow_html=True,
            )
            ranking_df = _safe_read(result.get("screening_results_path") or result.get("selected_for_meta"))
            _render_ranking_table(ranking_df)

        with tabs[1]:
            ranking_df = _safe_read(result.get("screening_results_path") or result.get("selected_for_meta"))
            if ranking_df is not None and not ranking_df.empty:
                ranking_df = ensure_display_columns(ranking_df)

                selected_index = st.selectbox(
                    "Choose a study",
                    ranking_df.index,
                    format_func=lambda idx: (
                        f"#{int(ranking_df.loc[idx, 'study_rank']) if 'study_rank' in ranking_df.columns else idx + 1} - "
                        f"{str(ranking_df.loc[idx, 'Title'])[:80]}"
                    ),
                )

                record = ranking_df.loc[selected_index]
                st.markdown(
                    f'<div class="study-card">'
                    f'<div class="study-title">{html.escape(str(record.get("Title", "")))}</div>'
                    f'<div class="study-meta">{_badge_html(record.get("confidence_score"), "Confidence ")} '
                    f'{_badge_html(record.get("pico_score"), "Match ")} '
                    f'<span>{html.escape(str(record.get("decision", "")).title())}</span></div>'
                    f'<div>{html.escape(str(record.get("reason", "")))}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                detail_columns = [
                    column for column in
                    [
                        "population_match", "intervention_match", "comparison_match", "outcome_match",
                        "population_method", "intervention_method", "comparison_method", "outcome_method"
                    ]
                    if column in ranking_df.columns
                ]

                if detail_columns:
                    st.dataframe(
                        pd.DataFrame(
                            {
                                "field": detail_columns,
                                "value": [record.get(column, "") for column in detail_columns],
                            }
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )
            else:
                st.info("No study rationale data is available.")

        with tabs[2]:
            stats_df = _safe_read(result.get("stats_path"))
            if stats_df is not None and not stats_df.empty:
                columns = [
                    column for column in
                    [
                        "extraction_rank", "Study_ID", "Effect_Type", "Effect_Size", "CI_Lower", "CI_Upper",
                        "Extraction_Method", "Extraction_Confidence", "combined_confidence"
                    ]
                    if column in stats_df.columns
                ]
                st.dataframe(stats_df[columns], use_container_width=True)
            else:
                st.info("No valid effect sizes were extracted.")

        with tabs[3]:
            _render_meta_summary(result.get("meta", {}))
            if result.get("forest_plot") and Path(result["forest_plot"]).exists():
                st.image(result["forest_plot"], caption="Forest plot", use_container_width=True)
            if result.get("funnel_plot") and Path(result["funnel_plot"]).exists():
                st.image(result["funnel_plot"], caption="Funnel plot", use_container_width=True)

        with tabs[4]:
            output_path = Path(result.get("output_dir", ""))
            if output_path.exists():
                for file_path in sorted(output_path.glob("*")):
                    if file_path.is_file():
                        st.download_button(
                            f"Download {file_path.name}",
                            data=file_path.read_bytes(),
                            file_name=file_path.name,
                        )

if logs:
    with st.expander("Run Log"):
        _render_log_entries(logs, "No pipeline events were captured.")
