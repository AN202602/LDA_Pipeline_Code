import os
import re
import glob
import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


ORIG_CSV = r"C:\Aarabhi\PYTHON\TEXT ANALYTICS\10_MAY\scopus_LDN_clean_1master4.csv"
DOC_TOPIC_CSV_DIR = r"C:\Aarabhi\PYTHON\TEXT ANALYTICS\10_MAY"
DOC_TOPIC_CSV_PATTERN = "final_doc_topic_matrix_k*_final.csv"
TOPIC_LABELS_PATTERN = "final_lda_k*_topics_final.csv"

SMOOTH_WINDOW = 5
ANNOT_GAP = 5
BUMP_MIN_YEAR_SPAN = 4


def find_latest_matching_file(directory, pattern):
    search_dirs = [directory, "."]
    candidates = []
    for d in search_dirs:
        candidates.extend(glob.glob(os.path.join(d, pattern)))
    candidates = sorted(set(candidates), key=os.path.getmtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(
            f"No files matching '{pattern}' found in {search_dirs}. "
            "Run the LDA script first to produce topic outputs."
        )
    return candidates[0]

def extract_k_from_filename(path):
    m = re.search(r"_k(\d+)_", os.path.basename(path))
    return int(m.group(1)) if m else None

def find_year_column(df):
    for c in ("year", "pub_year", "publication_year", "pubyear", "date", "pub_date"):
        if c in df.columns:
            return c
    year_re = re.compile(r"\b(19|20)\d{2}\b")
    for c in df.columns:
        if df[c].dtype == object or "date" in c.lower():
            if df[c].astype(str).str.contains(year_re).any():
                return c
    return None

def extract_year_from_col(series):
    year_re = re.compile(r"\b((?:19|20)\d{2})\b")
    extracted = series.astype(str).str.extract(year_re, expand=False)
    return pd.to_numeric(extracted, errors="coerce").astype("Int64")

def load_topic_labels(labels_csv, num_topics):
    if labels_csv and os.path.exists(labels_csv):
        df = pd.read_csv(labels_csv)
        mapping = {}
        for _, row in df.iterrows():
            try:
                tid = int(row.get("topic_id", row.get("topic", np.nan)))
            except Exception:
                continue
            terms = str(row.get("top_terms", "")).split(",")[0].strip()
            mapping[f"topic_{tid}"] = f"T{tid}: {terms}"
        return [mapping.get(f"topic_{i}", f"T{i}") for i in range(num_topics)]
    else:
        return [f"T{i}" for i in range(num_topics)]

# ---------------- Load and merge ----------------
def load_and_merge(orig_csv, doc_topic_csv):
    if not os.path.exists(orig_csv):
        raise FileNotFoundError(f"Original CSV not found: {orig_csv}")
    if not os.path.exists(doc_topic_csv):
        raise FileNotFoundError(f"Doc-topic CSV not found: {doc_topic_csv}")
    df = pd.read_csv(orig_csv)
    dt = pd.read_csv(doc_topic_csv)
    topic_cols = [c for c in dt.columns if c.startswith("topic_")]
    if not topic_cols:
        raise ValueError("No topic_* columns found in doc-topic CSV")

    if "id" in dt.columns and "id" in df.columns:
        # Guard against duplicate ids on either side, which would silently
        # fan out rows during the merge and corrupt downstream aggregates.
        dt_dupes = dt["id"].duplicated().sum()
        df_dupes = df["id"].duplicated().sum()
        if dt_dupes:
            raise ValueError(
                f"Doc-topic CSV has {dt_dupes} duplicate 'id' values; "
                "resolve duplicates before merging."
            )
        if df_dupes:
            raise ValueError(
                f"Original CSV has {df_dupes} duplicate 'id' values; "
                "resolve duplicates before merging."
            )
        missing_ids = set(dt["id"]) - set(df["id"])
        if missing_ids:
            print(
                f"Warning: {len(missing_ids)} id(s) in doc-topic CSV have no "
                f"match in original CSV (e.g. {sorted(missing_ids)[:5]}...). "
                "These rows will get NaN topic shares and be dropped from "
                "year-based aggregation."
            )
        merged = df.merge(dt, on="id", how="left", suffixes=("", "_dt"))
    else:
        # No shared id column: fall back to positional concat. This assumes
        # both files have the same row order/count — verify that assumption
        # holds for your pipeline before trusting the output.
        if len(df) != len(dt):
            raise ValueError(
                f"No shared 'id' column to merge on, and row counts differ "
                f"({len(df)} vs {len(dt)}); cannot safely align rows."
            )
        merged = pd.concat([df.reset_index(drop=True), dt.reset_index(drop=True)], axis=1)

    missing = [c for c in topic_cols if c not in merged.columns]
    if missing:
        raise ValueError(f"Missing topic columns after merge: {missing}")
    merged[topic_cols] = merged[topic_cols].astype(float)
    return merged, topic_cols

def ensure_year_column(merged):
    if "year" in merged.columns:
        merged["year"] = pd.to_numeric(merged["year"], errors="coerce").astype("Int64")
        return merged
    candidate = find_year_column(merged)
    if candidate is None:
        raise ValueError("No year column found. Add 'year' or a date column containing a 4-digit year.")
    if pd.api.types.is_numeric_dtype(merged[candidate]):
        merged["year"] = pd.to_numeric(merged[candidate], errors="coerce").astype("Int64")
    else:
        merged["year"] = extract_year_from_col(merged[candidate])
    if merged["year"].notna().sum() == 0:
        raise ValueError(
            f"Found year column candidate '{candidate}' but could not parse any "
            "valid 4-digit years from it."
        )
    return merged

# ---------------- Aggregation ----------------
def compute_aggregates(merged, topic_cols):
    dfy = merged[merged["year"].notna()].copy()
    if dfy.empty:
        raise ValueError("No rows with a valid year were found; cannot build aggregates.")
    dfy["year"] = dfy["year"].astype(int)
    yearly_sum = dfy.groupby("year")[topic_cols].sum().rename(columns=lambda x: x + "_sum")
    yearly_mean = dfy.groupby("year")[topic_cols].mean().rename(columns=lambda x: x + "_mean")
    yearly = pd.concat([yearly_sum, yearly_mean], axis=1)
    yearly["doc_count"] = dfy.groupby("year").size()
    yearly = yearly.sort_index()
    return yearly

def compute_topic_share(yearly, topic_cols):
    sum_cols = [c + "_sum" for c in topic_cols]
    total_mass = yearly[sum_cols].sum(axis=1).replace(0, np.nan)
    topic_share = yearly[sum_cols].divide(total_mass, axis=0).fillna(0)
    topic_share.columns = [c.replace("_sum", "") for c in topic_share.columns]
    return topic_share

# ---------------- Plot builders (Plotly HTML) ----------------
def timeseries_html(topic_share, prefix, topic_labels):
    df_long = topic_share.reset_index().melt(id_vars="year", var_name="topic", value_name="share")
    df_long["topic_label"] = df_long["topic"].map(lambda t: topic_labels[int(t.split("_")[1])])
    fig = px.line(df_long, x="year", y="share", color="topic_label", markers=True,
                  title="Topic share over time", labels={"share": "Normalized topic share"})
    fig.update_layout(legend=dict(title="Topic", orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    fig.write_html(f"{prefix}_timeseries.html")
    print(f"Wrote: {prefix}_timeseries.html")

def stacked_area_html(topic_share, prefix, topic_labels):
    df = topic_share.copy()
    df.index.name = "year"
    df_reset = df.reset_index()
    df_long = df_reset.melt(id_vars="year", var_name="topic", value_name="share")
    df_long["topic_label"] = df_long["topic"].map(lambda t: topic_labels[int(t.split("_")[1])])
    fig = px.area(df_long, x="year", y="share", color="topic_label", line_group="topic_label",
                  title="Stacked topic shares over time", labels={"share": "Normalized topic share"})
    fig.update_layout(legend_title_text="Topic")
    fig.write_html(f"{prefix}_stacked.html")
    print(f"Wrote: {prefix}_stacked.html")

def smoothed_html(topic_share, prefix, topic_labels, window=SMOOTH_WINDOW):
    df = topic_share.rolling(window=window, min_periods=1, center=True).mean()
    df_reset = df.reset_index()
    df_long = df_reset.melt(id_vars="year", var_name="topic", value_name="share")
    df_long["topic_label"] = df_long["topic"].map(lambda t: topic_labels[int(t.split("_")[1])])
    fig = px.line(df_long, x="year", y="share", color="topic_label", markers=False,
                  title=f"{window}-year rolling topic share", labels={"share": "Smoothed topic share"})
    fig.update_layout(legend=dict(title="Topic", orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    fig.write_html(f"{prefix}_smoothed.html")
    print(f"Wrote: {prefix}_smoothed.html")

def build_rank_long(topic_share):
    rank_df = topic_share.rank(axis=1, method="min", ascending=False).astype(int)
    long = topic_share.reset_index().melt(id_vars="year", var_name="topic", value_name="share")
    rank_long = rank_df.reset_index().melt(id_vars="year", var_name="topic", value_name="rank")
    merged = pd.merge(long, rank_long, on=["year", "topic"])
    return merged

def bump_chart_html(rank_long, topic_labels, prefix, year_gap=ANNOT_GAP, min_span=BUMP_MIN_YEAR_SPAN):
    years = sorted(rank_long["year"].unique())
    if not years:
        raise ValueError("No years present for bump chart")
    start_year, end_year = years[0], years[-1]

    if year_gap <= 0:
        year_gap = 1
    xticks = list(range(start_year, end_year + 1, year_gap))
    if xticks[-1] != end_year:
        xticks.append(end_year)

    topics = sorted(rank_long["topic"].unique(), key=lambda x: int(x.split("_")[1]))
    label_map = {t: topic_labels[int(t.split("_")[1])] for t in topics}

    fig = go.Figure()
    for t in topics:
        df_t = rank_long[rank_long["topic"] == t].sort_values("year")
        df_t = df_t.set_index("year").reindex(years).reset_index()
        df_t["rank"] = df_t["rank"].interpolate(method="nearest").ffill().bfill()
        y = -df_t["rank"].astype(float)
        fig.add_trace(go.Scatter(
            x=df_t["year"], y=y, mode="lines", name=label_map[t],
            line=dict(width=2), hoverinfo="text",
            text=[f"{label_map[t]}<br>Year: {yr}<br>Rank: {int(r)}" for yr, r in zip(df_t["year"], df_t["rank"])]
        ))

    span = end_year - start_year
    annotate_all_years = span <= min_span
    annot_years = sorted(set(
        [start_year, end_year] + [y for y in range(start_year, end_year + 1) if (y - start_year) % year_gap == 0]
    ))

    # markers at annotation years (or every year if the span is short)
    for t_idx, t in enumerate(topics):
        df_t = rank_long[rank_long["topic"] == t].set_index("year").reindex(years)
        df_t["rank"] = df_t["rank"].interpolate(method="nearest").ffill().bfill()
        marker_years = years if annotate_all_years else annot_years
        xs, ys, texts = [], [], []
        for y in marker_years:
            if y in df_t.index:
                r = df_t.loc[y, "rank"]
                if not pd.isna(r):
                    xs.append(y)
                    ys.append(-float(r))
                    texts.append(f"{label_map[t]}<br>Year: {y}<br>Rank: {int(r)}")
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", marker=dict(size=6),
            showlegend=False, hoverinfo="text", text=texts,
            marker_color=px.colors.qualitative.Plotly[t_idx % len(px.colors.qualitative.Plotly)]
        ))

    fig.update_yaxes(showticklabels=False)

    # colored text labels near each topic's line at annotation years
    used_positions = {}
    y_offset = 0.12
    annotations = []
    for t_idx, t in enumerate(topics):
        df_t = rank_long[rank_long["topic"] == t].set_index("year").reindex(years)
        df_t["rank"] = df_t["rank"].interpolate(method="nearest").ffill().bfill()
        label_years = years if annotate_all_years else annot_years
        for y in label_years:
            if y not in df_t.index:
                continue
            r = df_t.loc[y, "rank"]
            if pd.isna(r):
                continue
            y_pos = -float(r)
            taken = used_positions.get(y, [])
            shift = 0.0
            attempt = 0
            while any(abs((y_pos + shift) - p) < y_offset for p in taken) and attempt < 12:
                direction = -1 if attempt % 2 == 0 else 1
                shift += direction * y_offset * (math.ceil((attempt + 1) / 2))
                attempt += 1
            used_positions.setdefault(y, []).append(y_pos + shift)
            ha = "right" if y == start_year else ("left" if y == end_year else "center")
            annotations.append(dict(
                x=y, y=y_pos + shift, xref="x", yref="y",
                text=label_map[t], showarrow=False,
                font=dict(color=px.colors.qualitative.Plotly[t_idx % len(px.colors.qualitative.Plotly)], size=11),
                xanchor=ha, bgcolor="rgba(255,255,255,0.8)"
            ))

    fig.update_layout(annotations=annotations)
    fig.update_xaxes(tickmode="array", tickvals=xticks)
    fig.update_layout(title="Bump chart of topic ranks by year (topics on y-axis)", xaxis_title="Year", hovermode="closest")
    fig.write_html(f"{prefix}_bump_chart.html")
    print(f"Wrote: {prefix}_bump_chart.html")

def build_5yr_bins(topic_share, yearly_df, topic_cols, bin_size=5):
    years = topic_share.index.values
    start, end = int(years.min()), int(years.max())
    if bin_size <= 0:
        bin_size = 5
    bins = list(range(start, end + 1, bin_size))
    if bins[-1] < end:
        bins.append(end + 1)
    if len(bins) < 2:
        bins.append(end + 1)
    bin_labels = []
    for i in range(len(bins) - 1):
        bin_labels.append(f"{bins[i]}-{bins[i+1]-1}")
    sum_cols = [c for c in yearly_df.columns if c.endswith("_sum")]
    per_year_mass = yearly_df[sum_cols].copy()
    per_year_mass.index = per_year_mass.index.astype(int)
    year_to_bin = {}
    for i in range(len(bins) - 1):
        for y in range(bins[i], bins[i + 1]):
            year_to_bin[y] = i
    bin_mass = pd.DataFrame(0.0, index=bin_labels, columns=[c.replace("_sum", "") for c in sum_cols])
    for y in per_year_mass.index:
        if y in year_to_bin:
            b = bin_labels[year_to_bin[y]]
            for sc in sum_cols:
                t = sc.replace("_sum", "")
                bin_mass.loc[b, t] += per_year_mass.loc[y, sc]
    return bin_mass

def sankey_html(bin_mass, topic_labels, prefix):
    bins = list(bin_mass.index)
    topics = list(bin_mass.columns)
    if len(bins) < 2:
        print(f"Skipped Sankey: only {len(bins)} time bin(s), need at least 2 to show flow.")
        return

    node_labels = []
    for b in bins:
        for t in topics:
            topic_idx = int(t.split("_")[1]) if t.startswith("topic_") else None
            topic_label = topic_labels[topic_idx] if topic_idx is not None else t
            node_labels.append(f"{b} | {topic_label}")
    label_to_idx = {lab: i for i, lab in enumerate(node_labels)}
    sources, targets, values = [], [], []
    for i in range(len(bins) - 1):
        b_from, b_to = bins[i], bins[i + 1]
        for t in topics:
            t_label = topic_labels[int(t.split("_")[1])] if t.startswith("topic_") else t
            src_label = f"{b_from} | {t_label}"
            tgt_label = f"{b_to} | {t_label}"
            val = float(bin_mass.loc[b_from, t])
            if val > 0:
                sources.append(label_to_idx[src_label])
                targets.append(label_to_idx[tgt_label])
                values.append(val)
    if not values:
        raise ValueError("No Sankey values (bin_mass is empty).")
    total = sum(values)
    values_norm = [v / total for v in values] if total > 0 else values
    fig = go.Figure(data=[go.Sankey(
        node=dict(label=node_labels, pad=10, thickness=12, line=dict(color="black", width=0.2)),
        link=dict(source=sources, target=targets, value=values_norm)
    )])
    fig.update_layout(title_text="Sankey: topic continuity across 5-year bins (normalized link mass)", font_size=10)
    fig.write_html(f"{prefix}_sankey.html")
    print(f"Wrote: {prefix}_sankey.html")

# ---------------- Main ----------------
def main():
    # Locate the doc-topic matrix and topic-label files produced by the LDA
    # script, whatever K they ended up using — no hardcoded k6 path.
    doc_topic_csv = find_latest_matching_file(DOC_TOPIC_CSV_DIR, DOC_TOPIC_CSV_PATTERN)
    k = extract_k_from_filename(doc_topic_csv)
    output_prefix = f"temporal_k{k}" if k is not None else "temporal"
    print(f"Using doc-topic file: {doc_topic_csv} (K={k})")

    try:
        topic_labels_csv = find_latest_matching_file(DOC_TOPIC_CSV_DIR, TOPIC_LABELS_PATTERN)
        print(f"Using topic-labels file: {topic_labels_csv}")
    except FileNotFoundError:
        topic_labels_csv = None
        print(f"No topic-labels file matching '{TOPIC_LABELS_PATTERN}' found; falling back to generic T0, T1, ... labels.")

    merged, topic_cols = load_and_merge(ORIG_CSV, doc_topic_csv)
    merged = ensure_year_column(merged)
    yearly = compute_aggregates(merged, topic_cols)
    topic_share = compute_topic_share(yearly, topic_cols)

    # save numeric CSV outputs
    yearly.to_csv(f"{output_prefix}_yearly_aggregates.csv")
    topic_share.to_csv(f"{output_prefix}_yearly_share.csv")
    topic_share.reset_index().melt(id_vars="year", var_name="topic", value_name="share").to_csv(
        f"{output_prefix}_yearly_share_long.csv", index=False
    )

    # build labels and plots
    topic_labels = load_topic_labels(topic_labels_csv, len(topic_cols))
    timeseries_html(topic_share, output_prefix, topic_labels)
    stacked_area_html(topic_share, output_prefix, topic_labels)
    smoothed_html(topic_share, output_prefix, topic_labels, window=SMOOTH_WINDOW)
    rank_long = build_rank_long(topic_share)
    bump_chart_html(rank_long, topic_labels, output_prefix, year_gap=ANNOT_GAP, min_span=BUMP_MIN_YEAR_SPAN)
    bin_mass = build_5yr_bins(topic_share, yearly, topic_cols, bin_size=ANNOT_GAP)
    sankey_html(bin_mass, topic_labels, output_prefix)

    if "top_topic" in merged.columns:
        merged_valid = merged[merged["year"].notna()].copy()
        merged_valid["year"] = merged_valid["year"].astype(int)
        dominant_counts = merged_valid.groupby("year")["top_topic"].value_counts().unstack(fill_value=0)
        dominant_counts.to_csv(f"{output_prefix}_dominant_counts_by_year.csv")

    print("All HTML outputs written with prefix:", output_prefix)

if __name__ == "__main__":
    main()