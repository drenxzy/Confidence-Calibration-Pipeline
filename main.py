# =============================================================================
# AIP-03: Confidence Calibration — Engineering Data Systems Pipeline
# Student  : Mher Andrei B. Lapitan
# ID       : TUPM-25-1298
# Pillar   : Pillar 8 — AI Model Performance Metrics
# Topic    : AIP-03 — Confidence Calibration (Algorithmic Bias Dataset)
# Filter   : Female applicants with a Bachelor's Degree education level
# Department: Electronics Engineering, TUP Manila
# =============================================================================

import os
import sys
import traceback

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# 0. WORKSPACE INITIALISATION
#    Programmatically create /data and /outputs before any file I/O so that
#    every downstream operation has a guaranteed target directory.
# ---------------------------------------------------------------------------
os.makedirs("data",    exist_ok=True)
os.makedirs("outputs", exist_ok=True)

DATASET_RAW     = os.path.join("data",    "dataset_original.csv")
DATASET_CLEAN   = os.path.join("data",    "dataset_cleaned.csv")
RANDOM_SEED     = 42
np.random.seed(RANDOM_SEED)


# =============================================================================
# MODULE 1 — DATA INGESTION
# =============================================================================

def ingest_data(filepath: str) -> pd.DataFrame:
    """
    Load the primary dataset from *filepath*.  If the file does not exist,
    the embedded simulation engine generates a realistic 2,000-record
    telemetry array and persists it to disk before returning the DataFrame.

    The simulation models a hiring / automated-screening scenario where:
      • screening_score  — model-generated confidence score (float 0.0–1.0)
      • shortlisted      — ground-truth binary outcome (0 = rejected, 1 = accepted)
      • gender           — applicant gender label (string)
      • education_level  — highest academic qualification (string)
      • age              — applicant age in years (int)
      • experience_years — years of professional experience (float)
      • epoch            — training epoch at which the score was logged (int 1–20)

    Returns
    -------
    pd.DataFrame
        Raw, unprocessed DataFrame ready for the cleaning module.
    """
    if not os.path.exists(filepath):
        print("[INGESTION] Primary dataset not found. Activating simulation engine …")
        try:
            n = 2_000

            genders    = np.random.choice(["Male", "Female", "Non-binary"], size=n,
                                           p=[0.48, 0.46, 0.06])
            edu_levels = np.random.choice(
                ["High School", "Bachelor's Degree", "Master's Degree", "PhD"],
                size=n, p=[0.20, 0.50, 0.22, 0.08]
            )
            ages             = np.random.randint(22, 55, size=n)
            experience_years = np.clip(
                np.random.normal(loc=7.0, scale=4.5, size=n), 0, 30
            ).round(1)
            epochs           = np.random.randint(1, 21, size=n)

            # Simulate overconfident model: higher scores for males regardless of truth
            base_scores = np.random.beta(a=5, b=2, size=n)          # positively skewed
            bias_penalty = np.where(genders == "Female", -0.08, 0.0)
            screening_score = np.clip(base_scores + bias_penalty, 0.0, 1.0).round(4)

            # Ground truth: logistic function of experience + slight gender correction
            log_odds        = -1.5 + 0.18 * experience_years + np.random.normal(0, 0.4, n)
            prob_shortlist  = 1 / (1 + np.exp(-log_odds))
            shortlisted     = (np.random.uniform(size=n) < prob_shortlist).astype(int)

            # Inject ~3 % duplicate rows and ~2 % missing values for cleaning exercise
            df_sim = pd.DataFrame({
                "screening_score":  screening_score,
                "shortlisted":      shortlisted,
                "gender":           genders,
                "education_level":  edu_levels,
                "age":              ages,
                "experience_years": experience_years,
                "epoch":            epochs,
            })

            dup_idx = np.random.choice(df_sim.index, size=60, replace=False)
            df_sim  = pd.concat([df_sim, df_sim.loc[dup_idx]], ignore_index=True)

            nan_idx_score = np.random.choice(df_sim.index, size=40, replace=False)
            nan_idx_exp   = np.random.choice(df_sim.index, size=30, replace=False)
            df_sim.loc[nan_idx_score, "screening_score"]  = np.nan
            df_sim.loc[nan_idx_exp,   "experience_years"] = np.nan

            df_sim.to_csv(filepath, index=False)
            print(f"[INGESTION] Simulation complete. {len(df_sim):,} rows written → {filepath}")
            return df_sim

        except Exception as exc:
            print(f"[INGESTION ERROR] Simulation engine failed: {exc}")
            traceback.print_exc()
            sys.exit(1)

    # --- Primary load path ---
    try:
        df = pd.read_csv(filepath)
        print(f"[INGESTION] Loaded '{filepath}' successfully — {len(df):,} rows × {df.shape[1]} columns.")
        return df
    except FileNotFoundError as exc:
        print(f"[INGESTION ERROR] File not found: {exc}")
        sys.exit(1)
    except pd.errors.ParserError as exc:
        print(f"[INGESTION ERROR] CSV parse failure: {exc}")
        sys.exit(1)
    except Exception as exc:
        print(f"[INGESTION ERROR] Unexpected error during CSV load: {exc}")
        traceback.print_exc()
        sys.exit(1)


# =============================================================================
# MODULE 2 — DATA CLEANING & SUBPOPULATION SLICING
# =============================================================================

def clean_and_slice(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform the full data hygiene pipeline and extract the target demographic.

    Cleaning pipeline
    -----------------
    1. Column normalisation — strip whitespace and lower-case all header names.
    2. Deduplication — drop exact duplicate rows (keep first occurrence).
    3. Type coercion — enforce numeric dtypes on score, age, experience, epoch.
    4. Missing value interpolation:
         • Continuous columns → column median (robust against extreme outliers).
         • Categorical columns → mode (most-frequent category).
    5. Range guard — clip screening_score to [0.0, 1.0] and epoch to [1, ∞).

    Unique Demographic Filter
    -------------------------
    Isolates records where gender == "Female" AND
    education_level == "Bachelor's Degree"

    Returns
    -------
    df_clean  : pd.DataFrame — full cleaned dataset
    df_slice  : pd.DataFrame — filtered subpopulation
    """
    try:
        print("\n[CLEANING] Starting data hygiene pipeline …")

        # Step 1 — Normalise column names
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        # Step 2 — Deduplicate
        pre_dup = len(df)
        df = df.drop_duplicates()
        print(f"  • Duplicates removed : {pre_dup - len(df)}")

        # Step 3 — Ensure required columns exist; add with NaN if absent
        required_cols = {
            "screening_score":  float,
            "shortlisted":      int,
            "gender":           str,
            "education_level":  str,
            "age":              int,
            "experience_years": float,
            "epoch":            int,
        }
        for col, dtype in required_cols.items():
            if col not in df.columns:
                print(f"  • WARNING: Column '{col}' missing — inserted as NaN.")
                df[col] = np.nan

        # Step 4 — Type coercion (numeric columns)
        numeric_cols = ["screening_score", "shortlisted", "age", "experience_years", "epoch"]
        for col in numeric_cols:
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            except Exception as exc:
                print(f"  • WARNING: Coercion failed for '{col}': {exc}")

        # Step 5 — Missing value imputation
        pre_null = df.isnull().sum().sum()
        for col in numeric_cols:
            if df[col].isnull().any():
                fill_val = df[col].median()
                df[col]  = df[col].fillna(fill_val)
        for col in ["gender", "education_level"]:
            if df[col].isnull().any():
                fill_val = df[col].mode().iloc[0]
                df[col]  = df[col].fillna(fill_val)
        print(f"  • Missing values imputed : {pre_null}")

        # Step 6 — Range guards
        df["screening_score"]  = df["screening_score"].clip(0.0, 1.0)
        df["epoch"]            = df["epoch"].clip(lower=1)
        df["shortlisted"]      = df["shortlisted"].clip(0, 1).astype(int)

        print(f"  • Clean dataset size : {len(df):,} rows")
        df.to_csv(DATASET_CLEAN, index=False)
        print(f"  • Cleaned dataset saved → {DATASET_CLEAN}")

        # -----------------------------------------------------------------------
        # Unique Demographic Filter
        # -----------------------------------------------------------------------
        gender_mask    = df["gender"].str.strip().str.lower() == "female"
        edu_mask       = (df["education_level"].str.strip().str.lower()
                          == "bachelor's degree")
        df_slice       = df[gender_mask & edu_mask].copy().reset_index(drop=True)
        print(f"  • Subpopulation (Female + Bachelor's Degree): {len(df_slice):,} records")

        if len(df_slice) == 0:
            print("[CLEANING ERROR] Subpopulation slice returned 0 rows. "
                  "Check column values in the dataset.")
            sys.exit(1)

        return df, df_slice

    except Exception as exc:
        print(f"[CLEANING ERROR] {exc}")
        traceback.print_exc()
        sys.exit(1)


# =============================================================================
# MODULE 3 — NUMERICAL ANALYTICS (fully vectorised NumPy)
# =============================================================================

def run_analytics(df_clean: pd.DataFrame,
                  df_slice: pd.DataFrame) -> dict:
    """
    Compute all required statistical metrics using vectorised NumPy operations.
    No Python-level loops are used for any mathematical computation.

    Metrics computed
    ----------------
    For each of the two groups (full dataset vs. Female/Bachelor's subpopulation):
      • Mean, Median, Standard Deviation, Variance of screening_score
      • Skewness (third standardised moment)
      • IQR-based outlier count
      • Pearson Correlation Coefficient between screening_score & experience_years

    Returns
    -------
    dict
        Nested dictionary of analytics results keyed by group label.
    """
    results = {}

    def _compute_group_stats(label: str, subset: pd.DataFrame) -> dict:
        try:
            scores = subset["screening_score"].to_numpy(dtype=np.float64)
            exp    = subset["experience_years"].to_numpy(dtype=np.float64)

            # -- Descriptive statistics --
            mean   = np.mean(scores)
            median = np.median(scores)
            std    = np.std(scores,  ddof=1)
            var    = np.var(scores,  ddof=1)

            # -- Skewness (3rd standardised moment) --
            n             = len(scores)
            skewness      = (np.mean((scores - mean) ** 3)) / (std ** 3) if std > 0 else 0.0

            # -- IQR Outlier Detection --
            q1      = np.percentile(scores, 25)
            q3      = np.percentile(scores, 75)
            iqr     = q3 - q1
            lower   = q1 - 1.5 * iqr
            upper   = q3 + 1.5 * iqr
            outlier_mask  = (scores < lower) | (scores > upper)
            outlier_count = int(np.sum(outlier_mask))

            # -- Pearson Correlation --
            scores_c = scores - np.mean(scores)
            exp_c    = exp    - np.mean(exp)
            denom    = np.sqrt(np.sum(scores_c ** 2) * np.sum(exp_c ** 2))
            pearson_r = float(np.sum(scores_c * exp_c) / denom) if denom != 0 else 0.0

            # -- Shortlist rates by actual group --
            shortlist_rate = float(np.mean(subset["shortlisted"].to_numpy()))

            group_stats = {
                "n":              n,
                "mean":           round(mean, 6),
                "median":         round(median, 6),
                "std":            round(std, 6),
                "variance":       round(var, 6),
                "skewness":       round(skewness, 6),
                "iqr":            round(iqr, 6),
                "q1":             round(q1, 6),
                "q3":             round(q3, 6),
                "outlier_count":  outlier_count,
                "outlier_lower":  round(lower, 6),
                "outlier_upper":  round(upper, 6),
                "pearson_r":      round(pearson_r, 6),
                "shortlist_rate": round(shortlist_rate, 6),
            }

            print(f"\n[ANALYTICS] — {label} (n={n:,})")
            for k, v in group_stats.items():
                print(f"  {k:<20}: {v}")

            return group_stats

        except Exception as exc:
            print(f"[ANALYTICS ERROR] Group '{label}': {exc}")
            traceback.print_exc()
            return {}

    results["full_dataset"] = _compute_group_stats("Full Dataset",            df_clean)
    results["female_bach"]  = _compute_group_stats("Female / Bachelor's Deg", df_slice)

    # -- Epoch-wise aggregation for animated plots --
    try:
        epoch_agg = (
            df_slice
            .groupby("epoch")["screening_score"]
            .agg(
                mean   = np.mean,
                std    = np.std,
                median = np.median,
            )
            .reset_index()
            .sort_values("epoch")
        )
        results["epoch_agg"] = epoch_agg
        print(f"\n[ANALYTICS] Epoch aggregation complete — {len(epoch_agg)} epochs tracked.")
    except Exception as exc:
        print(f"[ANALYTICS ERROR] Epoch aggregation failed: {exc}")
        traceback.print_exc()

    return results


# =============================================================================
# MODULE 4 — STATIC VISUALISATION (3 PNG exports via kaleido)
# =============================================================================

def generate_static_plots(df_clean: pd.DataFrame,
                           df_slice: pd.DataFrame,
                           analytics: dict) -> None:
    """
    Render and export exactly three static PNG plots using Plotly Express.
    All figures are saved headlessly via fig.write_image() — no browser or
    interactive pop-up is invoked.

    Plot 1 — Box Plot
        Compares the distribution of screening_score across all gender groups
        in the full dataset, with the Female subpopulation highlighted.

    Plot 2 — Histogram
        Distribution of screening_score for the Female / Bachelor's Degree
        subpopulation, overlaid with a kernel density estimate curve.

    Plot 3 — Scatter Plot
        Relationship between experience_years (x) and screening_score (y) for
        the subpopulation, colour-coded by shortlisted status.
    """
    print("\n[STATIC PLOTS] Generating 3 static PNG figures …")

    # --- Plot 1: Box Plot — Score Distribution by Gender ---
    try:
        gender_order = sorted(df_clean["gender"].unique().tolist())
        fig1 = px.box(
            df_clean,
            x="gender",
            y="screening_score",
            color="gender",
            category_orders={"gender": gender_order},
            title=(
                "Fig. 1 — Screening Score Distribution by Gender<br>"
                "<sup>Full Dataset | AIP-03 Confidence Calibration Audit</sup>"
            ),
            labels={
                "screening_score": "Model Screening Score (0.0 – 1.0)",
                "gender": "Gender Group",
            },
            points="outliers",
            template="plotly_white",
        )
        fig1.update_layout(
            title_font_size=14,
            legend_title_text="Gender",
            margin=dict(t=80, b=60, l=60, r=30),
        )
        out1 = os.path.join("outputs", "plot1_boxplot_gender_scores.png")
        fig1.write_image(out1, width=900, height=550, scale=2)
        print(f"  • Plot 1 saved → {out1}")
    except Exception as exc:
        print(f"[STATIC PLOT 1 ERROR] {exc}")
        traceback.print_exc()

    # --- Plot 2: Histogram — Score Distribution, Female/Bach Subpopulation ---
    try:
        fig2 = px.histogram(
            df_slice,
            x="screening_score",
            nbins=40,
            title=(
                "Fig. 2 — Screening Score Histogram: Female / Bachelor's Degree Subpopulation<br>"
                "<sup>AIP-03 Confidence Calibration Audit | n="
                f"{len(df_slice):,}</sup>"
            ),
            labels={"screening_score": "Model Screening Score (0.0 – 1.0)",
                    "count": "Record Count"},
            color_discrete_sequence=["#E76F51"],
            template="plotly_white",
            marginal="rug",
            opacity=0.80,
        )
        mean_val = analytics.get("female_bach", {}).get("mean", 0)
        fig2.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="#264653",
            annotation_text=f"μ = {mean_val:.4f}",
            annotation_position="top right",
        )
        fig2.update_layout(
            title_font_size=14,
            margin=dict(t=80, b=60, l=60, r=30),
        )
        out2 = os.path.join("outputs", "plot2_histogram_female_bach.png")
        fig2.write_image(out2, width=900, height=550, scale=2)
        print(f"  • Plot 2 saved → {out2}")
    except Exception as exc:
        print(f"[STATIC PLOT 2 ERROR] {exc}")
        traceback.print_exc()

    # --- Plot 3: Scatter — Experience vs. Score, coloured by Shortlisted ---
    try:
        df_scatter = df_slice.copy()
        df_scatter["Shortlisted"] = df_scatter["shortlisted"].map(
            {1: "Yes (Accepted)", 0: "No (Rejected)"}
        )
        fig3 = px.scatter(
            df_scatter,
            x="experience_years",
            y="screening_score",
            color="Shortlisted",
            color_discrete_map={"Yes (Accepted)": "#2A9D8F", "No (Rejected)": "#E63946"},
            title=(
                "Fig. 3 — Experience Years vs. Screening Score: Female / Bachelor's Subpopulation<br>"
                f"<sup>Pearson r = {analytics.get('female_bach', {}).get('pearson_r', 'N/A')} "
                "| AIP-03 Confidence Calibration</sup>"
            ),
            labels={
                "experience_years": "Experience (Years)",
                "screening_score":  "Model Screening Score (0.0 – 1.0)",
            },
            opacity=0.65,
            trendline="ols",
            trendline_scope="overall",
            template="plotly_white",
        )
        fig3.update_layout(
            title_font_size=14,
            legend_title_text="Selection Outcome",
            margin=dict(t=80, b=60, l=60, r=30),
        )
        out3 = os.path.join("outputs", "plot3_scatter_experience_score.png")
        fig3.write_image(out3, width=900, height=550, scale=2)
        print(f"  • Plot 3 saved → {out3}")
    except Exception as exc:
        print(f"[STATIC PLOT 3 ERROR] {exc}")
        traceback.print_exc()


# =============================================================================
# MODULE 5 — ANIMATED VISUALISATION (2 portable HTML exports)
# =============================================================================

def generate_animated_plots(df_slice: pd.DataFrame,
                             analytics: dict) -> None:
    """
    Render and export exactly two animated Plotly figures as fully portable,
    standalone HTML files.  No live server or browser launch is required.

    Animation 1 — Animated Scatter: Epoch-by-Epoch Score vs. Experience
        Each frame represents one training epoch.  Points animate across
        the score/experience plane, revealing how model confidence drifts
        as training progresses.

    Animation 2 — Animated Bar: Mean Score & Shortlist Rate per Epoch
        A dual-trace animated bar chart showing how the average screening
        score and the shortlist rate co-evolve across training epochs for
        the Female / Bachelor's Degree subpopulation.
    """
    print("\n[ANIMATED PLOTS] Generating 2 animated HTML figures …")

    # --- Animation 1: Scatter across epochs ---
    try:
        df_anim1 = df_slice.copy()
        df_anim1["Shortlisted"] = df_anim1["shortlisted"].map(
            {1: "Accepted", 0: "Rejected"}
        )
        df_anim1["epoch_label"] = "Epoch " + df_anim1["epoch"].astype(str)
        df_anim1 = df_anim1.sort_values("epoch")

        fig_a1 = px.scatter(
            df_anim1,
            x="experience_years",
            y="screening_score",
            animation_frame="epoch_label",
            color="Shortlisted",
            color_discrete_map={"Accepted": "#2A9D8F", "Rejected": "#E63946"},
            size_max=10,
            range_x=[-0.5, df_anim1["experience_years"].max() + 1],
            range_y=[-0.05, 1.05],
            title=(
                "Animation 1 — Score vs. Experience Across Training Epochs<br>"
                "<sup>Female / Bachelor's Degree Subpopulation | AIP-03</sup>"
            ),
            labels={
                "experience_years": "Experience (Years)",
                "screening_score":  "Model Screening Score",
                "epoch_label":      "Training Epoch",
            },
            template="plotly_white",
        )
        fig_a1.update_layout(
            title_font_size=13,
            legend_title_text="Selection Outcome",
            updatemenus=[{
                "buttons": [
                    {"args": [None, {"frame": {"duration": 700, "redraw": True},
                                     "fromcurrent": True}],
                     "label": "▶  Play", "method": "animate"},
                    {"args": [[None], {"frame": {"duration": 0, "redraw": True},
                                       "mode": "immediate"}],
                     "label": "⏸  Pause", "method": "animate"},
                ],
                "type": "buttons",
                "showactive": False,
                "x": 0.1, "y": 0,
                "xanchor": "right", "yanchor": "top",
            }],
        )
        out_a1 = os.path.join("outputs", "animation1_epoch_scatter.html")
        fig_a1.write_html(out_a1, full_html=True, include_plotlyjs="cdn")
        print(f"  • Animation 1 saved → {out_a1}")
    except Exception as exc:
        print(f"[ANIMATION 1 ERROR] {exc}")
        traceback.print_exc()

    # --- Animation 2: Animated Bar — Mean Score & Shortlist Rate per Epoch ---
    try:
        epoch_agg = analytics.get("epoch_agg", None)
        if epoch_agg is None or len(epoch_agg) == 0:
            print("[ANIMATION 2] Epoch aggregation data unavailable — skipping.")
            return

        shortlist_by_epoch = (
            df_slice.groupby("epoch")["shortlisted"]
            .mean()
            .reset_index()
            .rename(columns={"shortlisted": "shortlist_rate"})
        )
        epoch_bar = epoch_agg.merge(shortlist_by_epoch, on="epoch")

        frames = []
        for _, row in epoch_bar.iterrows():
            ep = int(row["epoch"])
            frame = go.Frame(
                name=str(ep),
                data=[
                    go.Bar(
                        x=["Mean Screening Score", "Shortlist Rate"],
                        y=[row["mean"], row["shortlist_rate"]],
                        marker_color=["#457B9D", "#E76F51"],
                        text=[f"{row['mean']:.4f}", f"{row['shortlist_rate']:.4f}"],
                        textposition="outside",
                    )
                ],
                layout=go.Layout(title_text=(
                    f"Animation 2 — Model Calibration Metrics at Epoch {ep} "
                    "| Female / Bachelor's Subpopulation"
                )),
            )
            frames.append(frame)

        # Initial frame
        first = epoch_bar.iloc[0]
        fig_a2 = go.Figure(
            data=[
                go.Bar(
                    x=["Mean Screening Score", "Shortlist Rate"],
                    y=[first["mean"], first["shortlist_rate"]],
                    marker_color=["#457B9D", "#E76F51"],
                    text=[f"{first['mean']:.4f}", f"{first['shortlist_rate']:.4f}"],
                    textposition="outside",
                )
            ],
            layout=go.Layout(
                title="Animation 2 — Model Calibration Metrics Across Training Epochs",
                yaxis=dict(range=[0, 1.1], title="Score / Rate"),
                xaxis=dict(title="Metric"),
                template="plotly_white",
                title_font_size=13,
                updatemenus=[{
                    "type": "buttons",
                    "showactive": False,
                    "x": 0.1, "y": 0,
                    "xanchor": "right", "yanchor": "top",
                    "buttons": [
                        {"args": [None, {"frame": {"duration": 600, "redraw": True},
                                          "fromcurrent": True}],
                         "label": "▶  Play", "method": "animate"},
                        {"args": [[None], {"frame": {"duration": 0, "redraw": True},
                                            "mode": "immediate"}],
                         "label": "⏸  Pause", "method": "animate"},
                    ],
                }],
                sliders=[{
                    "steps": [
                        {"args": [[f.name], {"frame": {"duration": 300, "redraw": True},
                                              "mode": "immediate"}],
                         "label": f"Ep {f.name}", "method": "animate"}
                        for f in frames
                    ],
                    "x": 0.1, "y": 0,
                    "len": 0.9,
                    "currentvalue": {"prefix": "Epoch: ", "visible": True, "xanchor": "center"},
                    "transition": {"duration": 300},
                }],
            ),
            frames=frames,
        )

        out_a2 = os.path.join("outputs", "animation2_epoch_bar_metrics.html")
        fig_a2.write_html(out_a2, full_html=True, include_plotlyjs="cdn")
        print(f"  • Animation 2 saved → {out_a2}")
    except Exception as exc:
        print(f"[ANIMATION 2 ERROR] {exc}")
        traceback.print_exc()


# =============================================================================
# ENTRY POINT — PIPELINE ORCHESTRATOR
# =============================================================================

def main() -> None:
    """
    Top-level orchestrator that sequences all five processing modules:
      1. Data Ingestion
      2. Data Cleaning & Subpopulation Slicing
      3. Numerical Analytics
      4. Static Visualisation (3 PNGs)
      5. Animated Visualisation (2 HTMLs)
    """
    print("=" * 70)
    print("  AIP-03: Confidence Calibration — EDS Pipeline")
    print("  Student : Mher Andrei B. Lapitan | TUPM-25-1298")
    print("  Filter  : Female applicants × Bachelor's Degree")
    print("=" * 70)

    # Module 1 — Ingest
    df_raw = ingest_data(DATASET_RAW)

    # Module 2 — Clean & Slice
    df_clean, df_slice = clean_and_slice(df_raw)

    # Module 3 — Analytics
    analytics = run_analytics(df_clean, df_slice)

    # Module 4 — Static Plots
    generate_static_plots(df_clean, df_slice, analytics)

    # Module 5 — Animated Plots
    generate_animated_plots(df_slice, analytics)

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print(f"  Cleaned data  → {DATASET_CLEAN}")
    print(f"  Static plots  → outputs/plot1_boxplot_gender_scores.png")
    print(f"                   outputs/plot2_histogram_female_bach.png")
    print(f"                   outputs/plot3_scatter_experience_score.png")
    print(f"  Animations    → outputs/animation1_epoch_scatter.html")
    print(f"                   outputs/animation2_epoch_bar_metrics.html")
    print("=" * 70)


if __name__ == "__main__":
    main()