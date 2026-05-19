# EDS_TUPM251298_Lapitan
## Engineering Data Systems Pipeline
Topic AIP-03 — Confidence Calibration | Pillar 8: AI Model Performance Metrics

| Field | Value |
| Student | Mher Andrei B. Lapitan |
| Student ID | TUPM-25-1298 |
| Department | Electronics Engineering, TUP Manila |
| Course | Computer Programming 1 (AY 2026) |
| Topic ID | AIP-03: Confidence Calibration |
| Dataset Source | Kaggle — "Algorithmic Bias Dataset" |
| Unique Filter | Female applicants × Bachelor's Degree |

---

## Project Description

This repository implements a fully automated, production-grade Python data analytics pipeline that audits model-generated screening scores(acting as AI confidence outputs) against real-world shortlisting decisions (ground-truth outcomes). The pipeline isolates a demographically unique subpopulation — female applicants holding a Bachelor's Degree — to investigate whether algorithmic confidence scores exhibit systematic bias against this group relative to selection outcomes.

The project satisfies all requirements of the Engineering Data Systems Pipeline final project, including:
- Modular Python architecture (5 distinct processing functions)
- Robust try-except error handling throughout
- Vectorised NumPy analytics (no iterative loops for mathematics)
- 3 static Plotly PNG exports via headless `kaleido` rendering
- 2 animated Plotly HTML exports (epoch-tracking sequences)
- A self-contained fallback data simulator (no Kaggle login required on first run)

---

## Repository Structure

```
EDS_TUPM251298_Lapitan/
│
├── main.py                  # Complete pipeline orchestrator (5 modules)
├── requirements.txt         # Pinned dependency manifest
├── README.md                # This file
│
├── data/                    # Auto-created by main.py on first run
│   ├── dataset_original.csv # Raw source file (Kaggle download OR simulated)
│   └── dataset_cleaned.csv  # Pipeline-cleaned output
│
└── outputs/                 # Auto-created by main.py on first run
    ├── plot1_boxplot_gender_scores.png      # Static Plot 1
    ├── plot2_histogram_female_bach.png      # Static Plot 2
    ├── plot3_scatter_experience_score.png   # Static Plot 3
    ├── animation1_epoch_scatter.html        # Animated Plot 1 (standalone)
    └── animation2_epoch_bar_metrics.html    # Animated Plot 2 (standalone)
```

---

## System Requirements

| Requirement | Minimum Version |
|---|---|
| Python | 3.10+ |
| Operating System | Windows 10 / macOS 12 / Ubuntu 20.04 |
| RAM | 4 GB recommended |
| Storage | ~200 MB (including Python environment) |

---

## Setup & Installation

### Step 1 — Clone the Repository

```bash
git clone https://github.com/<your-username>/EDS_TUPM251298_Lapitan.git
cd EDS_TUPM251298_Lapitan
```

### Step 2 — Create a Python Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs the exact pinned versions:
- `numpy==1.26.4`
- `pandas==2.2.2`
- `plotly==5.22.0`
- `kaleido==0.2.1` ← critical for headless PNG export without a browser
- `scipy==1.13.0`

> Important — kaleido pinning: `kaleido==0.2.1` is the last stable release that exports Plotly figures to PNG without requiring a live Chromium/browser process. Newer versions of kaleido (`>=0.2.2`) introduced a subprocess architecture that can hang in headless VSCode terminals. Do not upgrade kaleido unless you have tested the newer version in your specific environment.

---

## Dataset Setup

### Option A — Use the Built-in Simulator (Zero Configuration)

Simply run `main.py` without placing any file in `data/`. The pipeline will detect the missing file and automatically generate a realistic 2,000-record simulation dataset covering all required columns: `screening_score`, `shortlisted`, `gender`, `education_level`, `age`, `experience_years`, and `epoch`. The simulated data is written to `data/dataset_original.csv` and reused on all subsequent runs.

### Option B — Use the Official Kaggle Dataset

1. Visit [https://www.kaggle.com](https://www.kaggle.com) and search for **"Algorithmic Bias Dataset"**.
2. Download the dataset CSV file.
3. Rename it to `dataset_original.csv`.
4. Place it inside the `data/` folder:
   ```
   data/dataset_original.csv
   ```
5. Ensure the CSV contains the following column names (case-insensitive; the pipeline normalises headers automatically):
   - `screening_score`, `shortlisted`, `gender`, `education_level`, `age`, `experience_years`, `epoch`

---

## Running the Pipeline

```bash
python main.py
```

Expected console output sequence:

```
======================================================================
  AIP-03: Confidence Calibration — EDS Pipeline
  Student : Mher Andrei B. Lapitan | TUPM-25-1298
  Filter  : Female applicants × Bachelor's Degree
======================================================================
[INGESTION] Loaded 'data/dataset_original.csv' — 2,000 rows × 7 columns.

[CLEANING] Starting data hygiene pipeline …
  • Duplicates removed : 60
  • Missing values imputed : 70
  • Clean dataset size : 1,940 rows
  • Cleaned dataset saved → data/dataset_cleaned.csv
  • Subpopulation (Female + Bachelor's Degree): ~450 records

[ANALYTICS] — Full Dataset (n=1,940)
  ...

[ANALYTICS] — Female / Bachelor's Deg (n=~450)
  ...

[STATIC PLOTS] Generating 3 static PNG figures …
  • Plot 1 saved → outputs/plot1_boxplot_gender_scores.png
  • Plot 2 saved → outputs/plot2_histogram_female_bach.png
  • Plot 3 saved → outputs/plot3_scatter_experience_score.png

[ANIMATED PLOTS] Generating 2 animated HTML figures …
  • Animation 1 saved → outputs/animation1_epoch_scatter.html
  • Animation 2 saved → outputs/animation2_epoch_bar_metrics.html

======================================================================
  PIPELINE COMPLETE
======================================================================
```

---

## Output Files

| File | Type | Description |
|---|---|---|
| `data/dataset_cleaned.csv` | CSV | Deduplicated, imputed, type-corrected dataset |
| `plot1_boxplot_gender_scores.png` | PNG (static) | Box plot — score distribution across all gender groups |
| `plot2_histogram_female_bach.png` | PNG (static) | Histogram — score distribution for the filtered subpopulation |
| `plot3_scatter_experience_score.png` | PNG (static) | Scatter — experience vs. score, coloured by shortlisted status |
| `animation1_epoch_scatter.html` | HTML (animated) | Epoch-by-epoch scatter of score vs. experience |
| `animation2_epoch_bar_metrics.html` | HTML (animated) | Animated bar chart of mean score and shortlist rate per epoch |

Open any `.html` file directly in a web browser (double-click). No internet connection is required after the initial `plotly.js` CDN load is cached.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `kaleido` PNG export hangs | Downgrade: `pip install kaleido==0.2.1` |
| `ModuleNotFoundError` | Activate your venv and re-run `pip install -r requirements.txt` |
| No records in subpopulation filter | Ensure `gender` column contains the exact value `"Female"` and `education_level` contains `"Bachelor's Degree"` (case-insensitive matching is applied automatically) |
| VSCode terminal freezes on plots | Confirm no `fig.show()` calls exist — all outputs use `write_image()` or `write_html()` |

---

## GitHub Repository Naming Convention

Per course submission requirements, the repository must be named:

```
EDS_TUPM251298_Lapitan
```
---

## License

This project is submitted as an academic deliverable for Computer Programming 1, AY 2026, Department of Electronics Engineering, Technological University of the Philippines, Manila. All rights reserved by the student author.