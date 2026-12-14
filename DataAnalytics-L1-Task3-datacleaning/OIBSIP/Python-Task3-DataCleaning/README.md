# OASIS INFOBYTE Internship – Task 3: Data Cleaning and Preprocessing

## Project Overview
This project implements a complete, reproducible **Data Cleaning and Preprocessing** pipeline on a deliberately messy Titanic passenger dataset for the **OASIS INFOBYTE Data Analytics Internship (Level 1 – Task 3)**. It demonstrates systematic data auditing, multi-level duplicate verification, schema and text standardization, column-specific missing value imputation, IQR-based outlier analysis, strict data type enforcement, and before-vs-after quality validation.

---

## Internship Task Details
- **Organization:** Oasis Infobyte (OIBSIP)
- **Role Track:** Data Analytics Internship (Level 1)
- **Task:** Task 3 – Cleaning Data
- **Project Name:** Data Cleaning and Preprocessing

---

## Objective
Transform a raw, structurally inconsistent dataset (`dataset/original_titanic_dataset.csv`) into a clean, complete, and analysis-ready dataset (`output/cleaned_titanic_dataset.csv`) without modifying the original source file or fabricating/deleting legitimate passenger records.

---

## Dataset Information & Source
- **Source Repository:** [`tgvp/Applied-Programming-AI` (`raw/messy_titanic.csv`)](https://github.com/tgvp/Applied-Programming-AI/blob/main/raw/messy_titanic.csv)
- **Raw Local File:** `dataset/original_titanic_dataset.csv` (preserved untouched)
- **Dimensions (Raw):** `891` rows × `13` columns (`;` semicolon-delimited)
- **Observed Data Quality Issues in Raw Data:**
  - Non-standard semicolon (`;`) delimiter and redundant `Unnamed: 0` exported index column
  - Misspelled header (`dreck` instead of `deck`) and inconsistent casing (`passengerId` vs `snake_case`)
  - `912` total missing cells (`dreck`: 688, `age`: 177, `fare`: 45, `embark_town`: 2)
  - `170` `fare` records stored with a `" USD"` text suffix, forcing the entire column to `object` dtype
  - Inconsistent categorical capitalization in `sex` (`"Male"` vs `"female"`, 314 lowercase entries)
  - Numeric outliers in `fare` (up to `512.3292` USD, plus `14` zero-fare entries), `age` (`0.42`–`80.0`), `sibsp` (`0`–`8`), and `parch` (`0`–`6`)

---

## Technologies Used
- **Python 3.12**
- **Pandas (`2.2.3`)** – Data loading, auditing, imputation, standardization, and type enforcement
- **NumPy (`2.4.6`)** – Numerical computations and quantile bounds
- **Matplotlib (`3.11.1`)** & **Seaborn (`0.13.2`)** – Data quality and distribution visualizations
- **Jupyter Notebook / JupyterLab (`4.6.7`)** – Interactive narrative and reproducible execution

---

## Data Cleaning Steps

### 1. Data Quality Audit (`reports/Data_Quality_Report.csv`)
Audited all 13 raw columns for row/column counts, null counts & percentages, data types, unique values, descriptive statistics (`min`, `max`, `mean`, `median`, `std`), and anomaly flags.

### 2. Duplicate Removal Details
Checked multiple levels of duplication before dropping any rows:
- **Exact full-row duplicates:** `0`
- **Duplicates excluding `Unnamed: 0`:** `0`
- **Duplicate `passengerId` values:** `0`
- **Shared `name` values:** `14` shared names across `28` rows (e.g., *Aaron Smith*, *Michael Smith*), verified via unique `passengerId`, different `age`, `pclass`, and `fare` values to represent **distinct passengers**.
- **Identical feature profiles:** `88` rows share `(survived, pclass, sex, age, sibsp, parch, fare, embark_town)` due to group/family tickets or 3rd-class passengers with missing age, each carrying a unique `passengerId`.
- **Action Taken:** Ran exact deduplication excluding synthetic index (`0` rows removed; all `891` valid passengers retained).

### 3. Standardization Methods
- Dropped redundant `Unnamed: 0` column.
- Renamed `dreck` → `deck` and `passengerId` → `passenger_id` for clean `snake_case` consistency.
- Stripped `" USD"` currency suffixes from `fare` and parsed to `float64`.
- Trimmed outer whitespace and collapsed repeated spaces across text columns.
- Standardized categorical capitalization (`sex` → `"Male"` / `"Female"`, `embark_town` → Title Case, `deck` → Uppercase).
- Verified no datetime columns exist in the manifest (`passenger_id` encodes the historical year `1912` as an alphanumeric ID).

### 4. Missing Value Handling Decisions
| Column | Missing Count | Strategy | Justification |
| :--- | :---: | :--- | :--- |
| `embark_town` | 2 (0.22%) | **Mode Imputation** (`"Southampton"`) | Preserves 2 valid 1st-class female survivor records without altering distribution. |
| `age` | 177 (19.87%) | **Group-wise Median** by `(pclass, sex)` | Right-skewed with infants/elderly; age correlates strongly with class and gender. |
| `fare` | 45 (5.05%) | **Group-wise Median** by `(pclass, embark_town)` | Heavily right-skewed (`max = 512.33`); global mean would inflate 3rd-class fares. |
| `deck` | 688 (77.22%) | **Explicit `"Unknown"` Category** | Preserves 1st-class deck signal while avoiding dropping 77% of rows or misapplying forward-fill to unordered passenger records. |

### 5. Outlier Detection Methods (IQR)
Applied Tukey's IQR bounds ($[Q_1 - 1.5 \times \text{IQR},\; Q_3 + 1.5 \times \text{IQR}]$) to `age`, `fare`, `sibsp`, and `parch`:
- **`age` (`33` IQR outliers > `57.75` after imputation, max `80.0`):** **Retained** — legitimate elderly and infant passengers.
- **`fare` (`113` IQR outliers > `65.23`, max `512.3292`):** **Retained** — verified 1st-class parlour suite fares (with a 99th-percentile Winsorization sensitivity check documented in the notebook).
- **`sibsp` (`46` > `2.5`, max `8`) & `parch` (`213` > `0.0` due to zero-inflated `IQR = 0`, max `6`):** **Retained** — real large families aboard the Titanic.

### 6. Data Type Correction
- `passenger_id`, `name` → `string`
- `survived`, `sibsp`, `parch` → `int64`
- `age`, `fare` → `float64`
- `adult_male` → `bool`
- `pclass` → ordered `category` (`[1, 2, 3]`)
- `sex`, `deck`, `embark_town` → `category`

---

## Before vs After Results

| Metric | Before Cleaning | After Cleaning | Change / Status |
| :--- | :--- | :--- | :--- |
| **Total Row Count** | `891` | `891` | All 891 valid passengers preserved |
| **Total Column Count** | `13` | `12` | `-1` redundant `Unnamed: 0` column removed |
| **Total Missing Values** | `912` | `0` | `-912` missing cells resolved (100% complete) |
| **Exact Duplicate Rows** | `0` | `0` | Verified 0 exact duplicates (shared names have unique IDs) |
| **Data Type Accuracy** | `7 / 13` columns | `12 / 12` columns (100%) | Fixed `fare`→`float64`, IDs→`string`, categories→`category` |
| **Text & Schema Defects** | `486` (170 `' USD'` fares, 314 `'female'`, 2 header defects) | `0` | Normalized casing, units, headers, and whitespace |
| **IQR Outliers (`age` + `fare`)** | `120` | `146` | Legitimate extremes retained (`age` IQR narrowed post-imputation) |

---

## Visualizations
All generated charts are saved under `screenshots/`:
- `01_missing_values_analysis.png` – Missingness breakdown & before/after null resolution
- `02_duplicate_records_summary.png` – Multi-granularity duplicate audit
- `03_outlier_detection_boxplots.png` – IQR outlier boxplots across numeric features
- `04_before_after_comparison.png` – Before vs After data quality defect comparison
- `05_cleaned_dataset_distributions.png` – Age, Fare, Survival Rate, and Embarkation distributions

---

## Project Folder Structure
```text
Python-Task3-DataCleaning/
│
├── dataset/
│   └── original_titanic_dataset.csv
│
├── output/
│   └── cleaned_titanic_dataset.csv
│
├── notebooks/
│   └── Data_Cleaning_Analysis.ipynb
│
├── reports/
│   └── Data_Quality_Report.csv
│
├── screenshots/
│   ├── 01_missing_values_analysis.png
│   ├── 02_duplicate_records_summary.png
│   ├── 03_outlier_detection_boxplots.png
│   ├── 04_before_after_comparison.png
│   └── 05_cleaned_dataset_distributions.png
│
├── src/
│   └── data_cleaning.py
│
├── README.md
└── requirements.txt
```

---

## Installation Instructions
```bash
# Navigate to the project folder
cd OIBSIP/Python-Task3-DataCleaning

# Create and activate a virtual environment (optional)
python -m venv .venv
.venv\Scripts\activate  # On Linux/macOS: source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## How to Run
### Option A: Run the Python Pipeline Script
```bash
python src/data_cleaning.py
```

### Option B: Run the Jupyter Notebook
```bash
jupyter lab notebooks/Data_Cleaning_Analysis.ipynb
```
Or execute headlessly:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Data_Cleaning_Analysis.ipynb
```

---

## Output File Details
- **Path:** `output/cleaned_titanic_dataset.csv`
- **Format:** Standard UTF-8 comma-separated CSV (`index=False`)
- **Shape:** `891` rows × `12` columns (`passenger_id, name, survived, pclass, sex, age, sibsp, parch, fare, adult_male, deck, embark_town`)
- **Completeness:** `0` missing values, `0` duplicate rows, verified reloadable via `pandas.read_csv()`.
