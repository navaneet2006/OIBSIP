# Customer Segmentation Analysis (RFM & K-Means Clustering)

**Oasis Infobyte Data Analytics Internship — Task 2**

---

## Project Objective

The objective of this project is to analyze e-commerce customer purchasing behaviour from the real **UCI Online Retail** transactional dataset using **RFM (Recency, Frequency, Monetary) Analysis** and **K-Means Clustering**. By grouping customers into data-driven segments and profiling their actual purchasing patterns, the business can replace generic promotions with targeted retention, upselling, win-back, and reactivation strategies.

---

## Dataset Description

- **Dataset:** UCI Machine Learning Repository — [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)
- **File Location:** `dataset/Online Retail.xlsx`
- **Coverage:** Transactions from `2010-12-01` to `2011-12-09` for a UK-based online giftware retailer (serving both retail and wholesale buyers).
- **Raw Dimensions:** `541,909` rows × `8` columns

| Column | Description | Data Type |
|---|---|---|
| `InvoiceNo` | 6-digit invoice identifier (prefix `C` = cancellation, `A` = bad-debt adjustment) | `object` |
| `StockCode` | Unique product item code | `object` |
| `Description` | Product name | `object` |
| `Quantity` | Units purchased per line item | `int64` |
| `InvoiceDate` | Date and timestamp of invoice generation | `datetime64[ns]` |
| `UnitPrice` | Price per unit in British Pounds (£) | `float64` |
| `CustomerID` | Unique 5-digit customer identifier | `float64` -> `int64` |
| `Country` | Customer's country of residence | `object` |

---

## Tools and Technologies

- **Python 3.12** (`3.12.9` verified)
- **Pandas** (`2.2.3`) & **NumPy** (`2.4.6`) — data cleaning, aggregation, RFM calculation, and log transformation
- **Scikit-learn** (`1.6.1`) — `StandardScaler` feature scaling, `KMeans` clustering, and `silhouette_score`
- **Matplotlib** (`3.11.1`) & **Seaborn** (`0.13.2`) — EDA charts, Elbow plot, cluster scatter plots, and segment comparisons
- **OpenPyXL** (`3.1.5`) — reading `Online Retail.xlsx`
- **Jupyter Notebook / nbconvert** — interactive analysis and reproducible execution

---

## Installation Instructions

1. Clone or open the project folder:
   ```bash
   cd "OASIS 2"
   ```
2. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Ensure the UCI Online Retail Excel file is placed at:
   ```text
   dataset/Online Retail.xlsx
   ```

---

## Project Folder Structure

```text
OASIS 2/
├── Customer_Segmentation_Analysis.ipynb   # Complete 17-section executed notebook
├── README.md                              # Project documentation
├── requirements.txt                       # Python package dependencies
├── dataset/
│   └── Online Retail.xlsx                 # Original UCI Online Retail dataset (unmodified)
├── outputs/
│   ├── elbow_method.png                   # WCSS Elbow curve (K = 2 to 10)
│   ├── recency_monetary.png               # Scatter plot: Recency vs. Monetary by segment
│   ├── frequency_monetary.png             # Scatter plot: Frequency vs. Monetary by segment
│   ├── cluster_distribution.png           # Customer count & percentage per cluster
│   ├── rfm_distribution.png               # Original vs. preprocessed RFM distributions
│   ├── monthly_revenue.png                # Monthly revenue trend (Dec 2010 – Dec 2011)
│   ├── revenue_distribution.png           # Invoice-level & customer-level revenue histograms
│   ├── top10_customers.png                # Top 10 revenue-generating customers
│   ├── quantity_distribution.png          # Purchase quantity & top countries breakdown
│   ├── cluster_comparison.png             # Segment comparison across RFM & revenue share
│   ├── rfm_customer_segments.csv          # All 4,338 customers with RFM & cluster labels
│   └── cluster_profile_summary.csv        # Cluster summary statistics table
└── screenshots/                           # Reserved for internship submission screenshots
```

---

## How to Run the Notebook

**Interactive mode (Jupyter Lab / Notebook):**
```bash
jupyter notebook Customer_Segmentation_Analysis.ipynb
```
Then click **Kernel -> Restart & Run All**.

**Headless execution (re-run and update notebook in place):**
```bash
jupyter nbconvert --to notebook --execute --inplace Customer_Segmentation_Analysis.ipynb
```

---

## Data Cleaning Process

The original Excel file is left untouched (`df_raw` copied into `df_clean`). Key steps:

1. **Remove Exact Duplicates:** Dropped `5,268` duplicate rows (`541,909` -> `536,641`).
2. **Handle Missing `CustomerID`:** Dropped `135,037` rows lacking `CustomerID` (`536,641` -> `401,604`), as customer-level segmentation requires customer attribution.
3. **Parse Dates & Clean Strings:** Stripped whitespace from text columns and safely converted `InvoiceDate` with `pd.to_datetime(..., errors="coerce")`.
4. **Remove Cancelled & Adjustment Invoices:** Filtered out `InvoiceNo` values starting with `C` (cancellations) or `A` (adjustments) (`401,604` -> `392,732`).
5. **Remove Non-Positive Quantity & UnitPrice:** Retained strictly `Quantity > 0` and `UnitPrice > 0` (`392,732` -> `392,692`).
6. **Cast IDs & Compute Line Revenue:** Cast `CustomerID` to `int` and added `TotalPrice = Quantity * UnitPrice`.

**Cleaned Dataset Result:** `392,692` rows, `0` missing values, `4,338` unique customers, `18,532` unique invoices.

---

## EDA Explanation

Core KPIs computed on the cleaned dataset (distinguishing transaction-level vs. customer-level metrics):

- **Total Revenue:** `£8,887,208.89` ($\sum \text{Quantity} \times \text{UnitPrice}$)
- **Total Customers:** `4,338` unique `CustomerID`s
- **Total Transactions:** `18,532` unique `InvoiceNo`s
- **Average Purchase Value (Transaction AOV):** `£479.56` ($\text{Total Revenue} / \text{Total Transactions}$; median invoice `£302.57`)
- **Purchase Frequency:** `4.27` orders per customer ($\text{Total Transactions} / \text{Total Customers}$; median `2` orders)
- **Historical CLV Proxy:** `£2,048.69` per customer ($\text{AOV} \times \text{Purchase Frequency}$; median customer spend `£668.57`)
- **Repeat vs. One-Time Buyers:** `65.6%` (`2,845`) repeat buyers vs. `34.4%` (`1,493`) one-time buyers; **United Kingdom** drives `82.0%` of revenue.

---

## RFM Analysis

Aggregated cleaned transactions per `CustomerID` relative to snapshot date `2011-12-10 12:50:00` (`max(InvoiceDate) + 1 day`):

- **Recency:** Days elapsed since the customer's most recent invoice (`min = 1`, `median = 51`, `mean = 92.54`, `max = 374`).
- **Frequency:** Count of unique invoices per customer (`min = 1`, `median = 2`, `mean = 4.27`, `max = 209`).
- **Monetary:** Total spend $\sum (\text{Quantity} \times \text{UnitPrice})$ per customer (`min = £3.75`, `median = £668.57`, `mean = £2,048.69`, `max = £280,206.02`).

---

## Preprocessing & StandardScaler Explanation

1. **Outlier Handling & Skewness Reduction:** Raw `Frequency` (skewness `12.07`) and `Monetary` (skewness `19.34`) are heavily right-skewed due to large wholesale accounts. To prevent extreme values from distorting centroids while keeping all `4,338` customers in the segmentation, we applied `1.5 × IQR` Winsorization (capping) and `np.log1p()` on a modeling copy (`Recency` skew -> `-0.39`, `Frequency` skew -> `0.59`, `Monetary` skew -> `-0.22`). Original unscaled RFM values were preserved in `rfm_df` for profiling.
2. **Why `StandardScaler` is Necessary:** K-Means uses **Euclidean distance**. Without standardization (`mean = 0`, `std = 1`), features with larger numeric ranges or variance would dominate distance computations. `StandardScaler` ensures `Recency`, `Frequency`, and `Monetary` contribute equally.

---

## Elbow Method

We evaluated `KMeans(init="k-means++", n_init=10, random_state=42)` across `K = 2` to `10`:

| K | WCSS (Inertia) | WCSS Drop | Silhouette Score |
|---:|---:|---:|---:|
| 2 | 6,069.37 | — | 0.4443 |
| 3 | 4,584.43 | 1,484.94 | 0.3358 |
| **4** | **3,629.08** | **955.35** | **0.3480** |
| 5 | 3,086.31 | 542.77 | 0.3079 |
| 6 | 2,640.43 | 445.88 | 0.3206 |
| 7 | 2,380.19 | 260.24 | 0.2905 |
| 8 | 2,194.85 | 185.34 | 0.2856 |
| 9 | 2,016.15 | 178.70 | 0.2848 |
| 10 | 1,861.59 | 154.56 | 0.2852 |

**Selected Optimal K = 4:** The steep decline in WCSS from `K=2 -> 3 -> 4` noticeably flattens at `K >= 5`, forming a clear elbow at `K = 4` alongside a local Silhouette Score peak (`0.3480`).

---

## K-Means Clustering & Customer Segments

Every one of the `4,338` customers was assigned to a unique cluster (`0–3`) and profiled using **original unscaled RFM means**:

| Cluster | Segment Name | Customers | Customer Share | Mean Recency | Mean Frequency | Mean Monetary | Revenue Share |
|---:|---|---:|---:|---:|---:|---:|---:|
| **3** | **Champions** | 1,030 | 23.7% | 16.3 days | 11.25 | £6,235.46 | **72.3%** |
| **1** | **Potential Loyalists** | 815 | 18.8% | 21.1 days | 1.92 | £473.30 | 4.3% |
| **2** | **At-Risk Customers** | 1,140 | 26.3% | 93.2 days | 3.29 | £1,487.75 | **19.1%** |
| **0** | **Hibernating Customers** | 1,353 | 31.2% | 193.0 days | 1.21 | £283.00 | 4.3% |

---

## Visualizations

All charts are exported at 300 DPI inside `outputs/`:
- `outputs/elbow_method.png` — WCSS curve with annotated `K = 4` elbow point.
- `outputs/recency_monetary.png` — Cluster scatter plot of Recency vs. Monetary (log currency axis).
- `outputs/frequency_monetary.png` — Cluster scatter plot of Frequency vs. Monetary (log axes).
- `outputs/cluster_distribution.png` — Bar chart showing cluster numbers, customer counts, and percentages.
- `outputs/rfm_distribution.png` — Pre- and post-transformation RFM histograms.
- `outputs/monthly_revenue.png` — Monthly revenue trend highlighting Q4 holiday surge and partial Dec 2011 window.
- `outputs/revenue_distribution.png`, `outputs/top10_customers.png`, `outputs/quantity_distribution.png`, and `outputs/cluster_comparison.png`.

---

## Business Insights

1. **Strong Pareto Revenue Concentration:** `23.7%` of customers (**Champions**) generate **`72.3%` (`£6.42M`)** of total revenue.
2. **High-Value Win-Back Pool:** **At-Risk Customers** (`26.3%`) generate **`19.1%` (`£1.70M`)** of revenue and previously averaged `3.29` orders, but haven't bought in ~`93` days.
3. **Fresh Growth Pipeline:** **Potential Loyalists** (`18.8%`) purchased recently (~`21` days) and represent prime candidates for second/third-order conversion.
4. **Low-Yield Dormant Tail:** **Hibernating Customers** (`31.2%` of headcount) contribute only `4.3%` of revenue (`£283` average spend).

---

## Marketing Recommendations

- **Champions (Priority 1 — Retain & Reward):** VIP loyalty perks, early seasonal collection access, volume rebates, and B2B/customer referral programs.
- **At-Risk Customers (Priority 2 — Urgent Win-Back):** Automated 60/90-day win-back emails, personalized complementary product recommendations, and time-bound 10%–15% comeback vouchers.
- **Potential Loyalists (Priority 3 — Nurture & Upsell):** Post-purchase cross-sell nudges within 14–21 days, bonus loyalty points for a 3rd purchase, and free-shipping basket thresholds.
- **Hibernating Customers (Priority 4 — Automated Reactivation):** Low-cost seasonal Q4/clearance blasts and list suppression for non-responders to protect email deliverability.

---

## Conclusion

Combining thorough data hygiene, skewed-distribution preprocessing (`IQR capping + log1p + StandardScaler`), Elbow-guided K-Means clustering (`K=4`), and unscaled RFM profiling reveals four distinct, actionable customer personas across `4,338` customers—giving the business a clear roadmap to protect `72.3%` of revenue in **Champions** while recovering **At-Risk** regulars and nurturing **Potential Loyalists**.
