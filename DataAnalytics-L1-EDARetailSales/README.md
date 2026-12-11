# Retail Sales Data — Exploratory Data Analysis (EDA)

**Organization:** Oasis Infobyte (Data Analytics Internship)  
**Track:** Data Analytics | **Level:** 1 | **Task:** 1  
**Dataset:** `data/retail_sales_dataset.csv` (`1,000` transactions | `2023-01-01` to `2024-01-01`)

---

## 1. Objective

Perform a complete, structured, and insight-driven Exploratory Data Analysis (EDA) on real retail sales data to uncover:
- Data quality, completeness, and structural integrity
- Descriptive statistics (mean, median, mode, standard deviation) across numerical fields
- Monthly and quarterly revenue trends, including seasonal peaks and troughs
- Customer demographic patterns across age groups and gender
- Product category performance (and transparent documentation of item-level schema limitations)
- Statistical correlations between numerical features using a Seaborn heatmap
- Non-obvious behavioural and operational drivers (price-tier revenue concentration, day-of-week demand, and age-category affinity)
- Specific, actionable business recommendations grounded in observed metrics

---

## 2. Project Structure

```text
DataAnalytics-L1-EDARetailSales/
├── data/
│   └── retail_sales_dataset.csv          # Raw retail sales dataset (1,000 rows x 9 columns)
├── notebooks/
│   └── retail_sales_eda.ipynb            # Executed EDA notebook with inline outputs & observations
├── output/                               # Exported summary CSV tables & charts
│   ├── data_quality_summary.csv
│   ├── descriptive_statistics.csv
│   ├── monthly_sales_summary.csv
│   ├── quarterly_sales_summary.csv
│   ├── demographics_summary_age.csv
│   ├── demographics_summary_gender.csv
│   ├── category_performance.csv
│   ├── category_price_point_counts.csv
│   ├── correlation_matrix.csv
│   ├── price_tier_summary.csv
│   ├── weekday_sales_summary.csv
│   ├── age_category_revenue.csv
│   └── 01..06_*.png                      # Exported analytical charts
├── screenshots/                          # High-resolution chart exports for portfolio preview
│   ├── 01_monthly_quarterly_sales_trends.png
│   ├── 02_customer_demographics.png
│   ├── 03_category_performance.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_price_tier_and_weekday_insights.png
│   └── 06_age_group_category_heatmap.png
├── README.md                             # Project documentation & key findings
└── requirements.txt                      # Python dependencies
```

---

## 3. Tools & Technologies

- **Language:** Python 3.12
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook (`nbconvert` / `ipykernel`)

---

## 4. Methodology

1. **Data Loading & Quality Audit:** Loaded `data/retail_sales_dataset.csv`, inspected head/tail records, shape (`1,000 x 9`), `dtypes`, missing values (`0`), duplicate rows (`0`), identifier uniqueness (`1,000` transactions / `1,000` customers), and arithmetic validation (`Quantity * Price per Unit == Total Amount` verified for 100% of rows).
2. **Descriptive Statistics:** Calculated mean, median, mode, standard deviation, min, quartiles, and max for all numerical columns.
3. **Time Series Trend Analysis:** Parsed `Date` to `datetime`, aggregated monthly and quarterly revenue, plotted dual line charts, and separated complete 2023 periods from the partial `2024-01-01` boundary (2 transactions, `$1,530`).
4. **Customer Demographic Analysis:** Segmented customers into five age brackets (`18-25`, `26-35`, `36-45`, `46-55`, `56-64`) and compared gender count, revenue share, and average order value (AOV).
5. **Product Category Performance:** Evaluated revenue, units sold, transaction count, and discrete price points across `Electronics`, `Clothing`, and `Beauty`. *Note: Because the CSV does not contain a `Product Name` or `Product ID`/`SKU` column, an item-level Top 10 products list is unsupported and intentionally omitted.*
6. **Correlation Analysis:** Computed Pearson correlations across analytical numerical features (`Age`, `Quantity`, `Price per Unit`, `Total Amount`) and visualized them using an annotated Seaborn heatmap.
7. **Deep-Dive Visualizations:** Added two multi-dimensional views examining (a) **High-Ticket (`$300–$500`) vs. Low/Mid-Tier (`$25–$50`) revenue concentration** alongside **day-of-week sales**, and (b) an **Age Group × Product Category revenue heatmap**.
8. **Business Recommendations:** Derived four concrete, metric-backed operational and marketing actions.

---

## 5. Key Results & Insights

- **Portfolio Totals & Data Health:** **$456,000** total revenue across **1,000** transactions and **2,514** units sold, with **0 missing values** and **0 duplicates**.
- **Descriptive Skewness:** `Total Amount` averages **$456.00** (`SD = $560.00`), far above its median (**$135.00**) and mode (**$50.00**), driven by discrete unit pricing (`$25, $30, $50, $300, $500`).
- **Monthly & Quarterly Trends (Complete 2023 Periods):**
  - **Peak Month:** **May 2023** (**$53,150**, 105 txns) | **Lowest Full Month:** **September 2023** (**$23,620**, 65 txns — a 55.6% drop).
  - **Peak Quarter:** **2023 Q4** (**$126,190**, 265 txns) | **Lowest Full Quarter:** **2023 Q3** (**$96,045**, 231 txns).
  - *(Boundary note: `2024-01` / `2024Q1` reflects only 1 day of data on `2024-01-01` with 2 transactions totaling `$1,530`.)*
- **Demographics:**
  - **Gender Parity:** Female shoppers (`51.0%`, **$232,840**, AOV **$456.55**) and Male shoppers (`49.0%`, **$223,160**, AOV **$455.43**) spend nearly equally.
  - **Age Effect:** **46–55** generates the highest total revenue (**$100,690**, 229 txns), while **18–25** posts the highest AOV (**$500.30**), tapering down to **$412.36** for **56–64**.
- **Product Categories:** Revenue is closely balanced across **Electronics** (**$156,905**, `34.41%`), **Clothing** (**$155,580**, `34.12%`, highest volume at `894` units), and **Beauty** (**$143,515**, `31.47%`, highest AOV at **$467.48**).
- **Correlations:** `Price per Unit` strongly drives `Total Amount` (**r = +0.85**), followed by `Quantity` (**r = +0.37**), whereas `Age` shows near-zero linear correlation with spend (**r = -0.06**).
- **Non-Obvious Insights:**
  - **High-Ticket Concentration:** Items priced at `$300–$500` represent **39.6%** of orders (`396`) but generate **88.4% ($402,900)** of total revenue (`AOV = $1,017.42` vs. `$87.91` for `$25–$50` items).
  - **Weekend Lift:** **Saturday** peaks at **$78,815** (`AOV = $525.43`), whereas **Thursday** is the slowest day at **$53,835** (`46.4%` swing).
  - **Cohort Affinity:** **26–35** leads Clothing (**$39,975**); **56–64** Beauty spend drops sharply (**$17,870**) while Electronics remains strong (**$33,480**).

---

## 6. Visualizations Preview

### Monthly & Quarterly Sales Trends
![Monthly and Quarterly Sales Trends](screenshots/01_monthly_quarterly_sales_trends.png)

### Customer Demographics (Age & Gender)
![Customer Demographics](screenshots/02_customer_demographics.png)

### Product Category Performance
![Product Category Performance](screenshots/03_category_performance.png)

### Numerical Correlation Heatmap
![Correlation Heatmap](screenshots/04_correlation_heatmap.png)

### Price-Tier Concentration & Day-of-Week Sales
![Price Tier and Weekday Insights](screenshots/05_price_tier_and_weekday_insights.png)

### Age Group × Product Category Revenue Heatmap
![Age Group Category Heatmap](screenshots/06_age_group_category_heatmap.png)

---

## 7. Business Recommendations & Conclusions

1. **Prioritize High-Ticket (`$300–$500`) Conversion & Accessory Cross-Selling:** Protect stock and offer financing/bundles pairing `$25–$50` add-ons with flagship items to lift order value among the `60.4%` of low/mid-tier transactions.
2. **Smooth September & Thursday Demand Troughs:** Deploy late-summer Q3 campaigns and mid-week Thursday flash incentives to capture incremental traffic without discounting peak Saturday demand.
3. **Tailor Category Campaigns by Age Affinity:** Target Clothing campaigns toward **26–35** shoppers, Electronics toward **36–64** cohorts, and introductory/retention Beauty offers toward **18–25** (highest AOV) and **56–64** (under-indexed in Beauty).
4. **Upgrade Data Capture for SKU & Repeat-Purchase Tracking:** Add `Product ID` / `Product Name` and persistent multi-transaction customer tracking to enable item-level Top-10 rankings and Customer Lifetime Value (CLV) modelling.

---

## 8. How to Run

1. **Navigate to the project directory:**
   ```bash
   cd DataAnalytics-L1-EDARetailSales
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run or execute the Jupyter Notebook:**
   ```bash
   jupyter notebook notebooks/retail_sales_eda.ipynb
   ```
   Or execute headlessly:
   ```bash
   python -m nbconvert --to notebook --execute --inplace notebooks/retail_sales_eda.ipynb
   ```
