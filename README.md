# 🦉 Zippto Night Owl: Are Late-Night Orders Making or Losing Money?

**India AI Open · Round 2 · Data Analyst (Gen AI · Build)**

> **Bottom line (CFO Decision: Fix, Don't Kill):** Night orders (00:00–04:00 IST) lose **-₹21.52/order (-₹6.32L over 8 weeks)** — *not* because demand is bad, but because of **₹2,300/store-night fixed overhead (₹70.23/order)** and a **₹0 free-delivery subsidy whose lift collapsed from +36.6% (W9) to 0.0% (W16)**. Ending free delivery and consolidating Gurugram & Hyderabad (4 → 2 night stores) flips Night Owl **profitable (+₹0.88L to +₹3.09L per 8 weeks, a ₹9.41L swing vs status quo)**.

---

## 📦 Key Deliverables

| Deliverable | Path |
|---|---|
| **1-Page CFO Memo (PDF)** | [`docs/CFO_Memo.pdf`](docs/CFO_Memo.pdf) |
| **Full Report — M1 to M7 + Bonus (PDF)** | [`docs/Zippto_Night_Owl_Report.pdf`](docs/Zippto_Night_Owl_Report.pdf) |
| **Standalone DuckDB SQL (12 Questions)** | [`sql/12_questions.sql`](sql/12_questions.sql) |
| **Interactive Dashboard + "Ask the Data" Chat** | [`app.py`](app.py) (`streamlit run app.py`) |
| **Reproducible Data Cleaning & DuckDB Pipeline** | [`src/clean_data.py`](src/clean_data.py) |
| **Econometrics, Forecast & Chart Generator** | [`src/run_analysis.py`](src/run_analysis.py) |
| **Extra Validation Stress-Tests (Trial/Repeat, City/Promo, DiD Pre-Trends, Forecast Backtest)** | [`src/advanced_validation.py`](src/advanced_validation.py) |
| **Report PDF Generator** | [`src/build_reports.py`](src/build_reports.py) |

---

## ✅ The 12 Business Questions (DuckDB SQL ≡ pandas)

*Definitions: **Night** = 00:00–03:59:59 IST · **Since launch** = ≥ 28 Sep 2026 00:00 IST (W9–W16) · **Cleaned delivered orders** · **Net revenue** = 22% × (GMV − discount) + delivery fee.*

| # | Question | Answer |
|---:|---|---|
| **1** | Delivered orders after cleaning (all 16 weeks) | **316,981** |
| **2** | Net GMV (GMV − refunds) by city since launch, ranked | **1.** Bengaluru ₹3,21,23,771.74 · **2.** Mumbai ₹2,91,64,027.49 · **3.** Gurugram ₹1,70,17,372.66 · **4.** Hyderabad ₹1,68,15,852.52 |
| **3** | Share of orders since launch that are night (%) | **16.89%** (29,343 of 173,726) |
| **4** | Average order value (GMV): night vs day since launch | Night **₹475.08** · Day **₹575.30** |
| **5** | On-time % (delivered ≤ promised): night vs day | Night **80.31%** · Day **66.58%** |
| **6** | Contribution margin / order: night vs day | Night **-₹21.52** (-₹24.36 ref-adj) · Day **+₹97.17** (+₹94.88 ref-adj) |
| **7** | City with most negative CM per night order | **Hyderabad (-₹52.14/order)** (GUR -₹50.65, MUM -₹9.41, BLR -₹1.77) |
| **8** | Night repeat rate (≥ 2 night orders since launch) | **85.72%** (7,687 of 8,968 night customers) |
| **9** | Refund rate (refunded GMV / GMV): night vs day | Night **2.72%** (4.62% orders) · Day **1.81%** (2.99% orders) |
| **10** | Duplicate order rows removed | **3,702** (340,249 raw − 336,547 unique `order_id`) |
| **11** | Raw rows with timestamps stamped in UTC | **102,224** (`source_system = 'legacy_pos'` ≡ trailing `'Z'`) |
| **12** | Experiment: night orders / assigned user & % lift | Control **0.6501** · Free delivery **0.7467** · Lift **+14.85%** (95% boot CI: `[+9.99%, +19.51%]`) |

Full reproducible DuckDB SQL queries for every row are in [`sql/12_questions.sql`](sql/12_questions.sql).

---

## 🧹 M1 · Data Quality Highlights

- **3,702 duplicate `order_id` rows** (naive `df.drop_duplicates()` catches only **1,133** because 2,569 pairs differ in `city` and/or UTC/IST `source_system`!). After normalizing city & timestamps, **0 field conflicts remain**.
- **102,224 UTC-stamped rows** (`legacy_pos`): forgetting to convert UTC → IST flips **15,602 orders** between night & day and **171 orders** across the launch boundary.
- **102,359 rows with non-canonical city spellings** (13 variants → 4 canonical names, 0 mismatches vs `stores.csv` / `riders.csv`).
- **900 post-dedup QA test orders** (917 raw incl. 17 dupes; `is_test=True`, `C_TEST_QA`, ₹1 GMV; eliminates all 160 `discount > GMV` rows).
- **10,005 negative refund rows (`-R`)**: stamped **exactly +6.0 hours** after the order. Joining by `base_order_id` prevents **4,303 refunds (43%)** from flipping between night and day.

---

## 📊 Key Visuals

### Unit Economics Waterfall (M2)
![Contribution Margin Waterfall](outputs/charts/01_cm_waterfall.png)

### Experiment Novelty Decay (M4)
![Experiment Novelty Decay](outputs/charts/04_experiment_novelty.png)

### Strategic Scenarios (M6)
![CFO Strategic Scenarios](outputs/charts/06_cfo_scenarios.png)

---

## 🚀 Reproduce Locally

```bash
# 1. Install dependencies
python -m venv .venv
.venv\Scripts\activate      # or: source .venv/bin/activate
pip install -r requirements.txt

# 2. Download the Zippto Night Owl v1.1 dataset into data/
#    (orders.csv, customers.csv, stores.csv, riders.csv,
#     experiment_assignment.csv, cost_sheet.json, cost_rider_by_hour.csv)

# 3. Run pipeline (cleaning -> DuckDB/Parquet -> analysis/charts -> PDFs)
python src/clean_data.py
python src/run_analysis.py
python src/advanced_validation.py
python src/build_reports.py

# 4. Launch interactive dashboard (+ "Ask the Data" SQL chat)
streamlit run app.py
```

*Note: Cleaned Parquet tables (`data/processed/*.parquet`) and computed outputs (`outputs/`) are included in the repository so `streamlit run app.py` runs immediately without downloading raw `orders.csv`.*
