# CLAUDE.md — COM747 Data Science Project
## Online Retail II | Customer Segmentation & Churn Prediction

---

## Project Overview

**Module:** COM747 Data Science and Machine Learning  
**University:** Ulster University  
**Submission deadline:** Friday 1st May 2026, 12pm UK time  
**Dataset:** Online Retail II (UCI Repository)  
**Language:** Python 3  

**Project aim:** To apply a full data science lifecycle (CRISP-DM) to the 
Online Retail II dataset, performing customer segmentation via RFM analysis 
and K-Means clustering, churn prediction using Random Forest vs Logistic 
Regression, and association rule mining via Apriori. Results will be written 
up in an IEEE-format research paper.

---

## Folder Structure

```
com747_project/
├── CLAUDE.md                  ← You are here
├── requirements.txt           ← Python dependencies
├── data/
│   ├── raw/
│   │   └── online_retail_II.xlsx    ← Original dataset (DO NOT MODIFY)
│   └── processed/
│       ├── cleaned.csv              ← Output of 01_load_clean.py
│       ├── rfm.csv                  ← Output of 03_rfm.py
│       └── rfm_clustered.csv        ← Output of 04_clustering.py
├── src/
│   ├── 01_load_clean.py       ← Phase 1: Load and clean data
│   ├── 02_eda.py              ← Phase 2: Exploratory data analysis
│   ├── 03_rfm.py              ← Phase 3: RFM feature engineering
│   ├── 04_clustering.py       ← Phase 4: K-Means + DBSCAN
│   ├── 05_churn_model.py      ← Phase 5: Churn prediction models
│   └── 06_apriori.py          ← Phase 6: Market basket analysis
├── outputs/
│   ├── figures/               ← All plots saved as .png here
│   └── results/               ← Model metrics, tables saved as .csv here
└── progress.md                ← Session progress tracker
```

---

## Dataset Facts

- **Source:** https://archive.uci.edu/dataset/502/online+retail+ii
- **Size:** ~1 million rows across 2 sheets (Year 2009-2010, Year 2010-2011)
- **Columns:** InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country
- **Known issues:**
  - ~25% of rows have missing CustomerID — these are DROPPED (documented decision)
  - Cancelled invoices start with "C" — these are REMOVED
  - Some rows have negative Quantity (returns) — REMOVED
  - Some rows have zero or negative UnitPrice — REMOVED
- **After cleaning estimated size:** ~700,000 rows
- **Unique customers (estimated):** ~4,000–5,000

---

## Python Environment

**Python version:** 3.8+  
**Key packages:**
- `pandas` — data manipulation
- `numpy` — numerical operations
- `matplotlib`, `seaborn` — visualisation
- `scikit-learn` — ML models, preprocessing, metrics
- `mlxtend` — Apriori algorithm
- `openpyxl` — reading .xlsx files
- `scipy` — statistical analysis

**Install all:** `pip install -r requirements.txt`

---

## Coding Conventions

Follow these in every script:

1. **File header** — every script starts with:
```python
"""
Script: XX_script_name.py
Purpose: One sentence describing what this script does
Author: [Your Name]
Date: [Date]
"""
```

2. **Section comments** — use clear section headers:
```python
# ============================================================
# SECTION 1: Load Data
# ============================================================
```

3. **Function docstrings** — every function must have one:
```python
def calculate_rfm(df, snapshot_date):
    """
    Calculate RFM scores per customer.
    
    Args:
        df (pd.DataFrame): Cleaned transaction data
        snapshot_date (datetime): Reference date for recency calculation
    
    Returns:
        pd.DataFrame: Customer-level RFM table
    """
```

4. **Save outputs** — every script saves its outputs before ending:
   - Processed data → `data/processed/`
   - Figures → `outputs/figures/` as `.png`
   - Results/metrics → `outputs/results/` as `.csv`

5. **Random state** — always use `random_state=42` for reproducibility

6. **No hardcoded paths** — use `os.path.join()` for all file paths

---

## Script Summary

| Script | Input | Output | Status |
|---|---|---|---|
| 01_load_clean.py | data/raw/online_retail_II.xlsx | data/processed/cleaned.csv | TODO |
| 02_eda.py | data/processed/cleaned.csv | outputs/figures/eda_*.png | TODO |
| 03_rfm.py | data/processed/cleaned.csv | data/processed/rfm.csv | TODO |
| 04_clustering.py | data/processed/rfm.csv | data/processed/rfm_clustered.csv | TODO |
| 05_churn_model.py | data/processed/rfm_clustered.csv | outputs/results/model_metrics.csv | TODO |
| 06_apriori.py | data/processed/cleaned.csv | outputs/results/association_rules.csv | TODO |

Update Status to IN PROGRESS or DONE as you work through each script.

---

## Key Design Decisions (Document These in Paper)

| Decision | Rationale |
|---|---|
| Drop rows with missing CustomerID | Cannot assign transactions to customers for RFM — ~25% dropped |
| Remove cancellations (InvoiceNo starts with C) | Returns distort purchase behaviour metrics |
| Use log1p transform on RFM before clustering | RFM values are right-skewed; log transform reduces this |
| StandardScaler before K-Means | K-Means is distance-based — features must be on same scale |
| Churn threshold = 90 days recency | Industry standard for e-commerce churn definition |
| Apriori on UK only, 100k sample | Reduces noise from minority countries; manages compute time |

---

## IEEE Paper Sections → Script Mapping

| Paper Section | Relevant Scripts |
|---|---|
| Abstract | All (written last) |
| Introduction | Background research only |
| Related Works | Background research only |
| Methods | 01, 03, 04, 05, 06 |
| Results | 02, 04, 05, 06 (figures and tables) |
| Discussion | Interpretation of all results |
| LSEP Section | Ethical/legal/social considerations |
| Limitations | All scripts |
| Conclusion | Summary of all findings |

---

## Progress Log

Update this section after each session:

```
[DATE] — Completed: [what was done]
[DATE] — Next session: [what to do next]
```

---

## Important Reminders

- Word limit: 3,000 words (max 3,300), excluding references
- Video limit: 4 minutes (max 4:24)
- All `.py` files submitted as single PDF (no screenshots of code)
- Use IEEE referencing style in the paper
- Each team member submits video and code PDF individually
- Team leader submits the IEEE paper PDF on behalf of the group