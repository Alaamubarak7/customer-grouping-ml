# Customer Grouping with RFM and Clustering

Machine Learning course project: group retail customers by purchase behavior using unsupervised learning.

## Project question

Can we find useful customer groups from purchase recency, invoice frequency, and total spending, then describe how a retailer might communicate with each group?

## Dataset

We use the UCI Online Retail transaction dataset. The downloaded workbook is stored locally at `data/raw/Online Retail.xlsx`; it is intentionally excluded from Git because it is a large source file. See the [UCI dataset page](https://archive.ics.uci.edu/dataset/352/online-retail) for the dataset description and citation.

## Run the notebooks

Use Python 3.12 and install the project dependencies into a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open this folder in VS Code, choose the `.venv` Python interpreter, then run the notebooks in order:

1. `notebooks/01_understand_data.ipynb` - inspect the raw transactions.
2. `notebooks/02_clean_transactions.ipynb` - apply and document cleaning rules.
3. `notebooks/03_build_customer_features.ipynb` - aggregate transactions into customer-level RFM features.
4. `notebooks/04_prepare_rfm.ipynb` - reduce feature skew and standardize the model inputs.
5. `notebooks/05_compare_clustering.ipynb` - tune and compare clustering candidates.
6. `notebooks/06_profile_clusters.ipynb` - profile the candidate groups in original RFM units.
7. `notebooks/07_finalize_segments.ipynb` - export the selected customer segments.

Each notebook expects the previous stage's processed CSV files in `data/processed/`.

After running notebooks 01 through 04, launch the optional GUI bonus with:

```powershell
python src/customer_segment_app.py
```

The app asks for Recency, Frequency, and Monetary values and shows the segment assigned by the two-cluster K-Means model.

## Current result

The current working choice is K-Means with two clusters. It yields two interpretable groups in this dataset:

- Recent, frequent, higher-spend shoppers: 1,668 customers (38.45%).
- Occasional, lower-spend, less-recent shoppers: 2,670 customers (61.55%).

These are descriptive summaries of the observed 2010-2011 purchase history. They are not churn predictions and do not establish that a suggested marketing action will work.

## Repository layout

```text
data/
  raw/                 local source workbook (ignored by Git)
  processed/           generated intermediate and result CSV files (ignored by Git)
notebooks/             ordered analysis notebooks
reports/               project report draft and figures
src/                   reusable project code, if extracted from notebooks
requirements.txt        Python dependencies
```

Current written deliverables:

- `reports/project_report.md` - English report draft with the measured results and remaining course checks.
- `reports/gmm_results.md` - GMM model-selection results and nine customer profiles.
- `output/presentations/Customer_Grouping_Project_GMM_Final.pptx` - editable ten-slide presentation with the GMM results.

## Before submission

- Confirm with the teaching assistant whether Divisive Hierarchical Clustering or another model is required.
- Fill in the six team members' names, IDs, majors, and real GitHub contributions.
- Finish the report and presentation, including dataset citation and method limitations.
- Re-run notebooks from top to bottom on a clean environment and inspect all outputs; launch the GUI before presenting it as a bonus.
- Confirm whether GMM qualifies for the newer-model bonus before claiming those points.
