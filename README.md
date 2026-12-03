# Customer Grouping with RFM and Clustering

Machine Learning course project: group retail customers by purchase behavior using unsupervised learning.

## Project question

Can we find useful customer groups from purchase recency, invoice frequency, and total spending, then describe how a retailer might communicate with each group?

## Dataset

We use the UCI Online Retail transaction dataset. The source workbook is included at `data/raw/Online Retail.xlsx` so a fresh clone can run the notebooks. UCI lists it under the Creative Commons Attribution 4.0 International (CC BY 4.0) license; the required attribution and DOI are recorded in [`data/raw/DATASET_CITATION.md`](data/raw/DATASET_CITATION.md). The workbook is about 23.7 MB, below GitHub's per-file upload limit. See the [UCI dataset page](https://archive.ics.uci.edu/dataset/352/online-retail).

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
  raw/                 UCI source workbook and attribution (tracked by Git)
  processed/           generated intermediate and result CSV files (ignored by Git)
notebooks/             ordered analysis notebooks
reports/               project report draft and figures
src/                   reusable project code, if extracted from notebooks
requirements.txt        Python dependencies
```

Current written deliverables:

- `reports/project_report.md` - English project report with the measured results and limitations.
- `reports/gmm_results.md` - GMM model-selection results and nine customer profiles.
- `output/presentations/Customer_Grouping_Project_GMM_Final.pptx` - editable ten-slide presentation with the GMM results.
- `output/pdf/Customer_Grouping_Report.pdf` - final report with the course cover tables.
- `output/pdf/Customer_Grouping_Team_Study_Guide_AR.pdf` - Arabic project overview, six technical sections, and viva questions.
- `output/pdf/Customer_Grouping_Leader_Guide_AR.pdf` - Arabic leader briefing with the project sequence, evidence, and discussion plan.

## Balanced team work split

- Alaa: understand the dataset (Notebook 01), finalize segment names and exports (Notebook 07), and check end-to-end output reproducibility.
- Yasmin: clean the transaction data and verify each cleaning decision and row count (Notebook 02).
- Hager: build customer RFM features and prepare them with log transformation and scaling (Notebooks 03-04).
- Hana: tune K-Means with GridSearchCV, review the Elbow results, profile its clusters (Notebooks 05-06), and explain why K=2 is primary.
- Mohamed Ashraf: compare DBSCAN and Agglomerative settings, cluster sizes, and evaluation results.
- Maged: run the GMM component search, check its probability outputs, and demonstrate the Tkinter app with both customer segments.

The workload is divided across core data, feature, model, and application tasks. Everyone reviews the report and presentation and should be ready to explain the full project.

## Course requirement coverage

- The lecture's four clustering families are represented by K-Means, DBSCAN, GMM, and Agglomerative Hierarchical Clustering. Divisive is introduced as the other hierarchical strategy; Agglomerative is the named key algorithm in the lecture, so a separate Divisive implementation is not included.
- GridSearchCV tunes K-Means cluster count; DBSCAN parameters and GMM component counts are compared in their respective searches.
- Silhouette and Davies-Bouldin are used as internal clustering metrics. Class balancing and categorical encoding do not apply to the numeric, unlabeled RFM features; missing IDs, duplicates, cancellations, and non-positive purchase rows are handled in cleaning.
- The GMM extension is an additional clustering family, not an upgraded version of a basic course model. The report does not claim the newer-model bonus. The GUI is the separate app bonus and has been manually checked with examples from both segments.
- The report PDF includes the student and scoring tables from the course cover sheet. Instructor scoring fields and notes are blank.

## Reproducibility and submission

- Run notebooks 01 through 07 in order if the source data or analysis changes. The saved notebooks currently have execution counts and no recorded cell errors.
- The Tkinter app is at `src/customer_segment_app.py`; run it with `python src/customer_segment_app.py` after the first four notebooks have created the processed RFM files.
- The raw workbook and its attribution are included in Git. Processed CSV files, the row-level GMM export, virtual environment, and old presentation drafts stay local or ignored because the notebooks recreate derived data; the final presentation and aggregate report files are the submission versions.
- All six members should be ready to explain the complete workflow during the individual discussion. The technical-area allocation in the report is an overview of the team's agreed work split.
