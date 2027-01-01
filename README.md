# Customer Segmentation Intelligence: Transaction-to-RFM Analytics

## Problem statement
An online retailer needs to distinguish recent, repeat and high-value customers from inactive customers. Can transactional data be converted into useful customer segments without relying on manually assigned labels?

## Why it matters
Aggregated marketing statistics hide differences in buying behaviour. Recency, frequency and monetary value help describe customers and establish hypotheses for targeted campaigns.

## Business / research questions
- Which customer segments appear in historical purchases?
- Which cluster count has relatively clear separation?
- Do historically derived segments differ on later purchasing activity?

## Audience
Retail analysts, CRM teams and customer growth managers.

## Dataset and attribution
Chen, D. Online Retail, UCI: https://archive.ics.uci.edu/dataset/352/online+retail (UK retailer transactions 2010–2011, CC BY 4.0).

## Approach
Audit transaction quality, SQL-style aggregation via pandas, historical RFM, log-transform and scaling, KMeans selection by silhouette, later-period descriptive validation and actionable segment hypotheses.

## Scope and limitations
Single retailer and historical period; customer IDs can be missing. Returns and cancellations excluded from gross purchase measures, so monetary value is not net revenue or margin. Cluster labels are descriptive; campaign effectiveness requires experimentation.

## Start here: read the executed notebook
Open **analysis.ipynb** directly on GitHub. It contains actual tables, plots, numbered code cells, step-by-step explanations and reference findings. The notebook is the primary workflow. The retained command-line pipeline reproduces the core analysis; the expanded notebook adds visualizations and diagnostics.

## Run locally
Python 3.10+ recommended. Run from this project directory.
```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests
```
Or upload `analysis.ipynb` to Google Colab and run all cells (CPU). Four UCI notebooks download their datasets automatically; you can also set PORTFOLIO_DATA_FILE to a local source file before loading. The diabetes dataset is bundled with scikit-learn. If download fails, download Online Retail.xlsx or its UCI ZIP and pass --data PATH.

## Outputs
CSV audit and analytical tables, PNG visualizations, JSON evaluation metrics, and a serialized model when applicable. Review the notebook for method choices and evidence. Do not unpickle files from untrusted sources.

## Repository organization
- `analysis.ipynb`: narrative, executable workflow
- `run.py`: reproducible command-line pipeline
- `requirements.txt`: dependencies
- `tests/`: basic regression/validation tests
- `reference_results/`: outputs from an actual run against public data
- `.github/workflows/check.yml`: offline syntax/unit check

## Reference results
The historical snapshot covered **3,731 identified customers**. Among k=2–6, 2 clusters had the best sampled silhouette (0.423). Segment 0 showed a 71.1% subsequent purchase rate versus 34.5% for segment 1 over the later 60-day interval. These are observed descriptive differences, not causal treatment effects. Test a tailored retention campaign with a randomized control before claiming lift.

Reference outputs were generated from the real public dataset.

## Responsible use
This independent educational portfolio project is not a production or clinical/financial decision system. Dataset owners retain their respective rights. Cite the data source above.


## Notebook execution evidence
### Reference findings and marketing hypotheses

From **541,909** transaction lines, 397,884 eligible lines were retained. The historical snapshot contained 3,731 known customers. The best sampled silhouette was 0.423 for k=2. Segment 0 showed a 71.1% later purchase rate compared with 34.5% in segment 1. RFM differentiated historical customer behavior and later activity. These are descriptive segments. A randomized controlled retention experiment would be needed to estimate incremental campaign lift.


The expanded notebook's outputs were captured from actual execution in Python. The included results are educational benchmark evidence, not products validated for deployment.
