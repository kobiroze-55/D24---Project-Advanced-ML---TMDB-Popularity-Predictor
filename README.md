# TMDB TV Shows — Popularity Analysis and Prediction

## Project overview

This data science project investigates which TV show characteristics are associated with TMDB popularity and evaluates machine learning models for predicting popularity. The workflow covers data quality, feature engineering, tree-based models, genre analysis, outlier investigation, plot sentiment analysis and linear regression.

## 1. Download the dataset

Download the [Full TMDB TV Shows 2023 dataset from Kaggle](https://www.kaggle.com/datasets/asaniczka/full-tmdb-tv-shows-dataset-2023-150k-shows).

Extract the CSV file and rename it exactly to:

```text
TMDB_tv_dataset_v3.csv
```

Keep the original dataset available throughout the project, including for the sentiment analysis stage.

## 2. Set up the environment

The notebooks are designed for Python 3 and Google Colab. Upload the dataset and notebooks to Colab or store them in Google Drive. Mount Google Drive when prompted and ensure that the configured paths point to your project files.

The main dependencies are pandas, NumPy, Matplotlib, Seaborn, SciPy, scikit-learn, category-encoders, pycountry, langcodes and VADER Sentiment.

If needed, install the dependencies in a Colab cell:

```python
%pip install pandas numpy matplotlib seaborn scipy scikit-learn category-encoders pycountry "langcodes[data]" vaderSentiment tqdm
```

## 3. Notebook execution order

Run the following notebooks **in the exact order listed below**. Execute all cells from top to bottom and retain the generated CSV files for subsequent stages.

| Step | Notebook | Purpose |
| --- | --- | --- |
| 1 | `TMDB_Duplicate_Analysis.ipynb` | Investigate duplicate TV show IDs, remove exact duplicates, recover missing information where possible and resolve repeated records. |
| 2 | `TMDB_TV_Shows_Missing_Data.ipynb` | Investigate explicit and hidden missing values, apply missing-data treatment and export the processed dataset. |
| 3 | `TMDB_TV_shows_Tree_Model_preperations.ipynb` | Prepare the tree-model dataset by filtering records, checking implausible values and reducing categorical cardinality. |
| 4 | `TMDB_Tree_Model.ipynb` | Train and compare Decision Tree, Random Forest and Histogram Gradient Boosting regressors; evaluate performance and feature importance. |
| 5 | `TMDB_Genres_vs_Popularity.ipynb` | Investigate the relationship between genre count and popularity using exploratory analysis, Spearman correlation and predictive models; generate genre features. |
| 6 | `TMDB_Outlier_Investigation(3).ipynb` | Investigate numerical outliers, skewness and domain validity; prepare transformed features for linear regression. |
| 7 | `TMDB_Sentiment_Analysis(1).ipynb` | Use VADER to extract sentiment features from TV show plot descriptions and merge them into the regression dataset using show IDs. |
| 8 | `TMDB_Linear_Regression_Sentiment_Updated(2).ipynb` | Compare baseline, Linear Regression, Ridge and Lasso models, investigate popularity filtering and sentiment features, and assess performance using held-out data and K-fold cross-validation. |

## 4. Workflow and intermediate datasets

```mermaid
flowchart TD
    A[Original TMDB dataset] --> B[Duplicate analysis]
    B --> C[Missing data analysis]
    C --> D[Tree model preparations]
    D --> E[Tree model]
    E --> F[Genres vs popularity]
    F --> G[Outlier investigation]
    G --> H[Sentiment analysis]
    H --> I[Linear regression - sentiment updated]
```

The diagram represents execution order, not a requirement that every notebook consume the preceding notebook's output. The tree-model and linear-regression workflows use separate prepared datasets.

Important intermediate files include:

- `TV_Shows_Deduplicated.csv`
- `TV_Shows_Missing_Data_Processed.csv`
- The prepared tree-model dataset
- `TMDB_genres_encoded.csv`
- `TMDB_outlier_report.csv`
- `TMDB_linear_regression_dataset.csv`
- `TMDB_linear_regression_dataset_with_sentiment.csv`

Ensure that each notebook's required input files are available in its configured working directory before running it. Preserve intermediate exports, and do not overwrite the original dataset. Colab runtime storage is temporary, so save outputs to Google Drive or download them before disconnecting.

## 5. Model evaluation

The project evaluates regression models using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and R². The final linear-regression workflow uses training, validation and test partitions, preprocessing pipelines and K-fold cross-validation to assess performance and stability. Popularity is log-transformed for training in the linear-regression experiments, with original-scale evaluation. Do not apply the target transformation a second time to the already transformed regression dataset.

## 6. Reproducing the results

Start with the original Kaggle dataset, follow the notebook execution order, and preserve the intermediate datasets. Use the random seeds and model settings defined in the notebooks. Review the generated plots, evaluation tables and exported CSV reports after each stage.

The project investigates statistical associations and predictive performance; it does not establish causal effects on TV show popularity.
