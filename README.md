# Bitcoin Fraud Intelligence
### Graph-Based Bitcoin Transaction Fraud Detection Using Machine Learning

## 1. Project Overview

Bitcoin transactions are recorded on a public blockchain. Although these transactions are transparent, identifying suspicious transaction patterns across large transaction networks is challenging.

**Bitcoin Fraud Intelligence** is a graph-based machine learning application designed to analyse Bitcoin transactions and identify potentially illicit activity using transaction features, graph analytics and an XGBoost classification model.

The project uses the Elliptic Bitcoin Transaction Dataset.

## 2. Objectives

- Identify potentially illicit Bitcoin transactions.
- Analyse relationships between transactions using graph analytics.
- Use machine learning to classify transactions as licit or illicit.
- Visualise transaction networks and neighbouring transactions.
- Provide model performance metrics and feature importance.
- Generate transaction investigation reports.

## 3. Application Features

### 1. Dashboard Overview
Displays dataset statistics, transaction counts, relationships and an overview of the fraud detection system.

### 2. Transaction Prediction
Accepts a transaction ID and uses the trained XGBoost model to predict whether the transaction is licit or potentially illicit. It also displays the estimated illicit probability.

### 3. Transaction Network
Visualises transaction relationships as a graph. Users can explore incoming and outgoing connections and neighbouring transactions.

### 4. Fraud Investigation
Examines the selected transaction's network neighbourhood and displays connected transactions and their hop distances.

### 5. Explainable AI
Displays global XGBoost feature importance and the selected transaction's feature profile to help users understand which inputs influence model decisions.

### 6. Model Analysis
Displays historical model comparison results and evaluates the saved XGBoost model on labelled transactions from time steps 39–49 using accuracy, precision, recall, F1-score, average precision and a confusion matrix.

### 7. Investigation Report
Generates a transaction-level investigation report containing the prediction, estimated illicit probability, risk category, original dataset label and graph characteristics. Reports can be downloaded as CSV files.

## 4. Technologies Used

- Python
- Streamlit
- XGBoost
- Scikit-learn
- Pandas
- NumPy
- NetworkX
- Matplotlib / Plotly
- Jupyter Notebook
- Git and GitHub

## 5. Machine Learning Model

The deployed application uses a trained **XGBoost classifier with graph-derived features**.

The model uses:
- 165 transaction features.
- In-degree.
- Out-degree.
- PageRank.

This gives the model 168 input features.

The graph-derived features help capture transaction connectivity information in addition to the original transaction attributes.

**Note:** GCN and Hybrid GCN + XGBoost results are included in the historical experimental comparison. The currently deployed model is the saved expanded XGBoost model.

## 6. Dataset

The project uses the Elliptic Bitcoin Transaction Dataset, which contains transaction attributes, transaction relationships and class labels.

Required files:

- `elliptic_txs_features.csv`
- `elliptic_txs_classes.csv`
- `elliptic_txs_edgelist.csv`

Place them inside:

`elliptic_bitcoin_dataset/`

The large `elliptic_txs_features.csv` file is excluded from this GitHub repository because it exceeds GitHub's standard 100 MB individual-file limit. Obtain the dataset separately from its authorised source.

## 7. Installation and Execution

### Prerequisites
- Python 3.10 or later (use a version compatible with the packages in requirements.txt).
- Git
- VS Code (recommended)

### Clone the repository

```bash
git clone https://github.com/Sathwikaveera/Graph-Based-Bitcoin-Fraud-Detection.git
cd Graph-Based-Bitcoin-Fraud-Detection
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Add the dataset

Create the folder `elliptic_bitcoin_dataset` and place all three required CSV files inside it.

### Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 8. Model Evaluation

The application includes historical model comparisons and a separate evaluation of the saved expanded XGBoost model.

The recorded live evaluation results on labelled transactions from time steps 39–49 are:

| Metric | Result |
|---|---:|
| Accuracy | 0.977 |
| Precision | 0.915 |
| Recall | 0.664 |
| F1-score | 0.770 |
| Average Precision (PR-AUC) | 0.8125 |

These are the results displayed by the current application. They should be interpreted with the evaluation methodology and graph-feature construction limitations in mind.

## 9. Limitations

- Predictions are model estimates, not proof of criminal activity.
- Unknown transactions cannot be independently verified using their dataset labels.
- PageRank and graph features were computed using the full transaction graph in the existing workflow, which may introduce temporal information leakage.
- Feature importance provides global model-level insight, not a complete causal explanation for an individual prediction.
- Model performance may change on newer or unseen transaction networks.
- The application currently uses a saved XGBoost model rather than a deployed GCN or hybrid model.

## 10. Future Enhancements

- Recompute graph features using temporal cutoffs to reduce information leakage.
- Integrate SHAP for transaction-level explanations.
- Experiment with Graph Neural Networks and GraphSAGE.
- Support larger datasets and real-time transaction monitoring.
- Improve risk scoring and suspicious-community detection.
- Deploy the application online.
- Add user authentication and investigation history.

## 11. Repository Structure

```text
Graph-Based-Bitcoin-Fraud-Detection/
│
├── app.py
├── requirements.txt
├── expanded_xgb_model.pkl
├── feature_columns.pkl
├── graph_features.pkl
├── .gitignore
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   └── Untitled-1.ipynb
│
└── elliptic_bitcoin_dataset/
    ├── elliptic_txs_features.csv
    ├── elliptic_txs_classes.csv
    └── elliptic_txs_edgelist.csv
```

The dataset files are not included in the GitHub repository and must be obtained separately.

## 12. Conclusion

Bitcoin Fraud Intelligence combines machine learning and graph analytics to support the investigation of potentially illicit Bitcoin transactions.

By integrating transaction prediction, network visualisation, fraud investigation, model evaluation and downloadable reports into one application, the project provides an interactive platform for exploring suspicious transaction behaviour.

**Project Repository:**  
https://github.com/Sathwikaveera/Graph-Based-Bitcoin-Fraud-Detection