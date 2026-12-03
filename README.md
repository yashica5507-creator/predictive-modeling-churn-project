# predictive-modeling-churn-project


Predicting which telecom customers will **churn** (leave) using **Logistic Regression, Decision Tree and Random Forest**, evaluated with **cross-validation, confusion matrices and ROC curves**.

![ROC curves](images/05_roc_curves.png)

## 📌 Project overview
| | |
|---|---|
| **Problem** | Supervised binary classification – will a customer churn? (Yes / No) |
| **Dataset** | *Telco Customer Churn* (IBM sample dataset, also published on Kaggle) – 7,043 customers × 21 columns |
| **Target balance** | 26.5% churn / 73.5% stay (imbalanced) |
| **Split** | 80% train / 20% test, stratified |
| **Tools** | Python, Pandas, scikit-learn, Matplotlib, Seaborn |

> **Dataset source:** the CSV in `data/` is the Telco Customer Churn dataset (`Telco-Customer-Churn.csv`) taken from IBM's public GitHub repository, which mirrors the Kaggle dataset of the same name. Original source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

##  Data preparation
- `TotalCharges` stored as text → converted to numeric; 11 blank values belong to brand-new customers (tenure = 0) → filled with 0
- "No internet service" / "No phone service" merged into "No" for add-on columns
- `customerID` dropped; target encoded to 0/1
- Numeric features scaled and categorical features one-hot encoded **inside a scikit-learn `Pipeline`** (no data leakage)
- `class_weight="balanced"` used to handle the class imbalance
- Hyper-parameters tuned with **5-fold cross-validated grid search** (ROC-AUC)

## 📊 Results (test set, 1,409 unseen customers)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (always "stay") | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.740 | 0.506 | 0.783 | 0.615 | 0.841 |
| Decision Tree | 0.756 | 0.527 | 0.794 | 0.633 | 0.836 |
| **Random Forest** | **0.762** | **0.535** | 0.786 | **0.636** | **0.846** |

**How to read this:** accuracy alone is misleading because 73.5% of customers stay – a model that never predicts churn already scores 73.5%. The tuned models trade some accuracy for a much higher **recall (~79%)**, i.e. they catch about 4 out of 5 customers who will actually churn. Random Forest is the best overall by ROC-AUC and F1, and the train–test accuracy gaps are small (≤ 2.6 points), so there is no serious overfitting.

![Confusion matrices](images/04_confusion_matrices.png)

##  What drives churn?
Top features (Random Forest): **month-to-month contract, tenure, two-year contract, total charges, monthly charges**. EDA and the logistic-regression coefficients agree: churn is higher for month-to-month contracts, fibre-optic internet, electronic-check payment, no tech support and new customers.

![Feature importance](images/07_feature_importance.png)

##  Recommendations
- Move month-to-month customers onto longer contracts with incentives
- Focus retention efforts on customers in their first months
- Promote tech support / online security add-ons
- Score customers monthly with the saved model and target the highest-risk ones

##  Repository structure
```
├── data/Telco-Customer-Churn.csv
├── notebooks/predictive_modeling_churn.ipynb   # full analysis with outputs
├── models/best_churn_model.joblib              # saved Random Forest pipeline
├── results/model_comparison.csv
├── images/                                     # all charts
├── requirements.txt
└── README.md
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/predictive_modeling_churn.ipynb
```

Use the saved model:
```python
import joblib, pandas as pd
model = joblib.load("models/best_churn_model.joblib")
model.predict_proba(new_customers_df)[:, 1]   # churn probability
```

##  Limitations / next steps
Gradient boosting (XGBoost/LightGBM), SMOTE and decision-threshold tuning could improve results further. Precision is ~53%, so a retention campaign should weigh its cost against the benefit of catching ~79% of churners.

---
**Author:** Yashika.R
