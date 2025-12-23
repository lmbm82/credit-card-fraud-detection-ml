# Credit Card Fraud Detection with Machine Learning

This project focuses on detecting fraudulent credit card transactions using supervised Machine Learning techniques on a highly imbalanced dataset.

Two models were developed and compared: **Logistic Regression** and **Random Forest**, with special attention to class imbalance using **SMOTE**.

## Objective
Build a robust classification system capable of identifying fraudulent transactions while minimizing false negatives, using real-world imbalanced data.

## Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
  - LogisticRegression
  - RandomForestClassifier
  - train_test_split
  - classification metrics
- Imbalanced-learn
  - SMOTE

## Dataset
- Source: Credit Card Fraud Detection dataset (Kaggle)
- Transactions made by European cardholders
- Highly imbalanced:
  - Fraud cases: ~0.17% of all transactions
- Features:
  - PCA-transformed variables (V1–V28)
  - Amount (scaled)
  - Target: Class (0 = Legit, 1 = Fraud)

## Data Preprocessing
- Checked for missing values (none found)
- Dropped irrelevant column: Time
- Normalized transaction Amount using MinMaxScaler
- Split into:
  - Train (70%)
  - Validation (15%)
  - Test (15%)
- Applied **SMOTE** on training set to balance classes

## Exploratory Data Analysis (EDA)
- Class distribution visualization
- Analysis of severe class imbalance
- Plots using Seaborn and Matplotlib

## Models
Two supervised models were trained:
- **Logistic Regression**
- **Random Forest Classifier**

Both were evaluated on validation and test sets.

## Results (Test Set)

### Random Forest
- Accuracy: **99.95%**
- Precision: **90.9%**
- Recall: **81.1%**
- F1 Score: **85.7%**
- ROC-AUC: **0.98**

### Logistic Regression
- Accuracy: **97.7%**
- Precision: **~72.9%**
- Recall: **~62.6%**
- F1 Score: **~67.3%**
- ROC-AUC: **0.95**

 - The Random Forest model clearly outperformed Logistic Regression, especially in F1-score and AUC, making it more suitable for fraud detection.

## Evaluation
- Confusion Matrices for both models
- ROC Curves and AUC comparison
- Metrics used:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - ROC-AUC

## Files
- `credit_card_fraud_detection.ipynb` — Main Jupyter Notebook with full pipeline

## Future Improvements
- Hyperparameter tuning with GridSearchCV / RandomizedSearchCV
- Try advanced models (XGBoost, LightGBM, Neural Networks)
- Feature engineering
- Explore other balancing techniques (undersampling, advanced synthetic methods)

## Notes
This project was developed as a final Artificial Intelligence / Machine Learning project, focusing on real-world challenges such as class imbalance and fraud detection.
