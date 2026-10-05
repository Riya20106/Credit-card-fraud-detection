# Credit Card Fraud Detection

An end-to-end machine learning project that detects fraudulent credit card
transactions in a highly imbalanced dataset, with a focus on choosing the right
evaluation metric and avoiding data leakage.

## Problem
Only 492 of 284,807 transactions (0.17%) are fraud. A model that always predicts
"not fraud" scores 99.8% accuracy while catching no fraud at all, so accuracy is
misleading here. I used precision-recall AUC (PR-AUC) as the main metric, along
with precision and recall on the fraud class.

The notebook covers:

Dataset inspection and descriptive statistics

Missing-value checks

Class-imbalance analysis

Feature engineering

Stratified train/test splitting

Logistic Regression

Random Forest

Randomized hyperparameter search

SMOTE for class imbalance

XGBoost

Precision-Recall evaluation

Out-of-fold probability generation

The main evaluation focus is on recall, precision, F1-score, and especially PR-AUC (Average Precision) because fraud detection is a highly imbalanced classification problem.

Dataset

The notebook uses a creditcard.csv dataset.

Dataset size:

284,807 transactions

31 columns initially

492 fraudulent transactions

284,315 legitimate transactions

No missing values were found

The target column is:

Class = 0 → legitimate transaction

Class = 1 → fraudulent transaction

The original dataset contains anonymized features V1 through V28, along with Time and Amount.

Feature Engineering

Two additional features are created:

ds['Amount_log'] = np.log1p(ds['Amount'])
ds['Hour'] = (ds['Time'] // 3600) % 24

For the later modeling stage, Time and Amount are removed while the engineered Amount_log and Hour features are retained.

The final feature matrix used in the main modeling workflow contains 30 features.

Data Split

The data is split using a stratified 80/20 train-test split:

train_test_split(
    x,
    y,
    stratify=y,
    test_size=0.2,
    random_state=42
)

This produces:

Training set: 227,845 transactions

Test set: 56,962 transactions

Training fraud cases: 394

Test fraud cases: 98

Stratification is used so the rare fraud class remains represented proportionally in both sets.

Models

1. Logistic Regression

A baseline Logistic Regression model is trained first.

The initial model achieved:

Accuracy: 0.99917

Fraud precision: 0.82

Fraud recall: 0.66

Fraud F1-score: 0.73

Five-fold stratified cross-validation gave an average fraud recall of approximately 0.640.

2. Random Forest

A Random Forest classifier is evaluated using five-fold stratified cross-validation.

The initial Random Forest produced an average recall of approximately 0.774 across the folds.

A balanced Random Forest is then tuned using RandomizedSearchCV.

The search evaluates:

n_estimators: 100, 200

max_depth: 10, 20, None

min_samples_leaf: 1, 2, 5

max_features: sqrt, 0.3

The search uses:

3-fold StratifiedKFold

average_precision as the scoring metric

4 randomized parameter combinations

The final Random Forest configuration used in the notebook is:

RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight='balanced_subsample',
    random_state=42,
    n_jobs=-1
)

Test-set results:

Fraud precision: 0.95

Fraud recall: 0.78

Fraud F1-score: 0.85

PR-AUC: 0.8751

Confusion matrix:

[[56860     4]
 [   22    76]]

3. Logistic Regression with Scaling

A standardized Logistic Regression pipeline is evaluated.

Test-set PR-AUC:

0.7368

4. Logistic Regression with Class Weighting

The notebook also evaluates a class-weighted Logistic Regression model.

Test-set results:

Fraud precision: 0.06

Fraud recall: 0.91

Fraud F1-score: 0.10

PR-AUC: 0.7129

This illustrates the precision-recall trade-off when the model is encouraged to detect more of the minority class.

5. Logistic Regression with SMOTE

SMOTE is applied inside an imbalanced-learn pipeline before Logistic Regression.

Test-set results:

Fraud precision: 0.05

Fraud recall: 0.92

Fraud F1-score: 0.10

PR-AUC: 0.7186

6. XGBoost

The notebook also trains an XGBoost classifier with:

XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='aucpr',
    random_state=42,
    n_jobs=-1
)

Test-set results:

Fraud precision: 0.94

Fraud recall: 0.82

Fraud F1-score: 0.87

PR-AUC: 0.8714

Model Comparison

The recorded test-set PR-AUC values are:

Model

PR-AUC

Fraud Recall

Fraud Precision

Logistic Regression (scaled)

0.7368

0.65

0.83

Logistic Regression (class weighted)

0.7129

0.91

0.06

Logistic Regression + SMOTE

0.7186

0.92

0.05

Random Forest

0.8751

0.78

0.95

XGBoost

0.8714

0.82

0.94

These values are reported from the notebook's test-set evaluations. The appropriate model for a real fraud-detection system would depend on the operational cost of false positives versus missed fraud, rather than accuracy alone.

**Final model:** tuned Random Forest (`min_samples_leaf=2`,
`class_weight='balanced_subsample'`, other settings default). On the test set it
caught 76 of the 98 fraud cases with 4 false alarms.
Evaluation

Because fraudulent transactions represent only a small fraction of the dataset, accuracy alone is not sufficient for evaluating the models.

The notebook therefore uses:

Precision — proportion of predicted fraud cases that are actually fraudulent

Recall — proportion of actual fraud cases detected

F1-score — balance between precision and recall

PR-AUC / Average Precision — useful for evaluating ranking performance on an imbalanced positive class

Confusion matrix — counts of true/false positives and negatives

The notebook also plots Precision-Recall curves for the tested models.

Installation

Install the required Python packages:

pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib

Running the Project

Download or place the creditcard.csv dataset in an accessible location.

Update the CSV path in the notebook:

ds = pd.read_csv("path/to/creditcard.csv")

Open Credit Card Fraud.ipynb.

Run the cells in order.
