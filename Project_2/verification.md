# Project Verification and Testing

## 1. Purpose

This document describes the checks and tests performed to make sure the e-commerce purchasing prediction project works as expected.

Testing focused on the dataset, model training, saved model, prediction results, and Streamlit application.

## 2. Dataset Verification

The dataset was checked during the initial data preparation process.

The following checks were completed:

- Confirmed that the dataset contains 12,330 records and 18 original columns.
- Checked for missing values. No missing values were found.
- Identified 125 exact duplicate records, which were retained.
- Confirmed that `Revenue` was used as the target variable.
- Confirmed that `Revenue` and `PageValues` were excluded from the model input features.
- Confirmed that the remaining 16 input features were used for model training.

The dataset was also divided into training, validation, and testing groups using a stratified split.

| Dataset | Records |
|---|---:|
| Training | 7,398 |
| Validation | 2,466 |
| Testing | 2,466 |
| **Total** | **12,330** |

The purchase proportions were similar across all three groups, helping maintain a consistent distribution.

## 3. Model Verification

Three models were evaluated during development:

- Dummy Classifier (baseline)
- Logistic Regression
- Decision Tree

The Decision Tree was selected because it achieved the highest validation F1 score among the models tested.

The selected model used the following settings:

- Maximum tree depth: 8
- Minimum samples per leaf: 20
- Random state: 42
- Classification threshold: 0.30

The model was evaluated using accuracy, precision, recall, F1 score, and ROC-AUC where applicable.

The final test results for the Decision Tree were:

| Metric | Test Result |
|---|---:|
| Accuracy | 79.48% |
| Precision | 34.02% |
| Recall | 34.56% |
| F1 Score | 34.29% |

The baseline achieved 84.51% accuracy but had zero precision, recall, and F1 score because it predicted no purchases.

This comparison confirmed that accuracy alone does not fully explain how well the model identifies purchase sessions.

## 4. Verification of Application Results

Two values displayed in the Streamlit application were independently checked against calculations in the Jupyter Notebook.

| Value | Notebook Result | Application Result | Match |
|---|---:|---:|---|
| Test accuracy | 79.48% | 79.48% | Yes |
| Test confusion matrix | TN: 1,828; FP: 256; FN: 250; TP: 132 | TN: 1,828; FP: 256; FN: 250; TP: 132 | Yes |

The test accuracy was calculated in the notebook using the actual test labels and the threshold-adjusted predictions. The confusion matrix was also generated independently in the notebook.

Both results matched the values displayed in the application.

## 5. Prediction Threshold Verification

A threshold of 0.30 was selected based on validation performance.

The application uses the predicted purchase probability to determine the final classification:

- Probability greater than 0.30: Purchase
- Probability of 0.30 or lower: No Purchase

The threshold was tested using different values in the Streamlit performance section.

The validation F1 score was highest at the 0.30 threshold among the thresholds tested.

The application also keeps the final test results fixed when the validation threshold slider is changed. This prevents the test results from changing during validation threshold exploration.

## 6. Streamlit Application Testing

The Streamlit application was tested using different shopping session inputs to confirm that it could generate predictions and display the results correctly.

The following examples were tested:

| Test | Input Scenario | Purchase Probability | Prediction |
|---|---|---:|---|
| Test 3 | Shopping session with product engagement | 17.0% | No Purchase |
| Test 4 | Session with high activity and a special period | 13.6% | No Purchase |
| Test 5 | High-intent returning visitor with strong product engagement | 60.4% | Purchase |

The results followed the selected 0.30 classification threshold.

Additional application checks included:

- Confirmed that the application loads the saved model.
- Confirmed that the input fields allow users to enter shopping session information.
- Confirmed that purchase and no-purchase predictions display correctly.
- Confirmed that purchase and no-purchase probabilities add up to 100%.
- Confirmed that the validation threshold slider updates the validation metrics.
- Confirmed that the validation and final test confusion matrices are displayed separately.
- Confirmed that the baseline and Decision Tree test results are displayed for comparison.
- Confirmed that the model information and limitations are available in the application.

## 7. Final Verification Summary

The main components of the project were tested, including the dataset preparation, model development, saved model, and Streamlit application.

The saved model was successfully reloaded and produced the same predictions as the original model. The application also successfully generated both purchase and no-purchase predictions using the selected threshold.

The testing results indicate that the project is functioning as intended for the dataset and use cases tested.

However, the model has not been tested in a live e-commerce business environment. Its predictions should be treated as decision support rather than a guarantee that a visitor will make a purchase.