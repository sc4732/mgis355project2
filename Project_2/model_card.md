
# Model Card: E-commerce Customer Purchasing Prediction

## 1. Decision and Intended User

This model is designed to help e-commerce marketing and website operations teams identify online shopping sessions that may result in a purchase. The predictions can help teams decide which sessions to prioritize for possible marketing engagement or further review. The model is intended to support decision-making and does not guarantee that a visitor will make a purchase.

## 2. Unit of Analysis and Prediction Target

Each row in the dataset represents one online shopping session. The model predicts whether that session will result in a purchase using the Revenue column. A value of True (1) means a purchase occurred, while False (0) means no purchase occurred. The model makes predictions for individual sessions rather than predicting a customer's overall purchasing behavior.

## 3. Dataset and Features

The project uses the UCI Online Shoppers Purchasing Intention Dataset, which contains 12,330 shopping sessions and 18 original columns. The dataset includes information about visitor activity, browsing behavior, and session characteristics.

The model uses 16 input features, consisting of 9 numerical features and 7 categorical features. These include the number of pages visited, time spent on pages, bounce and exit rates, month, visitor type, browser, operating system, and other session information.

The dataset contained no missing values. There were 125 exact duplicate records, which were retained during the project.

The model is intended to make a prediction after some browsing activity has been collected but before the purchase outcome is known. The model assumes that the session information used as input is available at that point. Since the dataset contains completed session records rather than time-based snapshots, this timing assumption cannot be fully confirmed and is an important limitation.

## 4. Excluded Variables

The Revenue column was excluded from the input features because it is the outcome the model is trying to predict. Including it as an input would cause data leakage.

The PageValues column was also excluded because it could reveal information closely related to the purchase outcome. Excluding it helps ensure the model makes predictions using the other available session information.

## 5. Training, Validation, and Test Split

The dataset was divided into three groups using a stratified split to keep the purchase and non-purchase proportions similar across each group.

Training set: 60% (7,398 records)
Validation set: 20% (2,466 records)
Test set: 20% (2,466 records)

The training set was used to train the models, the validation set was used to compare models and select the classification threshold, and the test set was used for the final evaluation.

## 6. Baseline and Selected Model

A Dummy Classifier using the most frequent class was used as the baseline model. This model predicts that every shopping session will result in no purchase.

Three models were compared: the baseline model, Logistic Regression, and Decision Tree. The Decision Tree was selected because it achieved the highest validation F1-score among the models tested.

The selected Decision Tree used a maximum depth of 8 and a minimum of 20 samples per leaf.

## 7. Model Performance

The selected Decision Tree was evaluated on the test set using a classification threshold of 0.30.

Metric | Decision Tree

Accuracy 79.48%

Precision 34.02%

Recall 34.56%

F1-score 34.29%

The baseline model achieved 84.51% accuracy but had a 0% precision, recall, and F1-score because it predicted every session as no purchase.

Although the Decision Tree had lower accuracy than the baseline, it was able to identify some sessions that resulted in purchases. This was important for the project's goal of identifying potential purchases rather than only predicting the most common outcome.

## 8. Classification Threshold and Business Trade-offs

The classification threshold was set to 0.30 after comparing different thresholds using the validation set. This threshold produced the highest F1-score among the values tested.

A session is classified as a purchase when its predicted purchase probability is greater than 30%. Otherwise, it is classified as no purchase.

A lower threshold helps identify more potential purchases but can also increase false positives. A false positive occurs when the model predicts a purchase but no purchase happens. A false negative occurs when the model predicts no purchase even though a purchase happens.

The selected threshold provides a balance between identifying potential purchases and limiting incorrect predictions. No specific financial costs were assigned to these errors in this project.

In this project, a false negative represents a missed potential purchase, while a false positive represents an unnecessary marketing review or outreach effort. For this use case, missing a potential purchase is a concern because it means the business may overlook a session worth reviewing.

I selected the 0.30 threshold because it produced the highest validation F1-score among the thresholds tested. This allows the model to identify more purchasing sessions, although it also produces additional false positives.

The dataset does not provide actual marketing costs or purchase values, so I could not calculate a reliable dollar cost for either mistake. The threshold is therefore based on validation performance rather than a measured financial cost.

## 9. Weakest-Performing Segment

The Streamlit application includes an analysis of model recall across visitor types, months, and weekend sessions using the test set. The analysis considers groups with at least 20 actual purchase sessions to avoid drawing conclusions from groups with very few purchases.
.

## 10. Limitations and Do Not Use Cases

The model has several limitations. It was developed using one historical dataset, so its performance may not reflect current shopping behavior or other e-commerce websites. The dataset also contains more non-purchase sessions than purchase sessions, which makes identifying purchases more challenging.

The model should not be used to guarantee purchases, make automatic marketing decisions, or make decisions about individual customers. Its predictions should be treated as estimates that can support further review. The model was also developed for this project and has not been tested in a real business environment.

## 11. Conditions for Updating the Model

The model should be reviewed and potentially retrained if new shopping data becomes available, customer browsing behavior changes, or its performance decreases over time. It should also be evaluated again if it is used with a different website or a dataset with different characteristics.

Any updated model should be compared against the baseline and evaluated on new data before being used to support business decisions.