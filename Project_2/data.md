# Data Documentation: Online Shoppers Purchasing Intention Dataset

## 1. Dataset Source

This project uses the **Online Shoppers Purchasing Intention Dataset** from the UCI Machine Learning Repository.

- **Source:** UCI Machine Learning Repository
- **Dataset:** Online Shoppers Purchasing Intention
- **Authors:** Sakar, C. and Kastro, Y. (2018)
- **DOI:** https://doi.org/10.24432/C5F88Q
- **License:** CC BY 4.0

The dataset is publicly available and contains information about visitor sessions on an online shopping website. It was selected because it provides information about visitor activity that can be used to predict whether a shopping session results in a purchase.

## 2. Dataset Overview

The dataset contains **12,330 records and 18 original columns**. Each record represents an individual shopping session, rather than a unique customer.

The data includes information about the visitor's browsing activity, the types of pages they viewed, how long they spent on those pages, and other session details.

The goal of this project is to use these session details to predict whether a visitor will make a purchase during that session.


## 3. Features and Target Variable

The target variable is `Revenue`. It indicates whether a purchase was made during the session:

- `True` = A purchase was made.
- `False` = No purchase was made.

For modeling, this variable was converted into numeric values:

- `1` = Purchase
- `0` = No purchase

The model uses 16 input features, grouped into numerical and categorical variables.

### Numerical Features

- `Administrative`
- `Administrative_Duration`
- `Informational`
- `Informational_Duration`
- `ProductRelated`
- `ProductRelated_Duration`
- `BounceRates`
- `ExitRates`
- `SpecialDay`

### Categorical Features

- `Month`
- `OperatingSystems`
- `Browser`
- `Region`
- `TrafficType`
- `VisitorType`
- `Weekend`

These features provide information about visitor behavior and the characteristics of each shopping session.

## 4. Excluded Variables

Two columns were not used as model inputs:

- **Revenue:** This is the target variable that the model is designed to predict, so it cannot also be used as an input feature.
- **PageValues:** This column was excluded because it may introduce data leakage. It is related to the value of pages associated with completed transactions, which could give the model information too closely connected to the purchase outcome.

After excluding these two columns, the model uses the remaining 16 features.

## 5. Data Quality and Issues Found

During the initial dataset review, several issues were identified:

**1. Duplicate Records**

The dataset contained 125 exact duplicate records. These were retained rather than removed so the original dataset remained unchanged for this project. This is a limitation to consider when interpreting the results.

**2. Imbalanced Target Variable**

Only 1,908 of the 12,330 sessions resulted in purchases, representing approximately 15.47% of the dataset. The remaining 84.53% did not result in purchases. Because of this imbalance, accuracy alone would not provide a complete picture of model performance. I used precision, recall, and F1-score when comparing models and selecting the prediction threshold.

**3. Potential Data Leakage**

The original dataset included `PageValues`, which could contain information closely related to the purchase outcome. This feature was excluded from the model inputs to reduce the risk of data leakage.

**Additional checks:**
- No missing values were found.
- January and April were not represented in the dataset, so those months are not available as input options in the application.

## 6. Data Preparation and Preprocessing

Before training the models, the data was separated into input features (`X`) and the target variable (`y`).

The data was divided into three groups:

| Dataset Split | Percentage | Records |
|---|---:|---:|
| Training | 60% | 7,398 |
| Validation | 20% | 2,466 |
| Testing | 20% | 2,466 |
| **Total** | **100%** | **12,330** |

A stratified split was used to keep the purchase and non-purchase proportions similar across all three groups. A random state of 42 was used so the split could be reproduced.

The numerical and categorical features were processed separately:

**Numerical features:**
- Missing values were handled using median imputation.
- StandardScaler was used to standardize the numerical values.

**Categorical features:**
- Missing values were handled using the most frequent value.
- OneHotEncoder was used to convert categorical values into a format the models could use.
- Unknown categories were handled with `handle_unknown="ignore"`.

These preprocessing steps were combined with the model in a pipeline so that the same transformations would be applied when making predictions with the saved model.

## 7. Dataset Limitations

There are a few limitations to consider when using this dataset:

- The dataset is based on historical shopping sessions and may not represent current online shopping behavior.
- Each record represents a session, not necessarily a different customer.
- The dataset does not include every factor that could influence a purchase, such as a visitor's personal preferences or reasons for leaving a website.
- The model's results may differ when applied to a different website or a newer dataset.

Because of these limitations, the model should be treated as a tool for identifying possible purchase behavior rather than guaranteeing that a visitor will make a purchase.

## 8. Dataset Attribution

Sakar, C., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

This dataset is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0).