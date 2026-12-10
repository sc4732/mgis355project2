# E-Commerce Customer Purchasing Prediction

A machine learning project that predicts whether an online shopping session will result in a purchase using historical browsing behavior.

# Links

GITHUB LINK: https://github.com/sc4732/mgis355project2 

APP LINK: https://mgis355project2-u9yg2mxsft8z4puayssqjx.streamlit.app/ 

VIDEO LINK: https://rit.zoom.us/rec/share/G78zw475oy83Dvvc4Rm9r12FcWPrP1zgGuZscA8ZOvOuoB2dFbKR3zxHgPn90LRp.8YmkAowrhl64SxvZ

## Project Overview

This project uses machine learning to predict whether an online shopping session will result in a purchase.

The goal is to use information about visitor browsing activity and session characteristics to identify sessions that may be more likely to result in a purchase. The project includes a machine learning model and a Streamlit application where users can enter session information and receive a purchase prediction.

## Project Objectives

- Analyze online shopping session data.
- Prepare numerical and categorical features for machine learning.
- Train and compare different classification models.
- Evaluate model performance using multiple metrics.
- Build an interactive application that displays purchase predictions and probabilities.
- Explore how the model could support e-commerce marketing and website operations decisions.

## Dataset

This project uses the Online Shoppers Purchasing Intention Dataset from the UCI Machine Learning Repository.

- **Records:** 12,330 shopping sessions
- **Original columns:** 18
- **Target variable:** `Revenue`
- **Input features:** 16

Each record represents an individual shopping session. The target variable indicates whether the session resulted in a purchase.

The `PageValues` column was excluded from the model inputs because of potential data leakage.

**Dataset source:** Sakar, C., & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository.

[Dataset DOI](https://doi.org/10.24432/C5F88Q)

For additional information, see [data.md](data.md).

## Machine Learning Approach

Three classification models were evaluated:

1. Dummy Classifier (baseline)
2. Logistic Regression
3. Decision Tree

The Decision Tree was selected based on its validation F1 score.

The final model uses a classification threshold of 0.30, selected because it produced the highest validation F1 score among the thresholds tested.

### Final Test Results

| Metric | Decision Tree |
|---|---:|
| Accuracy | 79.48% |
| Precision | 34.02% |
| Recall | 34.56% |
| F1 Score | 34.29% |

The baseline achieved 84.51% accuracy but did not identify any purchase sessions. The Decision Tree provides a better balance of identifying purchases, although it also produces false positives.

For more details, see [model_card.md](model_card.md).

## Streamlit Application

The application allows users to enter information about an online shopping session and receive:

- A purchase or no-purchase prediction.
- The predicted purchase probability.
- The predicted no-purchase probability.
- Model performance information.
- A comparison between the baseline and selected model.
- Confusion matrices and threshold analysis.
- Information about model limitations.

The application uses the saved `model.joblib` file rather than retraining the model each time it runs.

### Running the Application Locally

1. Clone or download this repository.
2. Open the project folder in VS Code.
3. Activate your Python virtual environment.
4. Install the required libraries:

```bash
pip install -r requirements.txt
```

5. Start the Streamlit application:

```bash
streamlit run app.py
```

## Project Files

| File | Description |
|---|---|
| `app.py` | Streamlit application |
| `model.ipynb` | Model development, training, and evaluation |
| `model.joblib` | Saved preprocessing and Decision Tree pipeline |
| `model_card.md` | Model purpose, performance, and limitations |
| `data.md` | Dataset source, features, and preparation |
| `verification.md` | Testing and verification results |
| `disclosure.md` | AI assistance disclosure |
| `requirements.txt` | Required Python libraries |
| `data/` | Project dataset |

## Limitations

The model uses historical shopping session data and may not reflect current online shopping behavior.

It predicts whether a session may result in a purchase, not whether a specific customer will purchase in the future. Its predictions are not guaranteed and should be treated as decision support rather than automatic decisions.

The model has not been tested in a live e-commerce business environment.


## AI Use Disclosure

AI-assistance was used to assist with coding explanations, debugging, understanding machine learning concepts, and organizing project documentation.

The code, model results, and application were reviewed and tested during development. More information is available in disclosure.md

## Dataset Attribution

Sakar, C., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

Licensed under CC BY 4.0.

