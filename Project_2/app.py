
# MGIS 355 - Project 2
# E-commerce Customer Purchasing Prediction

from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ---------------------------------------------------------------- page setup

st.set_page_config(
    page_title="E-commerce Purchase Prediction",
    page_icon=":bar_chart:",
    layout="wide",
)


# ---------------------------------------------------------------- project files

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"

DATA_PATH_OPTIONS = [
    PROJECT_DIR / "data" / "online_shoppers_intention.csv",
    PROJECT_DIR / "online_shoppers_intention.csv"
]


# ---------------------------------------------------------------- model settings

# These values must match the completed model.ipynb.

SELECTED_THRESHOLD = 0.30
RANDOM_STATE = 42

numeric_features = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "SpecialDay"
]

categorical_features = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend"
]

model_features = numeric_features + categorical_features


# ---------------------------------------------------------------- load files

@st.cache_data
def load_data(data_path):
    """Load the original dataset."""
    return pd.read_csv(data_path)


@st.cache_resource
def load_model(model_path):
    """Load the saved preprocessing and Decision Tree pipeline."""
    return joblib.load(model_path)


# ---------------------------------------------------------------- verify files

data_path = next(
    (path for path in DATA_PATH_OPTIONS if path.exists()),
    None
)

if data_path is None:
    st.error(
        "The dataset could not be found. Place "
        "'online_shoppers_intention.csv' in the data folder "
        "or in the same folder as app.py."
    )
    st.stop()

if not MODEL_PATH.exists():
    st.error(
        "The trained model could not be found. "
        "Place model.joblib in the same folder as app.py."
    )
    st.stop()


# Load the dataset and trained model.

df = load_data(str(data_path))
model = load_model(str(MODEL_PATH))


# ---------------------------------------------------------------- prepare data

# Recreate the exact data split used in model.ipynb.
# This is used for model evaluation, not for retraining the selected model.

y = df["Revenue"].astype(int)

X = df.drop(columns=["Revenue", "PageValues"])

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)


# Generate probabilities using the saved model.

val_probabilities = model.predict_proba(X_val)[:, 1]
test_probabilities = model.predict_proba(X_test)[:, 1]


# Train the baseline using the original training data.
# This reproduces the notebook's most-frequent baseline.

baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train, y_train)

baseline_test_predictions = baseline_model.predict(X_test)


# Generate final test predictions using the selected threshold.

test_predictions = (
    test_probabilities > SELECTED_THRESHOLD
).astype(int)


# ---------------------------------------------------------------- page heading

st.title("E-commerce Customer Purchasing Prediction")

st.caption(
    "For e-commerce marketing teams evaluating individual shopping "
    "sessions to help identify potential purchasing activity."
)

st.info(
    "This application estimates the likelihood that an individual "
    "online shopping session will result in a purchase. Predictions "
    "are based on historical shopping-session data and should support "
    "analysis rather than replace business judgment."
)


# ---------------------------------------------------------------- input features

# Use training data to determine allowed input ranges and categories.
# This prevents inputs outside the model's training experience.

training_df = X_train


# ---------------------------------------------------------------- numeric input function

def add_numeric_input(column, label):
    """Create a number input using the training dataset's observed range."""

    minimum = float(training_df[column].min())
    maximum = float(training_df[column].max())
    default = float(training_df[column].median())

    # Handle count-based features.

    if column in [
        "Administrative",
        "Informational",
        "ProductRelated"
    ]:
        return st.number_input(
            label,
            min_value=int(minimum),
            max_value=int(maximum),
            value=int(round(default)),
            step=1,
            help=(
                f"Observed training range: "
                f"{int(minimum)} to {int(maximum)}."
            )
        )

    # Handle rate-based features.

    if column in ["BounceRates", "ExitRates"]:
        return st.number_input(
            label,
            min_value=minimum,
            max_value=maximum,
            value=default,
            step=0.001,
            format="%.3f",
            help=(
                f"Observed training range: "
                f"{minimum:.3f} to {maximum:.3f}."
            )
        )

    # Handle SpecialDay.

    if column == "SpecialDay":
        return st.number_input(
            label,
            min_value=minimum,
            max_value=maximum,
            value=round(default, 1),
            step=0.1,
            format="%.1f",
            help="Indicates closeness to a special shopping day."
        )

    # Handle duration-based features.

    return st.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=default,
        step=0.1,
        format="%.2f",
        help=(
            f"Observed training range: "
            f"{minimum:.2f} to {maximum:.2f}."
        )
    )


# ---------------------------------------------------------------- input form

with st.form("prediction_form"):

    st.subheader("1. Session Activity")

    # Create two columns.

    activity_left, activity_right = st.columns(2)

    # Left column.

    with activity_left:

        administrative = add_numeric_input(
            "Administrative",
            "Administrative pages visited"
        )

        administrative_duration = add_numeric_input(
            "Administrative_Duration",
            "Time on administrative pages (seconds)"
        )

        informational = add_numeric_input(
            "Informational",
            "Informational pages visited"
        )

        informational_duration = add_numeric_input(
            "Informational_Duration",
            "Time on informational pages (seconds)"
        )

    # Right column.

    with activity_right:

        product_related = add_numeric_input(
            "ProductRelated",
            "Product-related pages visited"
        )

        product_related_duration = add_numeric_input(
            "ProductRelated_Duration",
            "Time on product-related pages (seconds)"
        )

        bounce_rates = add_numeric_input(
            "BounceRates",
            "Bounce rate"
        )

        exit_rates = add_numeric_input(
            "ExitRates",
            "Exit rate"
        )

        special_day = add_numeric_input(
            "SpecialDay",
            "Special-day closeness"
        )

    # Visitor and session information.

    st.divider()
    st.subheader("2. Visitor and Session Information")

    st.caption(
        "Device, browser, region, and traffic details are automatically "
        "assigned their most frequent categories in the training dataset."
    )

    # Set defaults for the four hidden categorical features.

    operating_system = training_df["OperatingSystems"].mode().iloc[0]
    browser = training_df["Browser"].mode().iloc[0]
    region = training_df["Region"].mode().iloc[0]
    traffic_type = training_df["TrafficType"].mode().iloc[0]

    context_left, context_right = st.columns(2)

    # Left column: Month and Visitor Type.

    with context_left:

        month_order = [
            "Jan", "Feb", "Mar", "Apr", "May", "June",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
        ]

        available_months = (
            training_df["Month"].dropna().unique().tolist()
        )

        month_options = [
            month for month in month_order
            if month in available_months
        ]

        month_names = {
            "Jan": "January",
            "Feb": "February",
            "Mar": "March",
            "Apr": "April",
            "May": "May",
            "June": "June",
            "Jul": "July",
            "Aug": "August",
            "Sep": "September",
            "Oct": "October",
            "Nov": "November",
            "Dec": "December"
        }

        month = st.selectbox(
            "Visit Month",
            options=month_options,
            format_func=lambda x: month_names.get(x, x)
        )

        st.caption(
            "January and April are unavailable because the original "
            "dataset contains no recorded shopping sessions for those "
            "months."
        )

        visitor_options = sorted(
            training_df["VisitorType"].dropna().unique().tolist()
        )

        visitor_type = st.selectbox(
            "Visitor Type",
            options=visitor_options,
            format_func=lambda x: x.replace("_", " ")
        )

    # Right column: Weekend.

    with context_right:

        weekend = st.selectbox(
            "Was the visit on a weekend?",
            options=[False, True],
            format_func=lambda value: "Yes" if value else "No"
        )

    # Prediction button.

    submitted = st.form_submit_button(
        "Predict Purchase",
        type="primary",
        use_container_width=True
    )


# ---------------------------------------------------------------- prediction

if submitted:

    # Build a DataFrame using all 16 model features.

    input_data = pd.DataFrame([{
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "Informational": informational,
        "Informational_Duration": informational_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_related_duration,
        "BounceRates": bounce_rates,
        "ExitRates": exit_rates,
        "SpecialDay": special_day,
        "Month": month,
        "OperatingSystems": operating_system,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic_type,
        "VisitorType": visitor_type,
        "Weekend": weekend
    }])

    # Generate purchase probability.

    purchase_probability = model.predict_proba(input_data)[0][1]

    no_purchase_probability = 1 - purchase_probability

    # Apply the selected threshold from the notebook.

    prediction = int(
        purchase_probability > SELECTED_THRESHOLD
    )

    # Display prediction results.

    st.divider()
    st.subheader("3. Prediction Results")

    if prediction == 1:
        st.success("Prediction: Purchase")
    else:
        st.warning("Prediction: No Purchase")

    # Display probabilities.

    probability_left, probability_right = st.columns(2)

    with probability_left:
        st.metric(
            "Purchase Probability",
            f"{purchase_probability:.1%}"
        )

    with probability_right:
        st.metric(
            "No Purchase Probability",
            f"{no_purchase_probability:.1%}"
        )

    st.write("Estimated likelihood of purchase")
    st.progress(float(purchase_probability))

    # Dynamic business conclusion.

    st.subheader("Business Interpretation")

    if prediction == 1:

        st.write(
            f"The model estimates a {purchase_probability:.1%} "
            "probability that this shopping session will result in "
            "a purchase. Because this exceeds the selected "
            f"{SELECTED_THRESHOLD:.0%} threshold, the session is "
            "classified as a potential purchase."
        )

        st.info(
            "Potential action: Prioritize this session for marketing "
            "review or further engagement analysis. The prediction "
            "does not guarantee a purchase."
        )

    else:

        st.write(
            f"The model estimates a {purchase_probability:.1%} "
            "probability that this shopping session will result in "
            "a purchase. Because this does not exceed the selected "
            f"{SELECTED_THRESHOLD:.0%} threshold, the session is "
            "classified as no purchase."
        )

        st.info(
            "Potential action: Do not prioritize this session based "
            "on this model's purchase prediction alone. A low predicted "
            "probability does not mean a purchase is impossible."
        )

    st.caption(
        "The four automatically assigned categorical features are "
        "held constant. Actual visitor characteristics may differ."
    )


# ---------------------------------------------------------------- application tabs

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "How to Use the App",
    "Model Information",
    "Model Performance",
    "Model Limitations"
])


# ---------------------------------------------------------------- tab 1: instructions

with tab1:

    st.subheader("How to Use the App")

    st.markdown("""
    Follow these steps to generate a purchase prediction:

    1. **Enter Session Activity:** Provide the number of administrative,
       informational, and product-related pages viewed, along with
       their browsing durations.

    2. **Enter Visitor Information:** Select the visit month,
       visitor type, and whether the session occurred on a weekend.

    3. **Automatic Settings:** Operating system, browser, region,
       and traffic type are automatically assigned their most frequent
       categories in the training dataset.

    4. **Generate Prediction:** Click the prediction button to see
       whether the model predicts a purchase and the estimated
       purchase probability.

    5. **Interpret the Result:** Review the business interpretation
       to understand what the prediction could mean for the session.

    **Important:** Predictions are estimates. Actual visitor
    characteristics may differ from the automatically assigned
    categories, and the model may make incorrect predictions.
    """)


# ---------------------------------------------------------------- tab 2: model information

with tab2:

    st.subheader("Model Information")

    st.markdown("""
    **Dataset:** UCI Online Shoppers Purchasing Intention Dataset

    **Prediction Target:** Revenue
    - True: Visitor completed a purchase.
    - False: Visitor did not complete a purchase.

    **Unit of Prediction:** One row per individual online shopping session.

    **Machine Learning Model:** Decision Tree Classifier

    **Input Features:** 16 total features
    - 9 numerical features describing browsing activity and session behavior.
    - 7 categorical features describing visitor and session characteristics.

    **Input Simplification:**
    The app displays 12 user inputs. Four categorical features
    (Operating System, Browser, Region, and Traffic Type) are
    automatically assigned their most frequent categories in the
    training dataset.

    **Preprocessing:**
    - Numerical features: Median imputation and standardization.
    - Categorical features: Most-frequent imputation and one-hot encoding.

    **Selected Prediction Threshold:** 0.30

    The threshold was selected using validation-set F1-score analysis.

    **Saved Model:** model.joblib

    **Important:** The app loads the trained model. It does not
    retrain the model when a user generates a prediction.
    """)


# ---------------------------------------------------------------- tab 3: model performance

with tab3:

    st.subheader("Model Performance")

    st.write(
        "The selected Decision Tree is compared against a baseline "
        "that always predicts no purchase. The final test results "
        "below use the threshold selected during validation."
    )

    # Calculate baseline metrics.

    baseline_accuracy = accuracy_score(
        y_test, baseline_test_predictions
    )

    baseline_precision = precision_score(
        y_test, baseline_test_predictions, zero_division=0
    )

    baseline_recall = recall_score(
        y_test, baseline_test_predictions, zero_division=0
    )

    baseline_f1 = f1_score(
        y_test, baseline_test_predictions, zero_division=0
    )

    # Calculate Decision Tree test metrics.

    test_accuracy = accuracy_score(
        y_test, test_predictions
    )

    test_precision = precision_score(
        y_test, test_predictions, zero_division=0
    )

    test_recall = recall_score(
        y_test, test_predictions, zero_division=0
    )

    test_f1 = f1_score(
        y_test, test_predictions, zero_division=0
    )

    # Display test metrics.

    st.markdown("### Final Test-Set Results")

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

    with metric_col1:
        st.metric(
            "Accuracy",
            f"{test_accuracy:.1%}"
        )

    with metric_col2:
        st.metric(
            "Precision",
            f"{test_precision:.1%}"
        )

    with metric_col3:
        st.metric(
            "Recall",
            f"{test_recall:.1%}"
        )

    with metric_col4:
        st.metric(
            "F1-score",
            f"{test_f1:.1%}"
        )

    st.caption(
        f"Final test evaluation: {len(y_test):,} observations "
        f"at the selected {SELECTED_THRESHOLD:.0%} threshold."
    )

    # Model against baseline.

    st.markdown("### Model vs. Baseline")

    comparison_df = pd.DataFrame({
        "Model": ["Baseline", "Decision Tree"],
        "Accuracy": [baseline_accuracy, test_accuracy],
        "Precision": [baseline_precision, test_precision],
        "Recall": [baseline_recall, test_recall],
        "F1-score": [baseline_f1, test_f1]
    })

    st.dataframe(
        comparison_df.style.format({
            "Accuracy": "{:.1%}",
            "Precision": "{:.1%}",
            "Recall": "{:.1%}",
            "F1-score": "{:.1%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "The baseline predicts no purchase for every session. "
        "Its accuracy is higher because non-purchasing sessions "
        "make up most of the dataset, but it identifies no purchases."
    )

    # Test confusion matrix at selected threshold.

    st.markdown("### Test Confusion Matrix")

    test_cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=test_cm,
        display_labels=["No Purchase", "Purchase"]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"Test Confusion Matrix - Threshold {SELECTED_THRESHOLD:.2f}"
    )

    st.pyplot(fig)
    plt.close(fig)

    tn, fp, fn, tp = test_cm.ravel()

    # Explain the four outcomes.

    st.markdown("### What the Mistakes Mean")

    error_col1, error_col2 = st.columns(2)

    with error_col1:

        st.metric(
            "Correctly Identified Purchases",
            f"{tp:,}"
        )

        st.metric(
            "Missed Purchases (False Negatives)",
            f"{fn:,}"
        )

    with error_col2:

        st.metric(
            "Incorrect Purchase Predictions (False Positives)",
            f"{fp:,}"
        )

        st.metric(
            "Correctly Identified Non-Purchases",
            f"{tn:,}"
        )

    st.markdown("""
    **False Positive:** The model predicts a purchase, but the
    visitor does not actually purchase. In a marketing context,
    this could lead to unnecessary outreach or wasted marketing effort.

    **False Negative:** The model predicts no purchase, but the
    visitor actually purchases. This means a potential purchasing
    session is not identified.

    The relative financial costs of these mistakes have not been
    established from the dataset. A business would need to provide
    actual campaign and opportunity costs before assigning dollar
    values to these errors.
    """)

    # Interactive threshold analysis.
    # Use validation data to avoid repeatedly tuning against the test set.

    st.markdown("### Explore the Prediction Threshold")

    st.write(
        "Move the slider to see how changing the threshold affects "
        "precision, recall, accuracy, and the confusion matrix. "
        "These interactive results use the validation dataset, "
        "not the final test dataset."
    )

    interactive_threshold = st.slider(
        "Prediction Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(SELECTED_THRESHOLD),
        step=0.05,
        help=(
            "A lower threshold identifies more potential purchases "
            "but may create more false positives."
        )
    )

    # Generate validation predictions using the selected slider value.

    val_predictions = (
        val_probabilities > interactive_threshold
    ).astype(int)

    # Calculate validation metrics.

    val_accuracy = accuracy_score(
        y_val, val_predictions
    )

    val_precision = precision_score(
        y_val, val_predictions, zero_division=0
    )

    val_recall = recall_score(
        y_val, val_predictions, zero_division=0
    )

    val_f1 = f1_score(
        y_val, val_predictions, zero_division=0
    )

    # Display interactive metrics.

    slider_col1, slider_col2, slider_col3, slider_col4 = st.columns(4)

    with slider_col1:
        st.metric(
            "Validation Accuracy",
            f"{val_accuracy:.1%}"
        )

    with slider_col2:
        st.metric(
            "Validation Precision",
            f"{val_precision:.1%}"
        )

    with slider_col3:
        st.metric(
            "Validation Recall",
            f"{val_recall:.1%}"
        )

    with slider_col4:
        st.metric(
            "Validation F1-score",
            f"{val_f1:.1%}"
        )

    # Display interactive validation confusion matrix.

    val_cm = confusion_matrix(
        y_val,
        val_predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=val_cm,
        display_labels=["No Purchase", "Purchase"]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"Validation Confusion Matrix - Threshold "
        f"{interactive_threshold:.2f}"
    )

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "The notebook selected 0.30 because it produced the highest "
        "F1-score among the five thresholds evaluated. Moving this "
        "slider does not change the saved model or the final test results."
    )


# ---------------------------------------------------------------- tab 4: model limitations

with tab4:

    st.subheader("Model Limitations")

    st.write(
        "The model can help identify patterns associated with "
        "purchasing sessions, but its predictions have important "
        "limitations."
    )

    # Class imbalance.

    st.markdown("### 1. Imbalanced Target Variable")

    purchase_rate = y.mean()
    nonpurchase_rate = 1 - purchase_rate

    imbalance_col1, imbalance_col2 = st.columns(2)

    with imbalance_col1:
        st.metric(
            "Purchasing Sessions",
            f"{purchase_rate:.1%}"
        )

    with imbalance_col2:
        st.metric(
            "Non-Purchasing Sessions",
            f"{nonpurchase_rate:.1%}"
        )

    st.write(
        "Only about 15.5% of the original sessions resulted in "
        "purchases. This imbalance makes accuracy alone misleading "
        "and contributes to the model's difficulty identifying "
        "purchasing sessions."
    )

    # Weakest-performing segment.

    st.markdown("### 2. Weakest-Performing Segment")

    st.write(
        "The following analysis compares purchase recall across "
        "visitor and session groups in the test dataset. "
        "Only groups with at least 20 actual purchasing sessions "
        "are considered."
    )

    segment_results = []

    segment_columns = [
        "VisitorType",
        "Month",
        "Weekend"
    ]

    test_analysis = X_test.copy()

    test_analysis["Actual"] = y_test.values
    test_analysis["Predicted"] = test_predictions

    for column in segment_columns:

        for group_value, group in test_analysis.groupby(column):

            actual_purchases = int(group["Actual"].sum())

            if actual_purchases >= 20:

                group_recall = recall_score(
                    group["Actual"],
                    group["Predicted"],
                    zero_division=0
                )

                segment_results.append({
                    "Feature": column,
                    "Segment": str(group_value),
                    "Sessions": len(group),
                    "Actual Purchases": actual_purchases,
                    "Purchase Recall": group_recall
                })

    if segment_results:

        segment_df = pd.DataFrame(segment_results)

        weakest_segment = segment_df.sort_values(
            "Purchase Recall",
            ascending=True
        ).iloc[0]

        st.warning(
            f"The lowest observed purchase recall was for "
            f"{weakest_segment['Feature']} = "
            f"{weakest_segment['Segment']}: "
            f"{weakest_segment['Purchase Recall']:.1%} recall "
            f"across {int(weakest_segment['Actual Purchases'])} "
            "actual purchases."
        )

        st.dataframe(
            segment_df.sort_values(
                "Purchase Recall",
                ascending=True
            ).style.format({
                "Purchase Recall": "{:.1%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "This is an exploratory comparison of selected groups, "
            "not proof that the model will perform the same way "
            "for future visitors."
        )

    else:

        st.info(
            "There were not enough actual purchases in the examined "
            "groups to identify a weakest-performing segment."
        )

    # Training input ranges.

    st.markdown("### 3. Training Data Input Ranges")

    st.write(
        "The numerical input fields are restricted to the ranges "
        "observed in the training dataset."
    )

    range_rows = []

    for feature in numeric_features:

        range_rows.append({
            "Feature": feature,
            "Minimum": training_df[feature].min(),
            "Maximum": training_df[feature].max()
        })

    range_df = pd.DataFrame(range_rows)

    st.dataframe(
        range_df,
        use_container_width=True,
        hide_index=True
    )

    st.write(
        "Categorical inputs are also restricted to categories "
        "observed in the training data. Four categorical features "
        "are automatically assigned their most frequent training "
        "categories."
    )

    # When not to trust the model.

    st.markdown("### 4. When Not to Trust the Prediction")

    st.markdown("""
    - **Unusual visitors:** The model may perform differently for
      visitor groups that were less represented in the training data.

    - **Changing shopping behavior:** The model was developed using
      historical data and may not reflect future changes in customer
      behavior, website design, or marketing strategies.

    - **Hidden categorical inputs:** Operating system, browser,
      region, and traffic type are automatically assigned default
      values. Actual visitor characteristics may differ.

    - **Low-confidence decisions:** The predicted probability is
      an estimate, not a guarantee that a purchase will occur.

    - **Business decisions:** The model has not been validated for
      automated marketing decisions or financial decisions.
    """)

    st.warning(
        "This application is an educational prototype. Its "
        "predictions should not be treated as confirmed purchasing "
        "behavior or used as the sole basis for business decisions."
    )
