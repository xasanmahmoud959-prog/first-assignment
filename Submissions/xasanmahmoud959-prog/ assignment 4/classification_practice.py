
# ============================================================
# STEP 2: TRAINING AND EVALUATING CLASSIFIERS
# ============================================================

# Import the libraries needed for classification.

import pandas as pd
import numpy as np

# Split the dataset into training and testing sets.
from sklearn.model_selection import train_test_split

# Convert text into  numerical   features.
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

# Machine Learning classification algorithms.
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

# Pipeline combines text processing and classification.
from sklearn.pipeline import Pipeline

# Evaluation metrics.
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ------------------------------------------------------------
# 1. FILE PATH AND SETTINGS
# ------------------------------------------------------------

# Load the cleaned dataset created by the first script.
data_file = "dataset/clean_sms_spam_practice.csv"

# Settings required by the assignment.
TEST_SIZE = 0.2
RANDOM_STATE = 7


# ------------------------------------------------------------
# 2. LOAD THE CLEANED DATASET
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 1: LOADING THE CLEANED SMS DATASET")
print("=" * 70)

# Read the cleaned CSV file.
df = pd.read_csv(data_file)

# Remove any rows with missing text or labels.
df = df.dropna(subset=["text", "label"]).copy()

# Ensure messages are strings.
df["text"] = df["text"].astype(str)

# Standardize labels.
df["label"] = df["label"].astype(str).str.lower().str.strip()

# Display the dataset information.
print("\nDataset preview:")
print(df.head())

print("\nTotal messages:")
print(len(df))

print("\nLabel counts:")
print(df["label"].value_counts())


# Check that the dataset contains both required classes.
if set(df["label"].unique()) != {"ham", "spam"}:
    raise ValueError(
        "This script expects two labels: 'ham' and 'spam'. "
        f"Found: {df['label'].unique()}"
    )


# ------------------------------------------------------------
# 3. SEPARATE TEXT AND LABELS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 2: PREPARING FEATURES AND LABELS")
print("=" * 70)

# X contains the SMS messages.
X = df["text"]

# y contains the correct categories.
y = df["label"]

print("\nFeatures (X): SMS messages")
print("Target (y): Spam or Ham")


# ------------------------------------------------------------
# 4. TRAIN / TEST SPLIT
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 3: SPLITTING THE DATASET")
print("=" * 70)

# Split the dataset:
# 80% for training and 20% for testing.
# random_state=7 makes the split reproducible.
# stratify=y maintains similar class proportions.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# Display the sizes of both datasets.
print("\nTraining set size:")
print(len(X_train))

print("\nTesting set size:")
print(len(X_test))

# Calculate the spam percentage in each set.
train_spam_share = (y_train == "spam").mean() * 100
test_spam_share = (y_test == "spam").mean() * 100

print("\nSpam share in training set:")
print(f"{train_spam_share:.2f}%")

print("\nSpam share in testing set:")
print(f"{test_spam_share:.2f}%")


# ------------------------------------------------------------
# 5. CREATE THE FIVE CLASSIFICATION PIPELINES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 4: CREATING FIVE CLASSIFICATION MODELS")
print("=" * 70)

# Model 1:
# CountVectorizer converts words into word-count features.
# MultinomialNB learns probabilities from these counts.

model_1 = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])


# Model 2:
# TF-IDF gives words numerical weights.
# MultinomialNB uses these features for classification.

model_2 = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])


# Model 3:
# TF-IDF + standard Logistic Regression.

model_3 = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])


# Model 4:
# TF-IDF + Logistic Regression with balanced class weights.
# Balanced weights help the model pay more attention
# to the minority class.

model_4 = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])


# Model 5:
# TF-IDF removes common English stop words.
# Balanced Logistic Regression performs classification.

model_5 = Pipeline([
    ("vectorizer", TfidfVectorizer(stop_words="english")),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])


# Store the five models in one list.
models = [
    ("Model 1: CountVectorizer + MultinomialNB", model_1),
    ("Model 2: TF-IDF + MultinomialNB", model_2),
    ("Model 3: TF-IDF + Logistic Regression", model_3),
    ("Model 4: TF-IDF + Balanced Logistic Regression", model_4),
    ("Model 5: TF-IDF + Stopwords + Balanced Logistic Regression", model_5)
]


# ------------------------------------------------------------
# 6. TRAIN AND EVALUATE ALL FIVE MODELS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 5: TRAINING AND EVALUATING THE MODELS")
print("=" * 70)

# Dictionaries to store predictions and evaluation results.
predictions = {}
results = {}

# Train each model using the same training data.
for name, model in models:

    print("\n" + "-" * 70)
    print(name)
    print("-" * 70)

    # Train the model.
    model.fit(X_train, y_train)

    # Predict labels for unseen test messages.
    y_pred = model.predict(X_test)

    # Store the model and its predictions.
    predictions[name] = y_pred

    # Calculate evaluation metrics.
    accuracy = accuracy_score(y_test, y_pred)

    spam_precision = precision_score(
        y_test, y_pred,
        pos_label="spam",
        zero_division=0
    )

    spam_recall = recall_score(
        y_test, y_pred,
        pos_label="spam",
        zero_division=0
    )

    spam_f1 = f1_score(
        y_test, y_pred,
        pos_label="spam",
        zero_division=0
    )

    # Save the results for comparison.
    results[name] = {
        "Accuracy": accuracy,
        "Spam Precision": spam_precision,
        "Spam Recall": spam_recall,
        "Spam F1": spam_f1
    }

    # Print the complete classification report.
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=["ham", "spam"],
            zero_division=0
        )
    )


# ------------------------------------------------------------
# 7. COMPARE THE FIVE MODELS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 6: MODEL COMPARISON")
print("=" * 70)

# Convert the results dictionary into a DataFrame.
comparison = pd.DataFrame(results).T

# Print the comparison table.
print("\nPerformance comparison:")
print(comparison.to_string(float_format=lambda x: f"{x:.4f}"))

# Identify the model with the highest spam recall.
best_recall_model = comparison["Spam Recall"].idxmax()

print("\nModel with the highest spam recall:")
print(best_recall_model)

print(
    f"Spam Recall: "
    f"{comparison.loc[best_recall_model, 'Spam Recall']:.4f}"
)

# Compare CountVectorizer and TF-IDF with Naive Bayes.
print("\nNaive Bayes comparison:")

print(
    "CountVectorizer spam F1:",
    f"{comparison.iloc[0]['Spam F1']:.4f}"
)

print(
    "TF-IDF spam F1:",
    f"{comparison.iloc[1]['Spam F1']:.4f}"
)


# ------------------------------------------------------------
# 8. CONFUSION MATRIX - MODEL 3 AND MODEL 4
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 7: CONFUSION MATRICES")
print("=" * 70)

# Model 3 predictions.
model_3_predictions = predictions[
    "Model 3: TF-IDF + Logistic Regression"
]

# Model 4 predictions.
model_4_predictions = predictions[
    "Model 4: TF-IDF + Balanced Logistic Regression"
]

# Display confusion matrices in the order:
# Rows = actual labels, columns = predicted labels.
# Label order: ham, spam.

for model_name, y_pred in [
    ("MODEL 3", model_3_predictions),
    ("MODEL 4", model_4_predictions)
]:

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["ham", "spam"]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\n" + model_name)
    print("Confusion Matrix:")
    print(cm)

    print("\nConfusion Matrix Values:")
    print(f"True Negative (TN): {tn}")
    print(f"False Positive (FP): {fp}")
    print(f"False Negative (FN): {fn}")
    print(f"True Positive (TP): {tp}")


# ------------------------------------------------------------
# 9. MANUAL METRIC CALCULATIONS - MODEL 4
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 8: MANUAL PRECISION, RECALL AND F1 CALCULATION")
print("=" * 70)

# Get the confusion matrix of Model 4.
cm_4 = confusion_matrix(
    y_test,
    model_4_predictions,
    labels=["ham", "spam"]
)

tn, fp, fn, tp = cm_4.ravel()

# Precision = TP / (TP + FP)
if (tp + fp) > 0:
    manual_precision = tp / (tp + fp)
else:
    manual_precision = 0

# Recall = TP / (TP + FN)
if (tp + fn) > 0:
    manual_recall = tp / (tp + fn)
else:
    manual_recall = 0

# F1 = 2 * (Precision * Recall) / (Precision + Recall)
if (manual_precision + manual_recall) > 0:
    manual_f1 = (
        2 * manual_precision * manual_recall
        / (manual_precision + manual_recall)
    )
else:
    manual_f1 = 0

print("\nPrecision calculation:")
print(f"TP / (TP + FP) = {tp} / ({tp} + {fp})")
print(f"Precision = {manual_precision:.4f}")

print("\nRecall calculation:")
print(f"TP / (TP + FN) = {tp} / ({tp} + {fn})")
print(f"Recall = {manual_recall:.4f}")

print("\nF1 calculation:")
print(
    f"2 * ({manual_precision:.4f} * {manual_recall:.4f}) "
    f"/ ({manual_precision:.4f} + {manual_recall:.4f})"
)
print(f"F1 = {manual_f1:.4f}")


# ------------------------------------------------------------
# 10. CLASS IMBALANCE COMPARISON
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 9: CLASS IMBALANCE - MODEL 3 VS MODEL 4")
print("=" * 70)

# Get Model 3 confusion matrix values.
cm_3 = confusion_matrix(
    y_test,
    model_3_predictions,
    labels=["ham", "spam"]
)

tn_3, fp_3, fn_3, tp_3 = cm_3.ravel()

# Get Model 4 confusion matrix values.
tn_4, fp_4, fn_4, tp_4 = cm_4.ravel()

# Compare the number of detected spam messages.
additional_spam = tp_4 - tp_3

# Compare the number of false alarms.
additional_false_alarms = fp_4 - fp_3

print("\nAdditional spam messages caught by Model 4:")
print(additional_spam)

print("\nAdditional false alarms caused by Model 4:")
print(additional_false_alarms)

print("\nPositive differences mean an increase.")
print("Negative differences mean a decrease.")


# ------------------------------------------------------------
# 11. INSPECT WHAT MODEL 4 LEARNED
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 10: INSPECTING MODEL 4 FEATURE WEIGHTS")
print("=" * 70)

# Get the fitted TF-IDF vectorizer.
vectorizer = model_4.named_steps["vectorizer"]

# Get the fitted Logistic Regression classifier.
classifier = model_4.named_steps["classifier"]

# Obtain the feature names (words).
feature_names = np.array(
    vectorizer.get_feature_names_out()
)

# Get the learned coefficients.
# With classes ordered as ham, spam, positive coefficients
# indicate a stronger association with spam.
weights = classifier.coef_[0]

# Find the ten largest positive weights.
positive_indices = np.argsort(weights)[-10:][::-1]

# Find the ten largest negative weights.
negative_indices = np.argsort(weights)[:10]

print("\n10 words with the largest positive weights:")
print("(Words associated with SPAM)")

for index in positive_indices:
    print(
        f"{feature_names[index]:<25} "
        f"Weight: {weights[index]:.4f}"
    )

print("\n10 words with the largest negative weights:")
print("(Words associated with HAM)")

for index in negative_indices:
    print(
        f"{feature_names[index]:<25} "
        f"Weight: {weights[index]:.4f}"
    )


# ------------------------------------------------------------
# 12. ERROR ANALYSIS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 11: ERROR ANALYSIS")
print("=" * 70)

# Create a table containing actual and predicted labels.
error_analysis = pd.DataFrame({
    "message": X_test.to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": model_4_predictions
})

# False negatives:
# Actual spam, predicted as ham.
missed_spam = error_analysis[
    (error_analysis["actual"] == "spam") &
    (error_analysis["predicted"] == "ham")
]

# False positives:
# Actual ham, predicted as spam.
false_alarms = error_analysis[
    (error_analysis["actual"] == "ham") &
    (error_analysis["predicted"] == "spam")
]

print("\nFive missed spam messages:")
print("(False Negatives)")

if len(missed_spam) == 0:
    print("No missed spam messages were found.")
else:
    for i, message in enumerate(
        missed_spam["message"].head(5),
        start=1
    ):
        print(f"\n{i}. {message}")


print("\nFive false alarm messages:")
print("(False Positives)")

if len(false_alarms) == 0:
    print("No false alarm messages were found.")
else:
    for i, message in enumerate(
        false_alarms["message"].head(5),
        start=1
    ):
        print(f"\n{i}. {message}")


# ------------------------------------------------------------
# 13. TEST FIVE NEW MESSAGES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 12: TESTING FIVE NEW MESSAGES")
print("=" * 70)

# Five new messages created for this assignment.
# They are not part of the training or test dataset.

new_messages = [
    "Congratulations! You have won a free prize. Claim it now!",
    "URGENT! You have been selected for a cash reward. Reply NOW!",
    "Hey, are we still meeting after class today?",
    "I will call you when I get home. Thank you!",
    "Limited offer! Get your free gift today by clicking this link!"
]

# Predict the class and spam probability for each message.
for i, message in enumerate(new_messages, start=1):

    # Predict the label.
    prediction = model_4.predict([message])[0]

    # Calculate class probabilities.
    probabilities = model_4.predict_proba([message])[0]

    # Find the position of the spam class.
    spam_index = list(classifier.classes_).index("spam")

    # Extract spam probability.
    spam_probability = probabilities[spam_index]

    print(f"\nMessage {i}:")
    print(f"Text: {message}")
    print(f"Prediction: {prediction}")
    print(f"Spam probability: {spam_probability:.4f}")


# ------------------------------------------------------------
# 14. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CLASSIFICATION PRACTICE COMPLETED")
print("=" * 70)

print("Five models were trained and evaluated.")
print("Their performance was compared.")
print("Confusion matrices and manual metrics were calculated.")
print("Feature weights and classification errors were inspected.")
print("Five new SMS messages were tested.")

print("\nAll classification tasks completed successfully!")
print("=" * 70)
