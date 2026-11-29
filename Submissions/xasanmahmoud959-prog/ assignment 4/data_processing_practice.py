
# ============================================================
# ASSIGNMENT 4 - CLASSICAL CLASSIFICATION
# STEP 1: DATA EXPLORATION AND CLEANING
# ============================================================

# Import pandas.
# Pandas helps us read, explore, clean, and save tabular data.
import pandas as pd


# ------------------------------------------------------------
# 1. FILE PATHS
# ------------------------------------------------------------

# The original dataset we want to explore.
input_file = "dataset/sms_spam.csv"

# The cleaned dataset we will create and save.
output_file = "dataset/clean_sms_spam_practice.csv"


# ------------------------------------------------------------
# 2. LOAD THE DATASET
# ------------------------------------------------------------

print("=" * 60)
print("STEP 1: LOADING THE SMS DATASET")
print("=" * 60)

# Read the CSV file into a DataFrame.
df = pd.read_csv(input_file)

# Display the first five rows to see what the dataset looks like.
print("\nFirst 5 rows:")
print(df.head())


# ------------------------------------------------------------
# 3. IDENTIFY THE TEXT AND LABEL COLUMNS
# ------------------------------------------------------------

# Some SMS datasets use columns named v1 and v2.
# Others use names such as label and text.
# This code supports common column naming formats.

# Convert column names to lowercase for easier identification.
columns = {str(col).strip().lower(): col for col in df.columns}

# Find the column that contains the labels.
label_column = next(
    (columns[name] for name in ["label", "v1", "category", "class"]
     if name in columns),
    None
)

# Find the column that contains the messages.
text_column = next(
    (columns[name] for name in ["text", "v2", "message", "sms"]
     if name in columns),
    None
)

# Check whether the expected columns were found.
if label_column is None or text_column is None:
    raise ValueError(
        f"Could not identify text and label columns. "
        f"Available columns: {list(df.columns)}"
    )

# Keep only the two columns needed for this assignment.
# Rename them to standard names: label and text.
df = df[[label_column, text_column]].rename(
    columns={
        label_column: "label",
        text_column: "text"
    }
)


# ------------------------------------------------------------
# 4. EXPLORE THE DATASET
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("STEP 2: DATA EXPLORATION")
print("=" * 60)

# Print the total number of rows in the original dataset.
print("\nTotal number of rows:")
print(len(df))


# ------------------------------------------------------------
# 5. CHECK MISSING TEXT
# ------------------------------------------------------------

# Missing text means a row has no message.
# isna() identifies missing values.
# sum() counts how many missing text values exist.

missing_text = df["text"].isna().sum()

print("\nMissing text messages:")
print(missing_text)


# ------------------------------------------------------------
# 6. CHECK DUPLICATE MESSAGES
# ------------------------------------------------------------

# duplicated() identifies repeated messages in the text column.
# sum() counts how many duplicate text rows exist.

duplicate_text = df["text"].duplicated().sum()

print("\nDuplicate messages:")
print(duplicate_text)


# ------------------------------------------------------------
# 7. CHECK LABEL COUNTS
# ------------------------------------------------------------

# value_counts() counts the number of messages in each class.
# The labels usually include spam and ham.

print("\nLabel counts:")
print(df["label"].value_counts(dropna=False))


# ------------------------------------------------------------
# 8. CALCULATE THE SPAM SHARE
# ------------------------------------------------------------

# Convert labels to lowercase strings.
# Then check how many labels are equal to "spam".
# mean() calculates the proportion of spam messages.

spam_share = (
    df["label"].astype(str).str.lower().str.strip() == "spam"
).mean() * 100

print("\nSpam share in the original dataset:")
print(f"{spam_share:.2f}%")


# ------------------------------------------------------------
# 9. CLEAN THE DATASET
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("STEP 3: CLEANING THE DATA")
print("=" * 60)

# Store the original number of rows before cleaning.
original_rows = len(df)

# Remove rows where the message text is missing.
df = df.dropna(subset=["text"]).copy()

# Convert the text column to strings.
# This makes sure all messages are treated as text.
df["text"] = df["text"].astype(str)

# Remove duplicate messages.
# Keep the first occurrence of each message.
df = df.drop_duplicates(subset=["text"])

# Reset the row index after cleaning.
df = df.reset_index(drop=True)


# ------------------------------------------------------------
# 10. DISPLAY CLEANING RESULTS
# ------------------------------------------------------------

# Calculate how many rows were removed.
removed_rows = original_rows - len(df)

print("\nRows before cleaning:")
print(original_rows)

print("\nRows removed:")
print(removed_rows)

print("\nRows after cleaning:")
print(len(df))

print("\nLabel counts after cleaning:")
print(df["label"].value_counts())


# ------------------------------------------------------------
# 11. SAVE THE CLEANED DATASET
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("STEP 4: SAVING THE CLEANED DATASET")
print("=" * 60)

# Save the cleaned dataset as a CSV file.
# index=False prevents pandas from saving an extra index column.
df.to_csv(output_file, index=False)

print("\nCleaned dataset saved successfully!")
print(f"File location: {output_file}")


# ------------------------------------------------------------
# 12. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATA PROCESSING COMPLETED")
print("=" * 60)

print("The dataset has been explored and cleaned.")
print("Missing text rows and duplicate messages were removed.")
print("The cleaned CSV is ready for classification.")
print("=" * 60)
