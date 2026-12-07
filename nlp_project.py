# -*- coding: utf-8 -*-
"""
Created on Sat Dec  5 14:43:16 2026

@author: arman
@author: dal
@author: jason
@author: yuhan
"""

import pandas as pd
import matplotlib.pyplot as plt
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score


# --- Basic Data Exploration (Basic Data Exploration - Copy.py)

# COMP237 - NLP Group Project
# Basic Data Exploration

# Load the YouTube comments dataset
df = pd.read_csv("Youtube03-LMFAO.csv")

# Display the first five rows
print(df.head().to_string())

# Display dataset dimensions
print("\nDataset dimensions:")
print(df.shape)

# Display column names
print("\nColumn names:")
print(df.columns.tolist())

# Display data types
print("\nData types:")
print(df.dtypes)

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Count spam and non-spam comments
print("\nClass distribution:")
print(df["CLASS"].value_counts().sort_index())

# Calculate class percentages
print("\nClass percentages:")
print(df["CLASS"].value_counts(normalize=True).sort_index() * 100)

# Plot class distribution
class_counts = df["CLASS"].value_counts().sort_index()

class_counts.plot(kind="bar", title="Spam vs Non-Spam Comments")

plt.xlabel("Comment Classification")
plt.ylabel("Number of Comments")
plt.xticks([0, 1], ["Non-Spam", "Spam"], rotation=0)
plt.tight_layout()
plt.show()

# Display sample non-spam comments
print("\nSample non-spam comments:")
print(df[df["CLASS"] == 0]["CONTENT"].head())

# Display sample spam comments
print("\nSample spam comments:")
print(df[df["CLASS"] == 1]["CONTENT"].head())

# ---


# --- Model Training: Shuffle and Split (model_training.py)

# Select the original comment text and labels before preprocessing.
data = df[["CONTENT", "CLASS"]]

print("Before shuffling:")
print(data.iloc[:10])

# Shuffle the rows while keeping each comment paired with its label.
data = data.sample(frac=1, random_state=10)
print("\nAfter shuffling:")
print(data.iloc[:10])

data = data.reset_index(drop=True)
print("\nAfter resetting index:")
print(data.iloc[:10])

# Split the raw data using pandas: 75% training and 25% testing.
split_index = int(len(data) * 0.75)
train_data = data.iloc[:split_index]
test_data = data.iloc[split_index:]

# The preprocessor reads CONTENT and creates X_train and X_test.
y_train = train_data["CLASS"]
y_test = test_data["CLASS"]

print("Training shape:", train_data.shape)
print("Testing shape:", test_data.shape)

# ---


# --- Model Preprocessing (model_preprocessor.py)

# Prepare the data using NLTK and Bag of Words
tokenizer = RegexpTokenizer(r"(?u)\b\w\w+\b")

count_vectorizer = CountVectorizer(
    tokenizer=tokenizer.tokenize,
    token_pattern=None,
    lowercase=True
)

train_tc = count_vectorizer.fit_transform(train_data["CONTENT"])
test_tc = count_vectorizer.transform(test_data["CONTENT"])

# Present initial features
print("Initial training shape:", train_tc.shape)
print("Initial testing shape:", test_tc.shape)
print("Vocabulary size:", len(count_vectorizer.vocabulary_))
print("Sample features:", count_vectorizer.get_feature_names_out()[:20])

# Transform the data using TF-IDF
tfidf = TfidfTransformer()
X_train = tfidf.fit_transform(train_tc)
X_test = tfidf.transform(test_tc)

print("Final training shape:", X_train.shape)
print("Final testing shape:", X_test.shape)
print("Sample TF-IDF values:", X_train.data[:10])

# ---


# --- Model Training: Fit and Cross-Validation (model_training.py)

# Train using the TF-IDF features created by model_preprocessor.py.
model = MultinomialNB().fit(X_train, y_train)

# Five-fold cross-validation on the precomputed training features.
scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
print("Cross-validation scores:", scores)
print("Mean accuracy:", scores.mean())

# ---


# --- Model Testing (model_testing.py)

# MODEL TESTING - Requirements 10 & 11 (Jason)
# Uses: model, X_test, y_test
#       count_vectorizer, tfidf

# Requirement 10: test the model on the test data

# Predict spam (1) or not spam (0) for every comment in the test set
y_pred = model.predict(X_test)

# Confusion matrix layout (rows = actual, columns = predicted):
#   [[True Negative   False Positive]
#    [False Negative  True Positive ]]
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Accuracy = correct predictions / total predictions
print("\nAccuracy on test data:", accuracy_score(y_test, y_pred))

# Requirement 11: classify 6 new comments

# 4 non-spam comments followed by 2 spam comments
new_comments = [
    "Party Rock Anthem still makes me want to shuffle in 2026",  # not spam
    "The robot guy dancing is the best part of the video",  # not spam
    "This song was everywhere at my school back in the day",  # not spam
    "LMFAO really knew how to make a party song",  # not spam
    "Check out my channel and subscribe, I make shuffle videos!!!",  # spam
    "Like this comment if you want free gift cards, link in bio",  # spam
]

# Convert the new comments the same way the training data was converted.
# use transform(), NOT fit_transform(), so the comments are
# measured against the SAME vocabulary the model was trained on.
new_features = tfidf.transform(count_vectorizer.transform(new_comments))

# Predict the class of each new comment
new_predictions = model.predict(new_features.toarray())

# Print each comment with its predicted label
print("\nPredictions on new comments:")
for i in range(len(new_comments)):
    if new_predictions[i] == 1:
        print("SPAM     ->", new_comments[i])
    else:
        print("NOT SPAM ->", new_comments[i])

# ---
