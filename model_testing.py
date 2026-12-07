# MODEL TESTING - Requirements 10 & 11 (Jason)
# Uses: model, X_test, y_test        
#       count_vectorizer, tfidf      


from sklearn.metrics import confusion_matrix, accuracy_score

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
    "Party Rock Anthem still makes me want to shuffle in 2026",     # not spam
    "The robot guy dancing is the best part of the video",          # not spam
    "This song was everywhere at my school back in the day",        # not spam
    "LMFAO really knew how to make a party song",                   # not spam
    "Check out my channel and subscribe, I make shuffle videos!!!", # spam
    "Like this comment if you want free gift cards, link in bio",   # spam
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
