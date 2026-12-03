import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score

#6. shuffle the dataset
data = pd.DataFrame(X_tf_idf.toarray())
data["CLASS"] = df["CLASS"].to_numpy()
data = data.sample(frac=1, random_state = 10)
data = data.reset_index()

#7. split the dataset
split_index = int(len(data) * 0.75)
train_data = data.iloc[:split_index]
test_data = data.iloc[split_index:]
X_train = train_data.drop(columns=['CLASS'])
y_train = train_data["CLASS"]
X_test = train_data.drop(columns=['CLASS'])
y_test = train_data["CLASS"]

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

#8. fit training data into classifier
model = MultinomialNB()
model.fit(X_train, y_train)

#9. cross validation
scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")

print("Cross validation score: ", scores)
print("Mean accuracy: ", scores.mean())

