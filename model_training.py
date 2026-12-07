import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score

data = pd.DataFrame(X_tf_idf.toarray())
data["CLASS"] = df["CLASS"].to_numpy()
print("Before shuffling:")
print(data.iloc[:10, [830, 606, 595, 173, 952, -1]])
data = data.sample(frac=1, random_state = 10)
print("\nAfter shuffling:")
print(data.iloc[:10, [830, 606, 595, 173, 952, -1]])
data = data.reset_index(drop=True)
print("\nAfter resetting index:")
print(data.iloc[:10, [0, 830, 606, 595, 173, 952, -1]])

split_index = int(len(data) * 0.75)
train_data = data.iloc[:split_index]
test_data = data.iloc[split_index:]
X_train = train_data.drop(columns=['CLASS'])
y_train = train_data["CLASS"]
X_test = test_data.drop(columns=['CLASS'])
y_test = test_data["CLASS"]

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

model = MultinomialNB()
model.fit(X_train, y_train)

scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
print("Cross validation score: ", scores)
print("Mean accuracy: ", scores.mean())


