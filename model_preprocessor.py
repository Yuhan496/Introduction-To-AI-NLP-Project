from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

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