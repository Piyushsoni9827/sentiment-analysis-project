import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

data = {
    "text": [
        "I love this product", "This is amazing", "Very happy",
        "Worst experience", "I hate this", "Very bad service",
        "Not good", "Excellent quality", "Poor performance", "I like it"
    ],
    "label": [1,1,1,0,0,0,0,1,0,1]
}

df = pd.DataFrame(data)

X = df["text"]
y = df["label"]

cv = CountVectorizer()
X = cv.fit_transform(X)

model = MultinomialNB()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(cv, open("vectorizer.pkl", "wb"))

print("Model trained successfully")
