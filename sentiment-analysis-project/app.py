import pickle

model = pickle.load(open("model.pkl", "rb"))
cv = pickle.load(open("vectorizer.pkl", "rb"))

while True:
    text = input("Enter a sentence (or type exit): ")
    if text == "exit":
        break

    data = cv.transform([text])
    prediction = model.predict(data)

    if prediction[0] == 1:
        print("Sentiment: Positive 😊")
    else:
        print("Sentiment: Negative 😠")
