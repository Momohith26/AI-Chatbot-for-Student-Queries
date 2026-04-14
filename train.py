import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Load the dataset
with open('dataset.json', 'r') as file:
    data = json.load(file)

sentences = []
labels = []
classes = []

# Extract patterns and their corresponding intents (tags)
for intent in data['intents']:
    if intent['tag'] not in classes:
        classes.append(intent['tag'])
    for pattern in intent['patterns']:
        sentences.append(pattern)
        labels.append(intent['tag'])

# 2. Text Normalization & Vectorization (TF-IDF)
# 'stop_words='english'' automatically removes common words like 'is', 'the', 'a'
vectorizer = TfidfVectorizer(lowercase=True, stop_words='english')
X = vectorizer.fit_transform(sentences)

# 3. Train NLP Model (Intent Classification)
# Using Logistic Regression for fast, accurate text classification
model = LogisticRegression(max_iter=200)
model.fit(X, labels)

# 4. Save the model and vectorizer for the backend API
with open('chatbot_model.pkl', 'wb') as f:
    pickle.dump((vectorizer, model, classes), f)

print("Model trained and saved successfully as chatbot_model.pkl!")