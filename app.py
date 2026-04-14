from flask import Flask, request, jsonify, render_template
import pickle
import json
import random
import os

app = Flask(__name__)

# Load the trained model and dataset
if os.path.exists('chatbot_model.pkl'):
    with open('chatbot_model.pkl', 'rb') as f:
        vectorizer, model, classes = pickle.load(f)
else:
    print("Please run train.py first to generate the model!")

with open('dataset.json', 'r') as file:
    intents_data = json.load(file)

def get_response(predicted_intent):
    for intent in intents_data['intents']:
        if intent['tag'] == predicted_intent:
            return random.choice(intent['responses'])
    return "I'm sorry, I don't understand that. Could you rephrase?"

@app.route('/')
def home():
    # Serves the Web UI
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    # Receives input from UI, predicts intent, returns response
    user_input = request.json.get('message')
    if not user_input:
        return jsonify({"response": "Please say something!"})

    # Vectorize user input and predict
    input_vector = vectorizer.transform([user_input])
    prediction = model.predict(input_vector)[0]
    confidence = max(model.predict_proba(input_vector)[0])

    # Fallback if confidence is too low
    if confidence < 0.2:
        bot_response = "I'm still learning! Could you ask that in a different way or check the college website?"
    else:
        bot_response = get_response(prediction)

    return jsonify({"response": bot_response})

if __name__ == '__main__':
    app.run(debug=True)