# app.py
import streamlit as st
import pickle
import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# CONFIG
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.pkl")
LABEL_MAP_PATH = os.path.join(BASE_DIR, "label_map.json")
MODEL_PATH = os.path.join(BASE_DIR, "saved_model", "best_model.h5")
MAX_SEQ_LEN = 60

# --- MUST BE FIRST STREAMLIT COMMAND ---
st.set_page_config(page_title="Sentence Length Classifier", page_icon="📝")

# Use new caching API
@st.cache_resource
def load_tokenizer():
    with open(TOKENIZER_PATH, "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_label_map():
    with open(LABEL_MAP_PATH, "r") as f:
        return json.load(f)

@st.cache_resource
def load_model_cached():
    return load_model(MODEL_PATH)

tokenizer = load_tokenizer()
label_map = load_label_map()
model = load_model_cached()

# --- UI ---
st.title("Sentence Length Classifier — short / medium / large")
st.write("Enter a sentence and the model will classify it by length.")

input_text = st.text_area("Type your sentence here", value="This is an example sentence to test the classifier.")

if st.button("Predict"):
    if not input_text.strip():
        st.warning("Please enter a sentence.")
    else:
        seq = tokenizer.texts_to_sequences([input_text])
        padded = pad_sequences(seq, maxlen=MAX_SEQ_LEN, padding="post", truncating="post")
        probs = model.predict(padded)[0]
        pred_idx = int(np.argmax(probs))
        pred_label = label_map.get(str(pred_idx), "Unknown")

        st.subheader(f"Prediction: **{pred_label.upper()}**")
        st.write("Confidence per class:")

        classes_ordered = sorted(label_map.items(), key=lambda x: int(x[0]))
        for idx, name in classes_ordered:
            st.write(f"- {name}: {probs[int(idx)]:.3f}")

        st.bar_chart({name: [float(probs[int(idx)])] for idx, name in classes_ordered})
