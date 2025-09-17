# train.py
import json
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import pickle

# CONFIG
DATA_CSV = "dataset.csv"
MAX_NUM_WORDS = 20000
MAX_SEQ_LEN = 60     # should cover large sentences; adjust if your sentences longer
EMBED_DIM = 128
BATCH_SIZE = 128
EPOCHS = 12
MODEL_SAVE = "saved_model/best_model.h5"
TOKENIZER_SAVE = "tokenizer.pkl"
LABEL_MAP_SAVE = "label_map.json"

# Load data
df = pd.read_csv(DATA_CSV)
texts = df['sentence'].astype(str).tolist()
labels = df['label'].astype(str).tolist()

# Encode labels to ints
le = LabelEncoder()
y = le.fit_transform(labels)  # e.g. 0,1,2
label_map = {int(v): str(k) for v,k in enumerate(le.classes_)}  # reverse mapping
# Save label map
with open(LABEL_MAP_SAVE, "w") as f:
    json.dump(label_map, f)

# Tokenize texts
tokenizer = Tokenizer(num_words=MAX_NUM_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
X = pad_sequences(sequences, maxlen=MAX_SEQ_LEN, padding="post", truncating="post")

# Save tokenizer
with open(TOKENIZER_SAVE, "wb") as f:
    pickle.dump(tokenizer, f)

# Compute class weights to avoid bias
class_weights = compute_class_weight("balanced", classes=np.unique(y), y=y)
class_weights_dict = {i: w for i, w in enumerate(class_weights)}

# Build model
vocab_size = min(MAX_NUM_WORDS, len(tokenizer.word_index) + 1)
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, input_length=MAX_SEQ_LEN),
    Bidirectional(LSTM(96, return_sequences=False)),
    Dropout(0.4),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(len(np.unique(y)), activation="softmax")
])

model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.summary()

callbacks = [
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ModelCheckpoint(MODEL_SAVE, save_best_only=True, monitor="val_loss")
]

# Train
history = model.fit(
    X, y,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.15,
    class_weight=class_weights_dict,
    callbacks=callbacks,
    verbose=1
)

# Save final model (best_model already saved by checkpoint)
model.save("saved_model/final_model.h5")
print("Training finished. Model and tokenizer saved.")
