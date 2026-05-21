import numpy as np
import tensorflow as tf
import string

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import EarlyStopping

# =========================================================
# 1. LOAD DATASET
# =========================================================

with open("shakespeare dataset.txt", "r", encoding="utf-8") as file:
    text = file.read()

# =========================================================
# 2. PREPROCESSING
# =========================================================

# Convert to lowercase
text = text.lower()

# Remove punctuation
text = text.translate(
    str.maketrans('', '', string.punctuation)
)

# Reduce dataset size for faster training
# (Good for laptop training)
text = text[:150000]

print("Dataset Loaded Successfully")
print("Total Characters:", len(text))

# =========================================================
# 3. TOKENIZATION
# =========================================================

# Limit vocabulary size for better learning
tokenizer = Tokenizer(num_words=5000)

tokenizer.fit_on_texts([text])

# Convert text into token sequence
token_list = tokenizer.texts_to_sequences([text])[0]

# Vocabulary size
total_words = min(5000, len(tokenizer.word_index) + 1)

print("Total Vocabulary:", total_words)

# =========================================================
# 4. CREATE INPUT SEQUENCES
# =========================================================

sequence_length = 30

input_sequences = []

for i in range(sequence_length, len(token_list)):

    sequence = token_list[
        i-sequence_length:i+1
    ]

    input_sequences.append(sequence)

input_sequences = np.array(input_sequences)

# Split into X and y
X = input_sequences[:, :-1]
y = input_sequences[:, -1]

print("Input Shape:", X.shape)
print("Output Shape:", y.shape)

# =========================================================
# 5. TRAIN / VALIDATION SPLIT
# =========================================================

split_index = int(0.8 * len(X))

X_train = X[:split_index]
y_train = y[:split_index]

X_val = X[split_index:]
y_val = y[split_index:]

# =========================================================
# 6. BUILD LSTM MODEL
# =========================================================

model = Sequential()

# Embedding Layer
model.add(
    Embedding(
        input_dim=total_words,
        output_dim=100,
        input_length=sequence_length
    )
)

# First LSTM Layer
model.add(
    LSTM(
        150,
        return_sequences=True
    )
)

model.add(Dropout(0.2))

# Second LSTM Layer
model.add(
    LSTM(100)
)

model.add(Dropout(0.2))

# Output Layer
model.add(
    Dense(
        total_words,
        activation='softmax'
    )
)

# Build model properly
model.build(
    input_shape=(None, sequence_length)
)

# Show model summary
model.summary()

# =========================================================
# 7. COMPILE MODEL
# =========================================================

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# =========================================================
# 8. EARLY STOPPING
# =========================================================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# =========================================================
# 9. TRAIN MODEL
# =========================================================

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=128,
    validation_data=(X_val, y_val),
    callbacks=[early_stop]
)

# =========================================================
# 10. TEXT GENERATION FUNCTION
# =========================================================

def generate_text(seed_text, next_words):

    for _ in range(next_words):

        # Convert seed text into tokens
        token_sequence = tokenizer.texts_to_sequences(
            [seed_text]
        )[0]

        # Pad sequence
        token_sequence = pad_sequences(
            [token_sequence],
            maxlen=sequence_length,
            padding='pre'
        )

        # Predict next word probabilities
        predicted = model.predict(
            token_sequence,
            verbose=0
        )

        predicted = predicted[0]

        # Random sampling instead of argmax
        predicted_word_index = np.random.choice(
            len(predicted),
            p=predicted
        )

        output_word = ""

        # Convert token index back to word
        for word, index in tokenizer.word_index.items():

            if index == predicted_word_index:

                output_word = word
                break

        # Append predicted word
        seed_text += " " + output_word

    return seed_text

# =========================================================
# 11. GENERATE SAMPLE TEXT
# =========================================================

seed1 = "to be or not"
seed2 = "the king said"
seed3 = "love is a"

print("\n==============================")
print("Generated Text 1:")
print("==============================")
print(generate_text(seed1, 20))

print("\n==============================")
print("Generated Text 2:")
print("==============================")
print(generate_text(seed2, 20))

print("\n==============================")
print("Generated Text 3:")
print("==============================")
print(generate_text(seed3, 20))

# =========================================================
# 12. SAVE MODEL
# =========================================================

model.save("lstm_text_generator.keras")

print("\nModel Saved Successfully!")