from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, Flatten
import matplotlib.pyplot as plt

# Exam flow: load -> pad -> build -> train -> evaluate -> plot
# Viva note: change epochs, maxlen, or embedding size here if the examiner asks for a variation.

# Load dataset
vocab_size = 10000
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

# Padding sequences
maxlen = 200
X_train = pad_sequences(X_train, maxlen=maxlen)
X_test = pad_sequences(X_test, maxlen=maxlen)

# Build model
model = Sequential()
model.add(Embedding(vocab_size, 32, input_length=maxlen))
model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# Compile model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train model
history = model.fit(X_train, y_train, epochs=5, batch_size=128, validation_split=0.2, verbose=0)

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)
print("Accuracy:", accuracy)
print("\n=== CLASS LABELS ===")
print("0 = Negative review")
print("1 = Positive review")
print("\n=== SAMPLE PREDICTIONS ===")
sample_probs = model.predict(X_test[:5], verbose=0).flatten()
for index in range(5):
    actual_label = "Positive" if y_test[index] == 1 else "Negative"
    predicted_label = "Positive" if sample_probs[index] >= 0.5 else "Negative"
    print(f"Review {index + 1}: Actual = {actual_label}, Predicted = {predicted_label}, Score = {sample_probs[index]:.4f}")

print("\n=== MODEL ARCHITECTURE ===")
model.summary()
print("\n=== DATASET INFO ===")
print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
print(f"Vocabulary size: {vocab_size}, Max sequence length: {maxlen}")

# Exam-friendly graphs: accuracy/loss, confusion matrix, and sample sentiment scores
sample_probs = model.predict(X_test, verbose=0).flatten()
sample_predictions = (sample_probs >= 0.5).astype(int)

true_positive = int(((y_test == 1) & (sample_predictions == 1)).sum())
true_negative = int(((y_test == 0) & (sample_predictions == 0)).sum())
false_positive = int(((y_test == 0) & (sample_predictions == 1)).sum())
false_negative = int(((y_test == 1) & (sample_predictions == 0)).sum())
confusion_matrix = [[true_negative, false_positive], [false_negative, true_positive]]

plt.figure(figsize=(14, 10))

plt.subplot(2, 2, 1)
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.title('Accuracy')
plt.legend()

plt.subplot(2, 2, 2)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('Loss')
plt.legend()

plt.subplot(2, 2, 3)
plt.imshow(confusion_matrix, cmap='Blues')
plt.title('Confusion Matrix')
plt.xticks([0, 1], ['Pred Neg', 'Pred Pos'])
plt.yticks([0, 1], ['Actual Neg', 'Actual Pos'])
for row_index in range(2):
    for col_index in range(2):
        plt.text(col_index, row_index, confusion_matrix[row_index][col_index], ha='center', va='center')

plt.subplot(2, 2, 4)
plt.hist(sample_probs, bins=20)
plt.title('Prediction Score Distribution')
plt.xlabel('Positive sentiment score')
plt.ylabel('Count')

plt.tight_layout()
plt.show()

# Required libraries:
# tensorflow
# matplotlib
# Pip command:
# python -m pip install tensorflow matplotlib

# Theory / viva questions:
# 1. What is binary classification?
#    Example: classifying a movie review as positive or negative.
# 2. Why do we use an Embedding layer?
#    Example: the word "excellent" is converted into a dense vector representation.
# 3. Why is padding required?
#    Example: reviews have different lengths, so pad_sequences makes them equal length.
# 4. Why is sigmoid used in the last layer?
#    Example: it gives output between 0 and 1, which works for positive/negative prediction.
# 5. Why is binary_crossentropy used as the loss?
#    Example: it measures how far predicted sentiment probability is from the true label.





# Open CMD in C:\Engineering_Notes\BE\8th-Sem\Deep_Learning\Practicals
# Create venv:
# python -m venv .venv
# Activate it:
# .venv\Scripts\activate
# Upgrade pip:
# python -m pip install --upgrade pip
# Install required libraries:
# python -m pip install tensorflow scikit-learn matplotlib numpy
# Run the practicals: