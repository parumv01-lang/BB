from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense
import matplotlib.pyplot as plt
import numpy as np

# Exam flow: load -> normalize -> reshape -> train -> evaluate -> plot
# Viva note: change epochs, filters, or dense units here if the examiner asks for a variation.

# Load dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

# Normalize data
X_train = X_train / 255.0
X_test = X_test / 255.0

# Reshape data
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# Build CNN model
model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)))
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(Dense(10, activation='softmax'))

# Compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train model
history = model.fit(X_train, y_train, epochs=5, validation_split=0.2, verbose=0)

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)
print("Accuracy:", accuracy)
print("\n=== FASHION MNIST CATEGORIES ===")
categories = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
for index, category in enumerate(categories):
    print(f"{index}: {category}")

print("\n=== SAMPLE PREDICTIONS ===")
sample_probs = model.predict(X_test[:5], verbose=0)
sample_predictions = np.argmax(sample_probs, axis=1)
for index in range(5):
    actual_category = categories[y_test[index]]
    predicted_category = categories[sample_predictions[index]]
    print(f"Image {index + 1}: Actual = {actual_category}, Predicted = {predicted_category}")

print("\n=== CNN ARCHITECTURE ===")
model.summary()
print("\n=== DATASET INFO ===")
print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
print("Image size: 28x28 pixels, Classes: 10 fashion categories")

# Exam-friendly graphs: training curves, confusion matrix, and sample image predictions
sample_probs = model.predict(X_test[:100], verbose=0)
sample_predictions = np.argmax(sample_probs, axis=1)
confusion_matrix = np.zeros((10, 10), dtype=int)
for actual_label, predicted_label in zip(y_test[:100], sample_predictions):
    confusion_matrix[actual_label, predicted_label] += 1

plt.figure(figsize=(16, 12))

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
plt.title('Confusion Matrix (First 100 Test Images)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks(range(10), categories, rotation=45, ha='right')
plt.yticks(range(10), categories)

plt.tight_layout()
plt.show()

# Required libraries:
# tensorflow
# matplotlib
# numpy
# Pip command:
# python -m pip install tensorflow matplotlib numpy

# Theory / viva questions:
# 1. What is a CNN?
#    Example: a network that detects edges, textures, and shapes in images.
# 2. Why is Conv2D used here?
#    Example: it learns filters that can detect clothing edges or patterns.
# 3. Why is MaxPooling used?
#    Example: it reduces image size while keeping the strongest features.
# 4. Why is softmax used in the last layer?
#    Example: it gives probabilities for 10 fashion categories.
# 5. What is the use of Fashion MNIST?
#    Example: classifying items like shirt, sneaker, bag, and coat.

plt.figure(figsize=(14, 8))
for index in range(5):
    plt.subplot(1, 5, index + 1)
    plt.imshow(X_test[index].reshape(28, 28), cmap='gray')
    plt.title(f"A:{categories[y_test[index]]}\nP:{categories[sample_predictions[index]]}")
    plt.axis('off')

plt.tight_layout()
plt.show()














# Open CMD in C:\Engineering_Notes\BE\8th-Sem\Deep_Learning\Practicals
# Create venv:
# python -m venv .venv
# Activate it:
# .venv\Scripts\activate
# Upgrade pip:
# python -m pip install --upgrade pip
# Install required libraries:
# python -m pip install tensorflow scikit-learn matplotlib numpy
# Run the practicals