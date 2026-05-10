from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Exam flow: load -> normalize -> build -> train -> evaluate -> plot
# Viva note: change epochs or model layer sizes here if the examiner asks for a variation.

# Load dataset
from tensorflow.keras.datasets import boston_housing

(X_train, y_train), (X_test, y_test) = boston_housing.load_data()

# Normalize data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build model
model = Sequential()
model.add(Dense(64, activation='relu', input_shape=(13,)))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))

# Compile model
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Train model
history = model.fit(X_train, y_train, epochs=100, batch_size=8, validation_split=0.2, verbose=0)

# Predict
predictions = model.predict(X_test, verbose=0).flatten()

# Evaluate
mse = mean_squared_error(y_test, predictions)
print("Mean Squared Error:", mse)
print("\n=== SAMPLE PREDICTIONS ===")
for index in range(5):
    actual_price = y_test[index]
    predicted_price = predictions[index]
    print(f"House {index + 1}: Actual = {actual_price:.2f}, Predicted = {predicted_price:.2f}")

print("\n=== MODEL ARCHITECTURE ===")
model.summary()

# Exam-friendly graphs: loss, MAE, actual vs predicted, and residuals
residuals = y_test - predictions

plt.figure(figsize=(14, 10))

plt.subplot(2, 2, 1)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('Loss (MSE)')
plt.legend()

plt.subplot(2, 2, 2)
plt.plot(history.history['mae'], label='train')
plt.plot(history.history['val_mae'], label='val')
plt.title('MAE')
plt.legend()

plt.subplot(2, 2, 3)
plt.scatter(y_test, predictions, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted')

plt.subplot(2, 2, 4)
plt.hist(residuals, bins=15)
plt.title('Residual Distribution')
plt.xlabel('Actual - Predicted')
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# Required libraries:
# tensorflow
# scikit-learn
# matplotlib
# Pip command:
# python -m pip install tensorflow scikit-learn matplotlib

# Theory / viva questions:
# 1. What is linear regression in a neural network?
#    Example: predicting house price from features like rooms, location, and area.
# 2. Why is StandardScaler used here?
#    Example: all input features are scaled so one feature like crime rate does not dominate another.
# 3. Why is the last layer a single neuron with no activation?
#    Example: regression outputs one continuous value, such as predicted price.
# 4. Why do we use MSE for this problem?
#    Example: if actual price is 24 and predicted is 30, MSE penalizes the squared error.
# 5. Why is ReLU used in hidden layers?
#    Example: it helps the model learn non-linear patterns in housing data.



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