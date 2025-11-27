import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os

DATA_DIR = "data/processed"

X = np.load(os.path.join(DATA_DIR, "X.npy"))
y = np.load(os.path.join(DATA_DIR, "y.npy"))

print("Loaded X:", X.shape)
print("Loaded y:", y.shape)

# Train/validation split
split = int(len(X) * 0.8)
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

# --------- BUILD LSTM MODEL ---------
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(60, 18)),
    Dropout(0.2),

    LSTM(32),
    Dropout(0.2),

    Dense(16, activation='relu'),
    Dense(1)  # Output: next day close
])

model.compile(optimizer='adam', loss='mse')

model.summary()

# --------- TRAIN ---------
es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    callbacks=[es],
    verbose=1
)

# -------- SAVE MODEL --------
os.makedirs("models", exist_ok=True)
model.save("models/universal_lstm.keras")


# -------- PLOT LOSS --------
import matplotlib.pyplot as plt

plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.legend()
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.savefig("models/training_loss.png")
plt.show()

print("\nModel training complete! Saved as: models/universal_lstm.h5")
