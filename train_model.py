# train_model.py
import tensorflow
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# 1. Load dataset
train_data = pd.read_csv("GestureSpeechProject/sign_mnist_train.csv")
test_data = pd.read_csv("GestureSpeechProject/sign_mnist_test.csv")

# Extract labels & images
y_train = train_data['label'].values
X_train = train_data.drop('label', axis=1).values
y_test = test_data['label'].values
X_test = test_data.drop('label', axis=1).values

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 2. Preprocess
X_train = X_train / 255.0
X_test = X_test / 255.0
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

y_train = to_categorical(y_train, num_classes=25)  # ASL MNIST has 25 classes
y_test = to_categorical(y_test, num_classes=25)

# 3. Build CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(25, activation='softmax')  # 25 classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Train
history = model.fit(X_train, y_train, epochs=15, batch_size=64, validation_data=(X_test, y_test))

# Save model
model.save("asl_model.h5")
print("✅ Model saved as asl_model.h5")
