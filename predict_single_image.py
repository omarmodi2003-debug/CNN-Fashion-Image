import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import tensorflow as tf
from keras import layers, models

# ---------- Configuration ----------
MODEL_WEIGHTS_PATH = "cnn_fashion_mnist.weights.h5"
IMAGE_PATH = r"C:\Users\omarm\Downloads\timo.jpg"   # <-- change this to your image path
IMAGE_SIZE = (28, 28)

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# ---------- Rebuild the CNN architecture ----------
def build_model():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.Flatten(),

        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])
    return model

model = build_model()
model.load_weights(MODEL_WEIGHTS_PATH)

print("Model weights loaded successfully.")

# ---------- Load and preprocess single image ----------
def preprocess_image(image_path):
    img = Image.open(image_path).convert("L")  # grayscale
    img = img.resize(IMAGE_SIZE)
    img_array = np.array(img).astype("float32") / 255.0

    # Fashion-MNIST background is black, clothes are white.
    # If your image has white background, invert it:
    img_array = 1.0 - img_array

    img_array = np.expand_dims(img_array, axis=-1)  # (28,28,1)
    img_array = np.expand_dims(img_array, axis=0)   # (1,28,28,1)
    return img_array, img

image_array, original_image = preprocess_image(IMAGE_PATH)

# ---------- Make prediction ----------
predictions = model.predict(image_array, verbose=0)
predicted_class = np.argmax(predictions)
confidence = predictions[0][predicted_class] * 100

print(f"Predicted class: {class_names[predicted_class]}")
print(f"Confidence: {confidence:.2f}%")

# ---------- Display image ----------
plt.imshow(original_image, cmap="gray")
plt.title(f"Prediction: {class_names[predicted_class]} ({confidence:.2f}%)")
plt.axis("off")
plt.show()
