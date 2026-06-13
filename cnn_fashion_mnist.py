# cnn_fashion_mnist.py

import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from keras import layers, models
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# 1. Load dataset (Fashion-MNIST)
# 60,000 training images, 10,000 test images, each 28x28 grayscale
(x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# 2. Normalise pixel values and reshape
x_train_full = x_train_full.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add channel dimension: (28,28) -> (28,28,1)
x_train_full = np.expand_dims(x_train_full, -1)
x_test = np.expand_dims(x_test, -1)

# 3. Train/validation split from training set
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full, test_size=10000, random_state=42, stratify=y_train_full
)

num_classes = 10
y_train_cat = to_categorical(y_train, num_classes)
y_val_cat = to_categorical(y_val, num_classes)
y_test_cat = to_categorical(y_test, num_classes)

print("Dataset split:")
print(f"Training samples: {x_train.shape[0]}")
print(f"Validation samples: {x_val.shape[0]}")
print(f"Test samples: {x_test.shape[0]}")

# 4. Define CNN architecture
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.Flatten(),

    # Dropout regularisation to reduce overfitting
    layers.Dropout(0.5),

    layers.Dense(128, activation="relu"),
    layers.Dense(num_classes, activation="softmax")
])

model.summary()

# 5. Compile the model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# 6. Set up early stopping
early_stop = EarlyStopping(
    monitor="val_accuracy",
    mode="max",
    patience=3,
    restore_best_weights=True
)

# 7. Train the model
history = model.fit(
    x_train, y_train_cat,
    epochs=20,
    batch_size=64,
    validation_data=(x_val, y_val_cat),
    callbacks=[early_stop],
    verbose=2
)

# 8. Evaluate on test set
test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
print(f"\nTest accuracy: {test_acc*100:.2f}%")
print(f"Test loss: {test_loss:.4f}")

# --- Save final trained model weights to a .h5 file (simple approach) ---
model.save_weights("cnn_fashion_mnist.weights.h5")
print("Model weights saved to cnn_fashion_mnist.weights.h5")

# 9. Plot learning curves (accuracy and loss)
def plot_learning_curves(history):
    # Accuracy
    plt.figure()
    plt.plot(history.history["accuracy"], label="Train accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig("accuracy_curve.png", dpi=150)

    # Loss
    plt.figure()
    plt.plot(history.history["loss"], label="Train loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("loss_curve.png", dpi=150)

plot_learning_curves(history)

# 10. Confusion matrix & classification report
y_pred_probs = model.predict(x_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion matrix:")
print(cm)

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=class_names))

# Optional: visualise a few predictions
def show_sample_predictions(images, true_labels, pred_labels, class_names, num_samples=9):
    plt.figure(figsize=(8, 8))
    indices = np.random.choice(len(images), num_samples, replace=False)
    for i, idx in enumerate(indices):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[idx].squeeze(), cmap="gray")
        plt.axis("off")
        plt.title(
            f"T:{class_names[true_labels[idx]]}\nP:{class_names[pred_labels[idx]]}",
            fontsize=8
        )
    plt.tight_layout()
    plt.savefig("sample_predictions.png", dpi=150)

show_sample_predictions(x_test, y_test, y_pred, class_names)
