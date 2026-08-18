import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from PIL import Image

ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
EarlyStopping = tf.keras.callbacks.EarlyStopping


# Check dataset for unreadable images
def find_bad_images(folder):
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.startswith("."):
                continue

            path = os.path.join(root, file)

            try:
                with Image.open(path) as img:
                    img.convert("RGB").load()
            except Exception as e:
                print("\nBAD IMAGE:", path)
                print("ERROR:", e)


# Project paths
base_dir = os.path.dirname(os.path.abspath(__file__))

train_dir = os.path.join(base_dir, "train_data")

test_dir = os.path.join(
    base_dir,
    "Dataset_test",
    "Dataset_test_original_1478"
)


# Check datasets
find_bad_images(train_dir)
find_bad_images(test_dir)


# Get structure categories
categories = sorted([
    name for name in os.listdir(train_dir)
    if os.path.isdir(os.path.join(train_dir, name))
])

print("\nStructure Categories:")
print(categories)
print("\nNumber of Categories:", len(categories))


# Count images in each category
print("\nImages per Category:")

for category in categories:
    category_path = os.path.join(train_dir, category)

    images = [
        file for file in os.listdir(category_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(category, ":", len(images))


# Display one sample image from each category
fig, axes = plt.subplots(2, 5, figsize=(15, 6))

for ax, category in zip(axes.flatten(), categories):
    category_path = os.path.join(train_dir, category)

    images = [
        file for file in os.listdir(category_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    image_path = os.path.join(category_path, images[0])
    image = plt.imread(image_path)

    ax.imshow(image)
    ax.set_title(category)
    ax.axis("off")

plt.tight_layout()
plt.show()


# Prepare images for TensorFlow
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.20
)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=categories,
    subset="training",
    shuffle=True
)

validation_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=categories,
    subset="validation",
    shuffle=False
)


# Build CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(128, 128, 3)
    ),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(len(categories), activation="softmax")
])


# Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# Stop training when validation performance stops improving
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)


# Train model
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10,
    callbacks=[early_stop]
)


# Save trained model
model_path = os.path.join(base_dir, "structure_classifier.keras")
model.save(model_path)

print("\nModel saved to:", model_path)


# Prepare test dataset
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=categories,
    shuffle=False
)


# Evaluate on unseen test data
test_loss, test_accuracy = model.evaluate(test_generator)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# Plot accuracy
plt.figure(figsize=(8, 5))
plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)
plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()

accuracy_path = os.path.join(base_dir, "accuracy.png")
plt.savefig(accuracy_path)

plt.show()


# Plot loss
plt.figure(figsize=(8, 5))
plt.plot(
    history.history["loss"],
    label="Training Loss"
)
plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()

loss_path = os.path.join(base_dir, "loss.png")
plt.savefig(loss_path)

plt.show()