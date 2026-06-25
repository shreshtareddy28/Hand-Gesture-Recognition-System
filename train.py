#cnn model creation
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

img_size = 64

model = Sequential([
    Input(shape=(img_size, img_size, 3)),
    Conv2D(16, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(10, activation='softmax')
])

print("Model created successfully")
model.summary()

#loading dataset

img_size = 64

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    "dataset_cnn",
    target_size=(img_size, img_size),
    batch_size=16,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    "dataset_cnn",
    target_size=(img_size, img_size),
    batch_size=16,
    class_mode='categorical',
    subset='validation'
)

print("Dataset loaded")


#training the cnn model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training started...")

from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

MODEL_PATH = "gesture_model.h5"

callbacks = [
    ModelCheckpoint(MODEL_PATH, save_best_only=False, save_weights_only=False, save_freq='epoch'),
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=False)
]

try:
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=5,
        callbacks=callbacks
    )
except KeyboardInterrupt:
    # Attempt to save model on interruption
    try:
        model.save(MODEL_PATH)
        print(f"Interrupted: model saved to {MODEL_PATH}")
    except Exception as e:
        print("Interrupted and failed to save model:", e)
    raise

print("Training completed")

model.save("gesture_model.h5")
print("Model saved successfully")