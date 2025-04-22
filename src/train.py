import tensorflow as tf
from model import build_model
from utils import load_data


# Parameters
IMG_SIZE = (128, 128, 3)  # Image size (height, width, channels)
BATCH_SIZE = 32  # Batch size for training
EPOCHS = 10 # Number of epochs for training

# Load dataset
data_dir = "../data/images" # Path to the dataset directory
train_dataset, val_dataset = load_data(data_dir, IMG_SIZE, BATCH_SIZE) # Load and preprocess the dataset using the load_data function from utils.py

# Build model
model = build_model() # (Pitää lisätä parametrit) Call the build_model function from model.py
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train model
model.fit(train_dataset, validation_data=val_dataset, epochs=EPOCHS) # Train the model using the training dataset and validate using the validation dataset

# Save model
model.save("../saved_model/jotain") # (Nimen voi keksiä) Save the trained model to a specified directory