import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array

model = tf.keras.models.load_model("../saved_model/jotain") # Load the trained model
class_names = ['luokka1', 'luokka2', 'luokka3'] # (Nimetään paremmin vielä) Define the class names for the dataset

def predict_image(image_path):
    # Load and preprocess the image
    img = load_img(image_path, target_size=(128, 128)) # Load the image and resize it to the input size of the model
    img_array = img_to_array(img) / 255.0 # Convert the image to an array and normalize pixel values to [0, 1]
    img_array = tf.expand_dims(img_array, 0) # Add batch dimension to the image array
    prediction = model.predict(img_array) # Make a prediction using the model
    return class_names[np.argmax(prediction)] # Return the predicted class name based on the model's output

