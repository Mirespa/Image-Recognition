import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

# Load the trained model
model = tf.keras.models.load_model("saved_model/model.h5")

# CIFAR-10 class names
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def predict_image(image_path):
    # Load and preprocess the image
    img = tf.keras.utils.load_img(image_path, target_size=(32, 32))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = img_array / 255.0  # Normalize to [0, 1]
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    # Make prediction
    prediction = model.predict(img_array, verbose=0)
    predicted_class = class_names[np.argmax(prediction)] # The class with the highest predicted probability
    confidence = np.max(prediction) # The confidence of the prediction

    # Display image and prediction
    plt.imshow(tf.keras.utils.load_img(image_path))
    plt.title(f"Predicted: {predicted_class} ({confidence:.2%})")
    plt.axis('off')
    plt.show()

    print(f"{os.path.basename(image_path)} Prediction: {predicted_class}, Confidence: {confidence:.2%}")

# Go through all images in the examples directory
if __name__ == "__main__":
    examples_dir = "examples/"
    for filename in os.listdir(examples_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(examples_dir, filename)
            predict_image(image_path)