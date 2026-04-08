import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array
import matplotlib.pyplot as plt

model = tf.keras.models.load_model("mobilenetv2_military_classifier.keras")

class_names = [
    'Anti-aircraft',
    'Armored combat support vehicles',
    'Armored personnel carriers',
    'Infantry fighting vehicles',
    'Light armored vehicles',
    'Mine-protected vehicles',
    'Non-Military',
    'Prime movers and trucks',
    'Self-propelled artillery',
    'light utility vehicles',
    'tanks'
]

image_path = r"C:\Users\25mdsml001\Documents\DL_Research\MilitaryEdgeProject02\dataset\test\tanks\tanks_0_6223.jpeg"

img = load_img(image_path, target_size=(224, 224))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

predictions = model.predict(img_array)[0]
top_indices = np.argsort(predictions)[::-1][:3]

print("Top-3 Predictions:")
for idx in top_indices:
    print(f"{class_names[idx]} : {predictions[idx] * 100:.2f}%")

plt.imshow(load_img(image_path))
plt.axis("off")
plt.title("Top-3 Predictions")
plt.show()