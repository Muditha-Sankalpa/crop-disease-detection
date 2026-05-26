import cv2
import numpy as np
from tensorflow.keras.models import load_model
from config import IMG_SIZE, MODEL_PATH

model = load_model(MODEL_PATH)

def predict(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_index = np.argmax(prediction)

    print("Predicted Class Index:", class_index)

if __name__ == "__main__":
    predict("sample.jpg")