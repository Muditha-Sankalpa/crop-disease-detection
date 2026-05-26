import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from data_preprocessing import load_data
from tensorflow.keras.models import load_model
from config import MODEL_PATH

def evaluate():
    _, val_data = load_data()
    model = load_model(MODEL_PATH)

    y_true = val_data.classes
    y_pred = np.argmax(model.predict(val_data), axis=1)

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

if __name__ == "__main__":
    evaluate()