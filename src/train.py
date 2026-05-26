from src.model import build_model
from src.data_preprocessing import load_data
from config import EPOCHS, MODEL_PATH

import os

def train():
    train_data, val_data = load_data()

    model = build_model(train_data.num_classes)

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS
    )

    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)

    print("Model saved at:", MODEL_PATH)

if __name__ == "__main__":
    train()