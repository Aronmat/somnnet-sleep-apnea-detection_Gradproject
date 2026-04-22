import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv1D,
    Activation,
    MaxPooling1D,
    Flatten,
    Dropout,
    Dense,
)
from tensorflow.keras.regularizers import l2


def build_somnnet():
    model_spo2 = Sequential()
    model_spo2.add(BatchNormalization(input_shape=(88, 1)))
    model_spo2.add(Conv1D(6, kernel_size=25, padding="same"))
    model_spo2.add(Activation("relu"))

    # This pooling layer is commented out in the notebook:
    # model_spo2.add(MaxPooling1D(pool_size=2))

    model_spo2.add(Conv1D(50, kernel_size=10, padding="same"))
    model_spo2.add(MaxPooling1D(pool_size=2))
    model_spo2.add(Activation("relu"))

    model_spo2.add(Conv1D(30, kernel_size=15, padding="same"))
    model_spo2.add(MaxPooling1D(pool_size=2))
    model_spo2.add(Activation("relu"))

    model_spo2.add(BatchNormalization())
    model_spo2.add(Flatten())
    model_spo2.add(Dropout(0.25))
    model_spo2.add(
        Dense(
            2,
            kernel_regularizer=l2(0.01),
            bias_regularizer=l2(0.01),
            activation="softmax",
        )
    )
    return model_spo2


def make_dummy_spo2_input():
    """
    Create one fake 11-second SpO2 window sampled at 8 Hz => 88 samples.
    Values are kept in a realistic SpO2 range for demonstration.
    """
    x = np.random.uniform(90.0, 98.0, size=(1, 88, 1)).astype(np.float32)
    return x


def main():
    print("TensorFlow version:", tf.__version__)

    model = build_somnnet()
    model.summary()

    # Change this if your filename differs
    weights_file = "best_weights_spo2_3_312layer.hdf5"

    if os.path.exists(weights_file):
        try:
            model.load_weights(weights_file)
            print(f"\nWeights loaded successfully from: {weights_file}")
        except Exception as e:
            print(f"\nFound weight file but could not load it:\n{e}")
    else:
        print(f"\nWeight file not found: {weights_file}")
        print("The model will still run with randomly initialized weights.")

    x_dummy = make_dummy_spo2_input()
    y_pred = model.predict(x_dummy, verbose=0)

    print("\nDummy input shape:", x_dummy.shape)
    print("Raw prediction:", y_pred)

    predicted_class = int(np.argmax(y_pred, axis=1)[0])
    class_name = "apnea" if predicted_class == 1 else "non-apnea"

    print("Predicted class index:", predicted_class)
    print("Predicted class label:", class_name)


if __name__ == "__main__":
    main()