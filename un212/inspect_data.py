
import numpy as np
import tensorflow as tf

def inspect_data():
    # Load Custom
    try:
        custom_data = np.load("handwritten-dataset-un212-train.npz")
        X_custom = custom_data["images"]
        # Try to infer shape
        N = X_custom.shape[0]
        print(f"Custom Data Shape: {X_custom.shape}")
        
        # Flatten if needed for stats, or keep as is
        flat_custom = X_custom.reshape(N, -1)
        print(f"Custom Data Flattened Min: {flat_custom.min()}")
        print(f"Custom Data Flattened Max: {flat_custom.max()}")
        print(f"Custom Data Flattened Mean: {flat_custom.mean():.4f}")
        
        # Check first image center pixel
        # If it's a 28x28 image, center is roughly index 14*28 + 14 = 406
        mid_pixel_val = flat_custom[0, 406] if flat_custom.shape[1] >= 406 else -1
        print(f"Custom Img 0 Approx Center Pixel Value: {mid_pixel_val}")

    except Exception as e:
        print(f"Failed to load custom data: {e}")

    # Load MNIST
    try:
        (x_train, _), _ = tf.keras.datasets.mnist.load_data()
        print(f"MNIST Data Shape: {x_train.shape}")
        print(f"MNIST Data Min: {x_train.min()}")
        print(f"MNIST Data Max: {x_train.max()}")
        print(f"MNIST Data Mean: {x_train.mean():.4f}")
        
        mid_pixel_mnist = x_train[0, 14, 14]
        print(f"MNIST Img 0 Center Pixel Value: {mid_pixel_mnist}")

    except Exception as e:
        print(f"Failed to load MNIST: {e}")

if __name__ == "__main__":
    inspect_data()
