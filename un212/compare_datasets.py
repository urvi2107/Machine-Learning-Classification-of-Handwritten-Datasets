
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

def load_custom_data():
    train = np.load("handwritten-dataset-un212-train.npz")
    X_train = train["images"]
    return X_train

def load_mnist_data():
    (x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()
    return x_train

def compare_datasets():
    custom_imgs = load_custom_data()
    mnist_imgs = load_mnist_data()

    print(f"Custom Stats: Min={custom_imgs.min()}, Max={custom_imgs.max()}, Mean={custom_imgs.mean():.2f}")
    print(f"MNIST  Stats: Min={mnist_imgs.min()}, Max={mnist_imgs.max()}, Mean={mnist_imgs.mean():.2f}")

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    
    # Plot Custom Images
    for i in range(5):
        axes[0, i].imshow(custom_imgs[i].reshape(28, 28), cmap='gray') # Assuming 28x28 based on Q3 code
        axes[0, i].set_title(f"Custom {i}")
        axes[0, i].axis('off')

    # Plot MNIST Images
    for i in range(5):
        axes[1, i].imshow(mnist_imgs[i], cmap='gray')
        axes[1, i].set_title(f"MNIST {i}")
        axes[1, i].axis('off')

    plt.suptitle("Top: Custom Dataset | Bottom: Standard MNIST")
    plt.tight_layout()
    plt.savefig("dataset_comparison.png")
    print("Comparison image saved to dataset_comparison.png")

if __name__ == "__main__":
    compare_datasets()
