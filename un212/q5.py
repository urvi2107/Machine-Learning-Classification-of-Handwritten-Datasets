import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Flatten, Concatenate, BatchNormalization, Activation, Dropout
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import pandas as pd

# --- Global Fixed Parameters ---
IMAGE_SIZE = 32
IMAGE_CHANNELS = 3
LATENT_DIM = 2
MAX_RADIUS = 10.0      
BATCH_SIZE = 128
EPOCHS_FULL = 30      
N_TRIPLETS_TRAIN = 50000 # Increased for a full training run
TRIPLET_MARGIN = 5.0     # Fixed margin
W_TRIPLET = 1.0          # Fixed weight for triplet loss
W_PENALTY = 2.0        # Fixed weight for box penalty
LEARNING_RATE = 0.0001


seed = 0
np.random.seed(seed)
tf.random.set_seed(seed)


def unpickle(file):
    """
    Unpickles a file.
    
    Parameters:
    file (str): Path to the file to unpickle.
    
    Returns:
    object: Unpickled object.
    """
    if not os.path.exists(file):
         parent_file = os.path.join("..", file)
         if os.path.exists(parent_file): file = parent_file
         else: raise FileNotFoundError(f"File not found: {file}")
    with open(file, 'rb') as fo: return pickle.load(fo, encoding='latin1')

def load_cifar_locally(root_dir='cifar-10-batches-py'):
    """
    Loads CIFAR-10 data locally.
    
    Parameters:
    root_dir (str): Path to the root directory of the CIFAR-10 dataset.
    
    Returns:
    tuple: Tuple of training and test data.
    """
    if not os.path.exists(root_dir) and os.path.exists(os.path.join("..", root_dir)):
        root_dir = os.path.join("..", root_dir)
    train_data, train_labels = [], []
    for i in range(1, 6):
        f = os.path.join(root_dir, 'data_batch_%d' % i)
        try:
            d = unpickle(f)
            train_data.append(d['data'])
            train_labels.append(d['labels'])
        except FileNotFoundError: pass
        
    if not train_data: return (np.zeros((0,32,32,3)),np.zeros(0)),(np.zeros((0,32,32,3)),np.zeros(0))
    
    X_train = np.concatenate(train_data).reshape((-1, 3, 32, 32)).transpose(0, 2, 3, 1).astype('float32') / 255.0
    y_train = np.concatenate(train_labels)
    
    f = os.path.join(root_dir, 'test_batch')
    try:
        d = unpickle(f)
        X_test = d['data'].reshape((-1, 3, 32, 32)).transpose(0, 2, 3, 1).astype('float32') / 255.0
        y_test = np.array(d['labels'])
    except: X_test, y_test = np.zeros((0,32,32,3)), np.zeros(0)
        
    return (X_train, y_train), (X_test, y_test)


seed = 0
np.random.seed(seed)
tf.random.set_seed(seed)

# --- 1. New Embedding Network ---

def build_cifar_triplet_model(embed_dim=2):
    """Deep FCNN for CIFAR-10 triplet embedding.
    
    Parameters:
    embed_dim (int): Dimensionality of the embedding.
    
    Returns:
    Model: The embedding network.
    """
    model = Sequential([
        Input(shape=(32, 32, 3)),
        Flatten(),
        Dense(512, use_bias=False),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.2),
        Dense(256, use_bias=False),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.2),
        Dense(128, use_bias=False),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.2),
        Dense(64, use_bias=False),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.2),
        Dense(embed_dim) # Linear output for latent vector
    ])
    return model

def build_triplet_model(encoder):
    """Builds the triplet model.
    
    Parameters:
    encoder (Model): The embedding network.
    
    Returns:
    Model: The triplet model.
    """
    input_a = Input(shape=(32, 32, 3), name='input_a')
    input_p = Input(shape=(32, 32, 3), name='input_p')
    input_n = Input(shape=(32, 32, 3), name='input_n')
    
    z_a, z_p, z_n = encoder(input_a), encoder(input_p), encoder(input_n)
    z_concat = Concatenate(axis=1, name='z_concat')([z_a, z_p, z_n])
    
    return Model(inputs=[input_a, input_p, input_n], outputs=z_concat)

# 2. Combined Loss Function

def combined_loss(y_true, y_pred):
    """Combined loss function for triplet embedding.
    
    Parameters:
    y_true (Tensor): True labels (not used).
    y_pred (Tensor): Predicted embeddings.
    
    Returns:
    Tensor: Combined loss value.
    """
    z_a = y_pred[:, 0:LATENT_DIM]
    z_p = y_pred[:, LATENT_DIM:2*LATENT_DIM]
    z_n = y_pred[:, 2*LATENT_DIM:]
    
    # Triplet Component
    d_ap = tf.reduce_sum(tf.square(z_a - z_p), axis=1)
    d_an = tf.reduce_sum(tf.square(z_a - z_n), axis=1)
    triplet_l = tf.maximum(d_ap - d_an + TRIPLET_MARGIN, 0.0)
    
    # Box Penalty Component (|z| <= 10)
    penalty_l = tf.reduce_sum(tf.square(tf.maximum(tf.abs(z_a) - MAX_RADIUS, 0.0)), axis=1)
    
    return W_TRIPLET * tf.reduce_mean(triplet_l) + W_PENALTY * tf.reduce_mean(penalty_l)


# 3. Triplet Generator
def triplet_generator(X, y, batch_size):
    """Triplet generator for training.
    
    Parameters:
    X (numpy.ndarray): Input data.
    y (numpy.ndarray): Labels.
    batch_size (int): Batch size.
    
    Returns:
    generator: Generator for triplets.
    """
    n_classes = 10
    class_indices = [np.where(y == c)[0] for c in range(n_classes)]
    while True:
        idx = np.random.randint(0, len(X), batch_size)
        xa, xp, xn = [], [], []
        for i in range(batch_size):
            c = y[idx[i]]
            # Anchor
            xa.append(X[idx[i]])
            # Positive (different image, same class)
            p_idx = np.random.choice(class_indices[c])
            xp.append(X[p_idx])
            # Negative (different class)
            c_neg = np.random.choice([cl for cl in range(10) if cl != c])
            xn.append(X[np.random.choice(class_indices[c_neg])])
        yield (np.array(xa), np.array(xp), np.array(xn)), np.zeros((batch_size, 3 * LATENT_DIM))

# 4. Main Training Routine

def train_and_visualize():
    """Main training routine for triplet embedding.
    
    Returns:
    history: Training history.
    """

    (X_train, y_train), (X_test, y_test) = load_cifar_locally()

    # Numerical Verification
    print(f"--- Numerical Verification (Margin={TRIPLET_MARGIN}) ---")
    dummy_pred = tf.constant([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]) # All at origin
    print(f"Initial Neutral Loss: {combined_loss(None, dummy_pred).numpy():.4f} (Expected: {TRIPLET_MARGIN * W_TRIPLET})")

    # Build and Compile
    encoder = build_cifar_triplet_model(LATENT_DIM)
    triplet_model = build_triplet_model(encoder)
    triplet_model.compile(optimizer=Adam(LEARNING_RATE), loss=combined_loss)

    # Train
    dataset = tf.data.Dataset.from_generator(
        lambda: triplet_generator(X_train, y_train, BATCH_SIZE),
        output_signature=((tf.TensorSpec(shape=(None,32,32,3), dtype=tf.float32),)*3, 
                          tf.TensorSpec(shape=(None, 6), dtype=tf.float32))
    ).prefetch(tf.data.AUTOTUNE)

    steps_per_epoch_full = len(X_train) // BATCH_SIZE

    # Create Validation Set (use X_test)
    val_dataset = tf.data.Dataset.from_generator(
        lambda: triplet_generator(X_test, y_test, BATCH_SIZE),
        output_signature=((tf.TensorSpec(shape=(None,32,32,3), dtype=tf.float32),)*3, 
                          tf.TensorSpec(shape=(None, 6), dtype=tf.float32))
    ).prefetch(tf.data.AUTOTUNE)

    print("\nStarting Training...")
    history = triplet_model.fit(
        dataset, 
        steps_per_epoch=steps_per_epoch_full, 
        epochs=EPOCHS_FULL,
        validation_data=val_dataset,
        validation_steps=len(X_test)//BATCH_SIZE
    )

    # Save training history
    with open('q5_history.pkl', 'wb') as f:
        pickle.dump(history.history, f)
    print("Training history saved to q5_history.pkl")

    # Save the trained encoder
    encoder.save("cifar_triplet_encoder.keras")
    print("Encoder saved to cifar_triplet_encoder.keras")

    return history, encoder, X_test, y_test

def plot_q5_loss(history):
    """Plots training and validation loss from Q5 history.
    
    Parameters:
    history (History): Training history.

    Returns:
    None
    """
    if hasattr(history, 'history'):
        hist = history.history
    else:
        hist = history # Assume dictionary

    plt.figure(figsize=(10, 6))
    plt.plot(hist['loss'], label='Training Loss')
    if 'val_loss' in hist:
        plt.plot(hist['val_loss'], label='Validation Loss')
    
    plt.axhline(y=TRIPLET_MARGIN * W_TRIPLET, color='r', linestyle='--', label=f'Initial Expected Loss')
    
    plt.title('Q5: Triplet Autoencoder Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (Triplet + Penalty)')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    train_and_visualize()