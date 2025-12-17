import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, concatenate, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.initializers import RandomNormal
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import pickle
import os

def run_q4(X_train, y_train_raw, X_test, y_test_raw):
    """
    Q4: Triplet Loss with Box Penalty

    This function implements a triplet loss with a box penalty for a Siamese network.
    
    Parameters:
    X_train (numpy.ndarray): Training data.
    y_train_raw (numpy.ndarray): Training labels.
    X_test (numpy.ndarray): Test data.
    y_test_raw (numpy.ndarray): Test labels.
    
    Returns:
    None
    """

    LATENT_DIM = 128
    MAX_RADIUS = 10.0      # Boundary for the soft constraint
    TRIPLET_MARGIN = 0.5 
    W_TRIPLET = 1.0
    W_PENALTY = 5.0        # Strength of the box penalty
    
    EPOCHS = 20 
    BATCH_SIZE = 128
    SIMPLE_LR = 0.001

    seed = 0
    np.random.seed(seed)
    tf.random.set_seed(seed)
    INPUT_DIM = X_train.shape[1]

    # --- 2. Combined Loss Function ---
    def combined_loss(y_true, y_pred):
        """
        Calculates L = (W_T * TripletLoss) + (W_P * BoxPenalty)
        """
        z_a, z_p, z_n = tf.split(y_pred, 3, axis=1)
        
        # Triplet Component: max(0, d_ap^2 - d_an^2 + margin)
        d_ap = tf.reduce_sum(tf.square(z_a - z_p), axis=1) 
        d_an = tf.reduce_sum(tf.square(z_a - z_n), axis=1) 
        triplet_l = tf.maximum(d_ap - d_an + TRIPLET_MARGIN, 0.0)
        
        # Soft Box Penalty: sum(max(|z| - MAX_RADIUS, 0)^2)
        # Applied to all three branches to ensure the entire triplet stays in bounds
        def box_penalty(z):
            return tf.reduce_sum(tf.square(tf.maximum(tf.abs(z) - MAX_RADIUS, 0.0)), axis=1)
        
        penalty_l = (box_penalty(z_a) + box_penalty(z_p) + box_penalty(z_n)) / 3.0
        
        return W_TRIPLET * tf.reduce_mean(triplet_l) + W_PENALTY * tf.reduce_mean(penalty_l)

    # --- 3. Multi-Scenario Numerical Verification ---
    print(f"--- Numerical Verification (α={TRIPLET_MARGIN}, MaxR={MAX_RADIUS}) ---")
    
    def verify_loss(a_val, p_val, n_val):
        """
        Verifies the combined loss for a single triplet.
        
        Parameters:
        a_val (float): Anchor value.
        p_val (float): Positive value.
        n_val (float): Negative value.
        
        Returns:
        float: Combined loss value.
        """
        # Create dummy tensors for a single triplet
        a = tf.constant([[float(a_val)] * LATENT_DIM])
        p = tf.constant([[float(p_val)] * LATENT_DIM])
        n = tf.constant([[float(n_val)] * LATENT_DIM])
        pred = tf.concat([a, p, n], axis=1)
        return combined_loss(None, pred).numpy()

    # Test Scenarios
    # Format: (Description, Anchor_Val, Pos_Val, Neg_Val, Expected_Logic)
    scenarios = [
        ("In-Bounds & Neutral (d_ap=d_an)", 0.0, 0.0, 0.0, TRIPLET_MARGIN),
        ("In-Bounds & Easy (d_an > d_ap+α)", 0.0, 0.1, 2.0, 0.0),
        ("Out-of-Bounds Penalty Only", 12.0, 12.0, 12.0, W_PENALTY * (12-10)**2 * LATENT_DIM + TRIPLET_MARGIN),
        ("Mixed: Hard + Out-of-Bounds", 11.0, 11.5, 11.0, 939.1667)
    ]

    print(f"{'Scenario':<30} | {'Calculated':<12} | {'Expected':<12}")
    print("-" * 60)
    for desc, av, pv, nv, exp in scenarios:
        res = verify_loss(av, pv, nv)
        # Handle string vs float for expected value formatting
        exp_str = f"{exp:.4f}" if isinstance(exp, (int, float)) else str(exp)
        print(f"{desc:<30} | {res:<12.4f} | {exp_str:<12}")
    print("-" * 60 + "\n")

    # --- 4. Model Architecture ---
    def build_embedding_net():
        """
        Builds the embedding network.
        
        Returns:
        Model: The embedding network.
        """
        input_tensor = Input(shape=(INPUT_DIM,))
        x = Dense(128, activation='relu', kernel_regularizer=l2(1e-7))(input_tensor)
        x = BatchNormalization()(x)
        x = Dropout(0.02)(x)
        # RandomNormal with small stddev ensures initial loss ~ margin but allows learning
        out = Dense(LATENT_DIM, kernel_initializer=RandomNormal(mean=0.0, stddev=0.01))(x) 
        return Model(input_tensor, out, name="Base_Embedder")

    base_model = build_embedding_net()
    
    # Siamese Structure
    in_a, in_p, in_n = [Input(shape=(INPUT_DIM,)) for _ in range(3)]
    emb_a, emb_p, emb_n = base_model(in_a), base_model(in_p), base_model(in_n)
    
    out_concat = concatenate([emb_a, emb_p, emb_n], axis=-1)
    triplet_model = Model([in_a, in_p, in_n], out_concat)
    triplet_model.compile(optimizer=Adam(SIMPLE_LR), loss=combined_loss)

    # --- 5. Data & Training ---
    # [Data generation logic remains the same as your previous snippet]
    def create_dataset(X, y_raw, num_triplets):
        """
        Creates a dataset of triplets for training.
        
        Parameters:
        X (numpy.ndarray): Input data.
        y_raw (numpy.ndarray): Raw labels.
        num_triplets (int): Number of triplets to create.
        
        Returns:
        list: List of triplets.
        """
        y = y_raw.flatten()
        class_indices = {i: np.where(y == i)[0] for i in np.unique(y)}
        xa, xp, xn = [], [], []
        for _ in range(num_triplets):
            c_anchor = np.random.choice(list(class_indices.keys()))
            c_neg = np.random.choice([c for c in class_indices.keys() if c != c_anchor])
            idx_a, idx_p = np.random.choice(class_indices[c_anchor], 2, replace=False)
            idx_n = np.random.choice(class_indices[c_neg])
            xa.append(X[idx_a]); xp.append(X[idx_p]); xn.append(X[idx_n])
        return [np.array(xa), np.array(xp), np.array(xn)]

    X_tr = create_dataset(X_train, y_train_raw, 50000)

    print("Starting Training...")
    history = triplet_model.fit(X_tr, np.zeros((50000, 1)), epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

    # Save history
    with open('q4_history.pkl', 'wb') as f:
        pickle.dump(history.history, f)
    print("Saved Q4 training history to q4_history.pkl")

    # --- 6. Visualization ---
    
    # Loss Curve
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['loss'], label='Combined Loss')
    # Expected initial loss is dominated by the margin (0.5) since penalty is initially ~0
    expected_loss = TRIPLET_MARGIN * W_TRIPLET 
    plt.axhline(y=expected_loss, color='r', linestyle='--', label=f'Expected Initial Loss ({expected_loss})')
    plt.title("Q4: Loss Convergence")
    plt.xlabel("Epochs"); plt.ylabel("Loss"); plt.legend(); plt.grid(True); plt.show()

    # t-SNE
    print("\nGenerating final t-SNE clustering visualization...")
    test_embs = base_model.predict(X_test, verbose=0)
    embeddings_2d = TSNE(n_components=2, random_state=seed).fit_transform(test_embs)
    
    plt.figure(figsize=(10, 8))
    # Use tab10 palette for 10 classes
    sns.scatterplot(x=embeddings_2d[:,0], y=embeddings_2d[:,1], hue=y_test_raw.flatten(), palette='tab10', s=20, alpha=0.7, legend='full')
    plt.title(f"Final Embedding Clusters (Margin={TRIPLET_MARGIN})")
    plt.show()

    return base_model