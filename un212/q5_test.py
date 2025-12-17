import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Flatten, Concatenate, BatchNormalization, Dropout, Add
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import optuna
import logging
import sys

# Configure logging for Optuna and suppress TensorFlow warnings
optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
tf.get_logger().setLevel('ERROR')

# --- 1. Global Fixed Parameters ---
IMAGE_SIZE = 32
IMAGE_CHANNELS = 3
FLAT_SIZE = IMAGE_SIZE * IMAGE_SIZE * IMAGE_CHANNELS
LATENT_DIM = 128
MAX_RADIUS = 10.0
BATCH_SIZE = 128

# Optimization settings
N_TRIALS = 20          
EPOCHS_TRIAL = 5       
N_TRIPLETS_TRIAL = 10000 
EPOCHS_FULL = 100      

# FCNN Architecture Parameters
PRUNED_DENSE_UNITS = [1024, 512, 256, 128] # Pruned to fight collapse
W_TRIPLET_FIXED = 5.0 # Fixed high weight for Hard Mining stability


#alpha = 4 or 2
#penalty = lambda. =5
#epochs = 100
#plot triplet loss curve
#train = 10000
#test = 1000
# dropout = 0.2
# lr = 1e-4
# l2reg = 1e-6






# --- 2. Data Loading and Generator Functions (omitted for brevity) ---

def unpickle(file):
    if not os.path.exists(file):
         parent_file = os.path.join("..", file)
         if os.path.exists(parent_file): file = parent_file
         else: raise FileNotFoundError(f"File not found: {file}")
    with open(file, 'rb') as fo: return pickle.load(fo, encoding='latin1')

def load_cifar_locally(root_dir='cifar-10-batches-py'):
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

def triplet_generator(X, y, batch_size):
    n_classes = 10
    class_indices = [np.where(y == c)[0] for c in range(n_classes)]
    
    while True:
        X_a = np.zeros((batch_size, IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS), dtype=np.float32)
        X_p = np.zeros_like(X_a)
        X_n = np.zeros_like(X_a)
        
        for i in range(batch_size):
            c = np.random.randint(n_classes)
            idx_a = np.random.choice(class_indices[c])
            X_a[i] = X[idx_a]
            
            idx_p = idx_a
            while idx_p == idx_a:
                idx_p = np.random.choice(class_indices[c]) 
            X_p[i] = X[idx_p]
            
            c_neg = np.random.choice([x for x in range(n_classes) if x != c])
            idx_n = np.random.choice(class_indices[c_neg])
            X_n[i] = X[idx_n]
        
        inputs = (X_a, X_p, X_n)
        outputs = np.zeros((batch_size, 3 * LATENT_DIM), dtype=np.float32) 
        
        yield inputs, outputs

def make_dataset(X, y, batch_size, n_triplets_per_epoch):
    output_signature = (
        (
            tf.TensorSpec(shape=(None, IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS), dtype=tf.float32),
            tf.TensorSpec(shape=(None, IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS), dtype=tf.float32),
            tf.TensorSpec(shape=(None, IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS), dtype=tf.float32)
        ),
        tf.TensorSpec(shape=(None, 3 * LATENT_DIM), dtype=tf.float32)
    )

    return tf.data.Dataset.from_generator(
        lambda: triplet_generator(X, y, batch_size),
        output_signature=output_signature
    ).repeat().prefetch(tf.data.AUTOTUNE)

# --- 3. Model Architecture (Residual FCNN) ---

def build_embedding_network(latent_dim, dropout_rate, dense_units=PRUNED_DENSE_UNITS):
    """Builds the deep FCNN Encoder with Residual Blocks and ELU."""
    input_img = Input(shape=(IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS))
    x = Flatten()(input_img)
    
    # 1. Initial layer
    x = Dense(dense_units[0], activation='elu')(x)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)

    # 2. Residual Blocks
    for i in range(1, len(dense_units)):
        units = dense_units[i]
        residual = x 
        
        # Project the residual dimension if the layer width changes
        if units != dense_units[i-1]:
            residual = Dense(units)(residual)
            
        # Main path
        x = Dense(units, activation='elu')(x)
        x = BatchNormalization()(x)
        x = Dropout(dropout_rate)(x)
        
        # Skip connection: Add residual to the main path
        x = Add()([x, residual])
    
    z = Dense(latent_dim, activation='linear', name='latent')(x)
    encoder = Model(input_img, z, name='encoder')
    return encoder

def build_triplet_model(encoder):
    input_a = Input(shape=(IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS), name='input_a')
    input_p = Input(shape=(IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS), name='input_p')
    input_n = Input(shape=(IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS), name='input_n')
    
    z_a = encoder(input_a)
    z_p = encoder(input_p)
    z_n = encoder(input_n)
    z_concat = Concatenate(axis=1, name='z_concat')([z_a, z_p, z_n])
    
    model = Model(inputs=[input_a, input_p, input_n], outputs=z_concat)
    return model

# --- 4. Hard Triplet Loss Function Factory (SIMULATED HARD MINING) ---

def combined_hard_triplet_loss_factory(w_triplet, w_penalty, triplet_margin, max_radius):
    
    def combined_hard_triplet_loss(y_true, y_pred):
        z_a = y_pred[:, 0:LATENT_DIM]
        z_p = y_pred[:, LATENT_DIM:2*LATENT_DIM]
        z_n = y_pred[:, 2*LATENT_DIM:]
        
        # 1. Triplet Loss (Find MAX violation in the batch)
        
        d_ap_sq = tf.reduce_sum(tf.square(z_a - z_p), axis=1)
        d_an_sq = tf.reduce_sum(tf.square(z_a - z_n), axis=1)
        
        # Triplet violation for all pre-sampled triplets
        triplet_violation = d_ap_sq - d_an_sq + triplet_margin 
        
        # HARD MINING: Find the maximum violation (the single hardest triplet) in the batch
        hardest_loss = tf.reduce_max(triplet_violation)
        
        # Loss: max(0, hardest_loss)
        triplet_loss = tf.maximum(hardest_loss, 0.0) # This is a scalar loss

        # 2. Penalty Loss (Square Box Constraint)
        def box_penalty(z):
            return tf.reduce_sum(tf.square(tf.maximum(tf.abs(z) - max_radius, 0.0)), axis=1)
            
        penalty_loss = box_penalty(z_a) + box_penalty(z_p) + box_penalty(z_n)
        
        # Combined Weighted Loss: Triplet loss is scalar, Penalty is averaged
        return w_triplet * triplet_loss + w_penalty * tf.reduce_mean(penalty_loss)

    return combined_hard_triplet_loss

# --- 5. Optuna Objective Function ---

def objective(trial, X_train, y_train):
    tf.keras.backend.clear_session()
    
    # Suggest Hyperparameters
    learning_rate = trial.suggest_loguniform('learning_rate', 1e-5, 1e-3)
    triplet_margin = trial.suggest_uniform('triplet_margin', 0.2, 1.5)
    w_penalty = trial.suggest_loguniform('w_penalty', 1e-4, 0.1)
    dropout_rate = trial.suggest_uniform('dropout_rate', 0.4, 0.7)
    w_triplet = trial.suggest_uniform('w_triplet', 0.5, 5.0)

    # Use the FIXED, high W_TRIPLET for Hard Mining stability
    #w_triplet = W_TRIPLET_FIXED 

    # Build Model with Residual FCNN
    encoder = build_embedding_network(LATENT_DIM, dropout_rate=dropout_rate)
    triplet_model = build_triplet_model(encoder)

    # Use the Hard Triplet Loss Factory
    custom_loss_instance = combined_hard_triplet_loss_factory(
        w_triplet, w_penalty, triplet_margin, MAX_RADIUS
    )

    # Compile and Train (Short Run)
    triplet_model.compile(optimizer=Adam(learning_rate=learning_rate), loss=custom_loss_instance)

    steps_per_epoch = N_TRIPLETS_TRIAL // BATCH_SIZE
    triplet_dataset = make_dataset(X_train, y_train, BATCH_SIZE, N_TRIPLETS_TRIAL)

    history = triplet_model.fit(
        triplet_dataset,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS_TRIAL,
        verbose=0
    )
    
    return history.history['loss'][-1]

# --- 6. Visualization Function ---

def visualize_latent_space(model, X, y, params):
    z = model.predict(X, verbose=0)
    plt.figure(figsize=(8, 8))
    scatter = plt.scatter(z[:, 0], z[:, 1], c=y, cmap='tab10', s=10, alpha=0.6)
    plt.colorbar(scatter, label='Class')
    
    # Draw Box Constraint
    rect = plt.Rectangle((-MAX_RADIUS, -MAX_RADIUS), 2*MAX_RADIUS, 2*MAX_RADIUS, 
                         edgecolor='r', facecolor='none', linestyle='--', linewidth=2, label='Constraint')
    #plt.gca().add_patch(rect)
    
    # Ensure W_T is retrieved correctly for display
    #w_t_display = params.get('w_triplet', W_TRIPLET_FIXED)
    
    # plt.title(f'Final Latent Space (W_T={w_t_display:.4f}, Margin={params["triplet_margin"]:.4f}, Dropout={params.get("dropout_rate", 0):.2f})')
    plt.xlabel('z1')
    plt.ylabel('z2')
    
    limit = MAX_RADIUS + 2
    #plt.xlim(-limit, limit)
    #plt.ylim(-limit, limit)
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.show() 

# --- 7. Main Execution ---

def run_optimization_and_full_train():
    
    # Load Data
    print("Loading CIFAR-10 data...")
    (X_train, y_train), (X_test, y_test) = load_cifar_locally()
    if len(X_train) == 0: 
        print("Error: Could not load CIFAR-10 data.")
        return

    # --- Step 1: Run Optimization ---
    print("\n--- Skipping Optuna Optimization. Using hardcoded parameters. ---")
    # study = optuna.create_study(direction="minimize", study_name="cifar10_hard_fcnn")
    
    # study.optimize(lambda trial: objective(trial, X_train, y_train), n_trials=N_TRIALS, show_progress_bar=True)
    
    #best_params = study.best_params
    best_params = {'dropout_rate': 0.2, 'learning_rate': 0.0001, 'l2_regularization': 1e-6, 'triplet_margin': 2, 'units': [1024, 512, 256, 128], 'w_triplet': 1, 'w_penalty': 5}
    
#alpha = triplet margin= 4 or 2
#penalty = lambda. =5
#epochs = 100
#plot triplet loss curve
#train = 10000
#test = 1000
# dropout = 0.2
# lr = 1e-4
# l2reg = 1e-6



    # Add the fixed W_TRIPLET back for the final training/visualization summary
    #best_params['w_triplet'] = W_TRIPLET_FIXED 
    
    # print("\n--- Optimization Complete ---")
    # print(f"Best Loss: {study.best_value:.4f}")
    # print("Best Hyperparameters:", best_params)

    # --- Step 2: Final Full Training ---
    print(f"\n--- Starting Final Training ({EPOCHS_FULL} Epochs) with Best Params ---")
    
    tf.keras.backend.clear_session()
    
    final_encoder = build_embedding_network(LATENT_DIM, dropout_rate=best_params['dropout_rate'])
    final_triplet_model = build_triplet_model(final_encoder)

    # 2. Define FINAL Custom Loss with BEST parameters (using the HARD loss factory)
    final_loss_instance = combined_hard_triplet_loss_factory(
        best_params['w_triplet'], 
        best_params['w_penalty'], 
        best_params['triplet_margin'], 
        MAX_RADIUS
    )

    # 3. Compile and Train
    final_triplet_model.compile(
        optimizer=Adam(learning_rate=best_params['learning_rate']),
        loss=final_loss_instance
    )
    
    print("\n--- Model Summary (Residual FCNN) ---")
    final_encoder.summary()
    
    steps_per_epoch_full = N_TRIPLETS_TRIAL // BATCH_SIZE 
    final_dataset = make_dataset(X_train, y_train, BATCH_SIZE, N_TRIPLETS_TRIAL)
    
    history = final_triplet_model.fit(
        final_dataset,
        steps_per_epoch=steps_per_epoch_full,
        epochs=EPOCHS_FULL,
        verbose=1
    )
    
    print(f"\nTraining Complete. Final Loss: {history.history['loss'][-1]:.4f}")

    # --- Step 3: Visualization ---
    print("\n--- Generating Final Latent Space Visualization ---")
    indices = np.random.choice(len(X_test), min(1000, len(X_test)), replace=False)
    visualize_latent_space(final_encoder, X_test[indices], y_test[indices], best_params)

    # Return trained models and data for notebook integration
    # Returning None for 'autoencoder' as this implementation is pure Triplet (Encoder-only)
    return None, final_encoder, X_test, y_test

if __name__ == "__main__":
    run_optimization_and_full_train()