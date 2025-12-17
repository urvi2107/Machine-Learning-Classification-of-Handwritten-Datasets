
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import os
import random
from q1 import run_q1, load_data
from tensorflow.keras.utils import to_categorical


SEED_VALUE = 0

def set_reproducible_seeds(seed):
    """Sets seeds for Python, NumPy, and TensorFlow."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)



def build_optimal_model(params, input_dim):
    """Builds the model using the optimal hyperparameters from Q1.
    
    Parameters:
        params (dict): Dictionary containing the optimal hyperparameters.
        input_dim (int): Number of input features.
    
    Returns:
        model: Compiled Keras model with the optimal hyperparameters.
    """

    model = Sequential()
    
    model.add(Dense(units=params['units'], input_shape=(input_dim,)))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(params['dropout_rate']))

    for _ in range(1, params['num_layers']):
        model.add(Dense(units=params['units']))
        model.add(BatchNormalization())
        model.add(Activation('relu'))
        model.add(Dropout(params['dropout_rate']))

    model.add(Dense(10, activation='softmax'))
    
    optimizer = Adam(learning_rate=params['learning_rate'])
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    return model



def run_q2(X_train, y_train, X_test, y_test, params=None):
    """
    Runs Q2: Reproducibility Analysis.
    Compares the saved optimal model (Original) with a newly trained one (New Run).
    
    Parameters:
        X_train (numpy.ndarray): The training data.
        y_train (numpy.ndarray): The training labels.
        X_test (numpy.ndarray): The test data.
        y_test (numpy.ndarray): The test labels.
        params (dict): Ignored, as we load from file.
    
    Returns:
        initial_match (bool): True if the accuracies match, False otherwise.
        final_match (bool): True if the accuracies match, False otherwise.
        model (tf.keras.Model): The newly trained model.
    """
    INPUT_DIM = X_train.shape[1]
    EPOCHS_TO_RUN = 50 # Match Q1 epochs
    
    initial_accuracies = {}
    final_accuracies = {}

    # Load best params
    try:
        best_params = np.load('q2_best_params.npy', allow_pickle=True).item()
        print("Loaded best_params from file.")
    except Exception as e:
        print(f"Could not load best_params from file, using passed params. Error: {e}")
        best_params = params

    if best_params is None:
        raise ValueError("No parameters available for Q2.")

    #Run A: Original Model (Loaded Weights) 
    run_name = "Original Model"
    print(f"\n--- {run_name} ---")
    set_reproducible_seeds(SEED_VALUE)
    model_orig = build_optimal_model(best_params, INPUT_DIM)
    
    #Initial score (random weights) - for structure check
    initial_score = model_orig.evaluate(X_test, y_test, verbose=0)
    initial_accuracies[run_name] = initial_score[1]
    print(f"{run_name} Initial Test Accuracy (Random): {initial_score[1]:.4f}")

    #Load weights
    try:
        model_orig.load_weights('q2_optimal_weights.weights.h5')
        print(f"Loaded weights from q2_optimal_weights.weights.h5")
        
        # Test Accuracy
        final_score = model_orig.evaluate(X_test, y_test, verbose=0)
        final_accuracies[run_name] = final_score[1]
        print(f"{run_name} Test Accuracy (Loaded):   {final_score[1]:.4f}")
    except Exception as e:
        print(f"Failed to load weights: {e}")
        final_accuracies[run_name] = 0.0


    #Run B: New Training 
    run_name = "New Run"
    print(f"\n--- {run_name} ---")
    set_reproducible_seeds(SEED_VALUE) # IMPORTANT: Same seed
    model_new = build_optimal_model(best_params, INPUT_DIM)
    
    initial_score = model_new.evaluate(X_test, y_test, verbose=0)
    initial_accuracies[run_name] = initial_score[1]
    print(f"{run_name} Initial Test Accuracy: {initial_score[1]:.4f}")
    
    # Train the Model
    print(f"{run_name} Training...")
    
    # EXACTLY MATCH Q1 Training Configuration
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    model_new.fit(X_train, y_train, 
              validation_split=0.2, # Use same split to match Q1 behavior
              epochs=EPOCHS_TO_RUN, 
              batch_size=best_params.get('batch_size', 128), 
              callbacks=[early_stopping],
              verbose=0)
    
    # Test Accuracy AFTER Training
    final_score = model_new.evaluate(X_test, y_test, verbose=0)
    final_accuracies[run_name] = final_score[1]
    print(f"{run_name} Final Test Accuracy:   {final_score[1]:.4f}")

    print("\n--- FINAL REPRODUCIBILITY ANALYSIS ---")

    #Initial accuracy comparison (should match if seed is same)
    initial_match = np.isclose(initial_accuracies["Original Model"], initial_accuracies["New Run"], atol=1e-6)
    
    #Final accuracy comparison (Loaded vs Retrained) - Expect match if training is deterministic
    final_match = np.isclose(final_accuracies["Original Model"], final_accuracies["New Run"], atol=1e-4)

    print(f"Initial Initialization Match: {initial_match}")
    print(f"Final Trained Accuracy Match: {final_match}")
    print(f"Original: {final_accuracies['Original Model']:.4f}, New: {final_accuracies['New Run']:.4f}")

    return initial_match and final_match, model_new
