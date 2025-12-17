
import optuna
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import os
import random
import numpy as np
import pickle
import matplotlib.pyplot as plt

def load_data():
    """
    Loads the training and test custom handwritten data from the .npz files.

    Returns
    -------
    (X_train, y_train), (X_test, y_test) : tuple
    """

    train = np.load("handwritten-dataset-un212-train.npz")
    test = np.load("handwritten-dataset-un212-test.npz")
    X_train = train["images"].reshape(train["images"].shape[0], -1)
    X_test = test["images"].reshape(test["images"].shape[0], -1)
    y_train = to_categorical(train["label"], num_classes=10)
    y_test = to_categorical(test["label"], num_classes=10)
    return (X_train, y_train), (X_test, y_test)


def run_q1():
    """
    Runs the hyperparameter tuning for Q1 using Optuna.
    Returns the best hyperparameters.

    Returns
    -------
    trial : optuna.trial.Trial
        The best hyperparameters.
    X_train : numpy.ndarray
        The training data.
    y_train : numpy.ndarray
        The training labels.
    X_test : numpy.ndarray
        The test data.
    y_test : numpy.ndarray
        The test labels.
    """
    SEED_VALUE = 0 
    os.environ['PYTHONHASHSEED'] = str(SEED_VALUE)
    random.seed(SEED_VALUE)
    np.random.seed(SEED_VALUE)
    tf.random.set_seed(SEED_VALUE)

    (X_train, y_train), (X_test, y_test) = load_data()

    def objective(trial):
        num_layers = trial.suggest_int('num_layers', 1, 3)
        # activation = trial.suggest_categorical('activation', ['relu','tanh'])
        dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.3)
        units = trial.suggest_categorical('units', [64,128, 256, 512])
        learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_categorical('batch_size', [64, 128, 256,512])
        
        model = Sequential()
        model.add(Flatten(input_shape=(X_train.shape[1],)))
        
        for i in range(num_layers):
            model.add(Dense(units=units))
            model.add(BatchNormalization())
            model.add(Activation('relu'))
            model.add(Dropout(dropout_rate))
        
        model.add(Dense(10, activation='softmax')) # Output layer for 10 classes

        model.compile(optimizer=Adam(learning_rate=learning_rate),
                      loss='categorical_crossentropy', 
                      metrics=['accuracy'])

        # Training
        early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        model.fit(X_train, y_train, 
                  validation_split=0.2,
                  epochs=20, # Increased epochs to allow early stopping to work
                  batch_size=batch_size, 
                  callbacks=[early_stopping],
                  verbose=0)

        score = model.evaluate(X_test, y_test, verbose=0)
        accuracy = score[1]
        return accuracy


    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=20)

    print("Best trial:")
    trial = study.best_trial
    print("Accuracy: ", trial.value)
    print("Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))

    return trial.params, X_train, y_train, X_test, y_test, retrain_best_model(trial.params, X_train, y_train, X_test, y_test)


def retrain_best_model(best_params, X_train, y_train, X_test, y_test):
    """
    Retrains the model with the best parameters found.
    Saves weights and history.

    Parameters
    ----------
    best_params : dict
        The best parameters found by Optuna.
    X_train : numpy.ndarray
        The training data.
    y_train : numpy.ndarray
        The training labels.
    X_test : numpy.ndarray
        The test data.
    y_test : numpy.ndarray
        The test labels.
    
    Returns
    -------
    history : tf.keras.callbacks.History
        The history of the training process.
    """
    # Retrain the best model to capture history
    
    # RESET SEEDS FOR REPRODUCIBILITY
    # This ensures that the retraining starts from a known state, 
    # matching the behavior in q2.py
    SEED_VALUE = 0
    os.environ['PYTHONHASHSEED'] = str(SEED_VALUE)
    random.seed(SEED_VALUE)
    np.random.seed(SEED_VALUE)
    tf.random.set_seed(SEED_VALUE)

    model = Sequential()
    model.add(Flatten(input_shape=(X_train.shape[1],)))
    
    for i in range(best_params['num_layers']):
        model.add(Dense(units=best_params['units']))
        model.add(BatchNormalization())
        model.add(Activation('relu'))
        model.add(Dropout(best_params['dropout_rate']))
    
    model.add(Dense(10, activation='softmax'))

    model.compile(optimizer=Adam(learning_rate=best_params['learning_rate']),
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])

    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True) # Slightly higher patience for final train
    history = model.fit(X_train, y_train, 
              validation_split=0.2,
              epochs=50, # Increased epochs
              batch_size=best_params['batch_size'], 
              callbacks=[early_stopping],
              verbose=0)
    
    model.save_weights('q2_optimal_weights.weights.h5')
    
    # Save training history
    with open('q1_history.pkl', 'wb') as f:
        pickle.dump(history.history, f)

    #save best_params
    np.save('q2_best_params.npy', best_params)
        
    return history


def plot_losses(history):
    """
    Plots the training and validation loss over epochs.

    Parameters
    ----------
    history : tf.keras.callbacks.History
        The history of the training process.

    Returns
    -------
    None
    """
    
    if hasattr(history, 'history'):
        history_dict = history.history
    else:
        history_dict = history

    plt.plot(history_dict['loss'], label='Training Loss')
    plt.plot(history_dict['val_loss'], label='Validation Loss')
    plt.title('Fig 1.1: Training and Validation Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot Accuracy vs Epoch
    plt.figure(figsize=(10, 5))
    plt.plot(history_dict['accuracy'], label='Training Accuracy')
    plt.plot(history_dict['val_accuracy'], label='Validation Accuracy')
    plt.title('Fig 1.2: Training and Validation Accuracy over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.show()

