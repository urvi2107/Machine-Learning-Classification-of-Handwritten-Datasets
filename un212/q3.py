
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
# Importing from q2 module
from q2 import build_optimal_model, set_reproducible_seeds
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

def run_q3(params, X_test_custom, y_test_custom, trained_model=None):
    """
    Runs Q3: Analysis and Interpretation & Standard MNIST Comparison.
    
    1. Evaluates custom model on CUSTOM dataset (Metrics, Confusion Matrix).
    2. Evaluates custom model on STANDARD MNIST (Transfer).
    3. Trains baseline model on STANDARD MNIST.
    
    Parameters:
    params (dict): Dictionary of hyperparameters for the model.
    X_test_custom (numpy.ndarray): Test data for the custom dataset.
    y_test_custom (numpy.ndarray): Test labels for the custom dataset.
    trained_model (tf.keras.Model, optional): Trained custom model to evaluate on custom dataset.

    Returns:
    final_loss (float): Final test loss of the model.
    final_accuracy (float): Final test accuracy of the model.
    """
    mnist = tf.keras.datasets.mnist
    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = mnist.load_data()

    x_train = x_train_raw / 255.0
    x_test = x_test_raw / 255.0

    input_dim = 28 * 28 # 784
    x_train = x_train.reshape(x_train.shape[0], input_dim)
    x_test = x_test.reshape(x_test.shape[0], input_dim)
    print(f"Input shape after flattening: {x_train.shape}")

    y_train = to_categorical(y_train_raw, num_classes=10)
    y_test = to_categorical(y_test_raw, num_classes=10)
    print(f"Output label shape after encoding: {y_train.shape}")


    # Analysis of Custom Model on Custom Dataset
    if trained_model is not None:
        print(" ANALYSIS OF CUSTOM MODEL ON CUSTOM DATASET:")
        
        # A. Predictions
        y_pred_probs = trained_model.predict(X_test_custom, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = np.argmax(y_test_custom, axis=1)
        
        # B. Classification Report (Precision, Recall, F1)
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, digits=4))
        
        # C. Confusion Matrix
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap=plt.cm.Blues)
        plt.title("Confusion Matrix - Custom Dataset")
        plt.show()
        
        # E. Hyperparameter Insights
        print("\nHyperparameter Insights:")
        print(f"Best Params Used: {params}")

    # Transfer Evaluation (Custom Model on Standard MNIST)
    if trained_model is not None:
        print("\nEVALUATION OF CUSTOM-TRAINED MODEL ON STANDARD MNIST")
        transfer_score = trained_model.evaluate(x_test, y_test, verbose=0)
        print(f"Transfer Loss:     {transfer_score[0]:.4f}")
        print(f"Transfer Accuracy: {transfer_score[1]*100:.2f}%")


    #Model Building and Training
    SEED_VALUE = 0
    EPOCHS_TO_RUN = 20 
    
    set_reproducible_seeds(SEED_VALUE)
    model = build_optimal_model(params, input_dim)

    print("Starting training of Optimal Model on standard MNIST...")
    model.fit(x_train, y_train, 
              epochs=EPOCHS_TO_RUN, 
              batch_size=128, 
              verbose=1)

    # Final Test Accuracy AFTER Training
    final_score = model.evaluate(x_test, y_test, verbose=0)
    final_loss = final_score[0]
    final_accuracy = final_score[1]

    print("\nStandard MNIST Comparison Results:")
    print(f"Final Test Loss: {final_loss:.4f}")
    print(f"Final Test Accuracy: {final_accuracy*100:.2f}%")
    
    return final_loss, final_accuracy
