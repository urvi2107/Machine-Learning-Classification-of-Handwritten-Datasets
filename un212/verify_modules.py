
import numpy as np
from tensorflow.keras.utils import to_categorical
import q1
import q2
import q3
import q4
import q5
import os

print("Starting Verification Script...")

# Mocking data loading for speed/verification if files exist
if os.path.exists("handwritten-dataset-un212-train.npz"):
    print("Loading datasets...")
    train = np.load("handwritten-dataset-un212-train.npz")
    test = np.load("handwritten-dataset-un212-test.npz")

    X_train = train["images"].reshape(train["images"].shape[0], -1) / 255.0
    X_test = test["images"].reshape(test["images"].shape[0], -1) / 255.0
    y_train_raw = train["label"]
    y_test_raw = test["label"]
    
    y_train = to_categorical(y_train_raw, num_classes=10)
    y_test = to_categorical(y_test_raw, num_classes=10)
    print("Datasets loaded.")
    
    # Q1
    print("\nRunning Q1 (Import check)...")
    try:
        # Just checking function signature/import
        print(f"Q1 run function available: {q1.run_q1}")
    except Exception as e:
        print(f"Q1 Error: {e}")

    # Q2
    print("\nRunning Q2 (Import check)...")
    try:
        print(f"Q2 run function available: {q2.run_q2}")
    except Exception as e:
        print(f"Q2 Error: {e}")

    # Q3
    print("\nRunning Q3 (Import check)...")
    try:
        print(f"Q3 run function available: {q3.run_q3}")
    except Exception as e:
        print(f"Q3 Error: {e}")

    # Q4
    print("\nRunning Q4 (Import check)...")
    try:
        print(f"Q4 run function available: {q4.run_q4}")
    except Exception as e:
        print(f"Q4 Error: {e}")

    # Q5
    print("\nRunning Q5 (Import check + local data check)...")
    try:
        print(f"Q5 run function available: {q5.run_q5}")
        # Could verify CIFAR path exists
        if os.path.exists("cifar-10-batches-py") or os.path.exists("../cifar-10-batches-py"):
            print("CIFAR-10 directory found.")
        else:
            print("CIFAR-10 directory NOT found in current or parent dir.")
            
    except Exception as e:
        print(f"Q5 Error: {e}")

    print("\nAll modules imported successfully.")
    
else:
    print("Dataset files not found in current directory. Cannot verify full execution, but imports should parse.")
