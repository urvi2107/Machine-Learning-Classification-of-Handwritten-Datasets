
import numpy as np

def inspect_custom_only():
    try:
        custom_data = np.load("handwritten-dataset-un212-train.npz")
        X_custom = custom_data["images"]
        
        print(f"Custom Data Shape: {X_custom.shape}")
        
        # Stats
        print(f"Min: {X_custom.min()}")
        print(f"Max: {X_custom.max()}")
        print(f"Mean: {X_custom.mean():.4f}")
        
        # Check corners (likely background)
        # Reshape to N, H, W (assuming square)
        dim = int(np.sqrt(X_custom.shape[1]))
        X_reshaped = X_custom.reshape(-1, dim, dim)
        
        corner_val = X_reshaped[0, 0, 0]
        print(f"Corner Pixel (0,0) Value: {corner_val}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    inspect_custom_only()
