
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import Model
from sklearn.manifold import TSNE

def run_q6(encoder, X_test, y_test):
    """
    Runs Q6: Visualizes the CIFAR-10 Latent Space Results from Q5
    and compares it with t-SNE embedding of the original data.
    
    Parameters:
    encoder (Model): The trained encoder model from Q5.
    X_test (numpy.ndarray): Test data images (N, 32, 32, 3).
    y_test (numpy.ndarray): Test data labels (N,).
    """
    MAX_RADIUS = 10.0
    REG_WEIGHT = 0.001
    N_SAMPLES = 50000 
    seed = 42
    
    # ensure we don't try to sample more than we have
    n_test = X_test.shape[0]
    indices = np.random.choice(n_test, min(N_SAMPLES, n_test), replace=False)
    
    X_sample = X_test[indices]
    y_sample = y_test[indices]
    
    print(f"\n--- Starting Q6: Latent Space Analysis ---")
    print(f"Sub-sampling {len(X_sample)} images for visualization...")

    # 1. Latent Space (Encoder Output)
    print("Generating Latent Space Encodings...")
    z_test = encoder.predict(X_sample, verbose=0)
    
    # 2. t-SNE on Original Data
    print("Running t-SNE on Original Images (this may take a moment)...")
    # Flatten images for t-SNE: (N, 32, 32, 3) -> (N, 3072)
    X_flat = X_sample.reshape(X_sample.shape[0], -1)
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=seed, init='pca', learning_rate='auto')
    z_tsne = tsne.fit_transform(X_flat)

    # 3. Visualisation
    print("Plotting comparison...")
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    cmap = plt.cm.tab10

    # Plot 1: Latent Space
    for i, class_name in enumerate(classes):
        idx = (y_sample == i)
        axes[0].scatter(z_test[idx, 0], z_test[idx, 1], label=class_name, color=cmap(i/10), alpha=0.6, s=15)
    
    axes[0].set_xlabel('$z_1$')
    axes[0].set_ylabel('$z_2$')
    axes[0].set_title(f'Learned Latent Space (Soft Margin $\\lambda={REG_WEIGHT}$)')
    axes[0].grid(True, linestyle=':', alpha=0.6)
    

    # Plot 2: t-SNE
    for i, class_name in enumerate(classes):
        idx = (y_sample == i)
        axes[1].scatter(z_tsne[idx, 0], z_tsne[idx, 1], label=class_name, color=cmap(i/10), alpha=0.6, s=15)
    
    axes[1].set_xlabel('t-SNE Dim 1')
    axes[1].set_ylabel('t-SNE Dim 2')
    axes[1].set_title('t-SNE Embedding of Original Images (Benchmark)')
    axes[1].grid(True, linestyle=':', alpha=0.6)
    
    
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc = "center left", fontsize = 12, title='CIFAR-10 Classes', markerscale=1.5)
    plt.subplots_adjust(right=0.85) # Make room for legend
    
    plt.suptitle("Comparsion: Autoencoder Latent Space vs. t-SNE", fontsize=16)
    plt.show()

    print("Q6 Visualization Complete.")
