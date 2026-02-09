"""
Image Denoising Inference Script
Load trained VAE model and denoise images
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
import os
import argparse

# Custom Sampling layer (needed for loading encoder)
class Sampling(tf.keras.layers.Layer):
    """Uses (z_mean, z_log_var) to sample z"""
    
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


def load_models(encoder_path='models/vae_encoder.h5', decoder_path='models/vae_decoder.h5'):
    """Load trained encoder and decoder models"""
    print("Loading models...")
    encoder = keras.models.load_model(encoder_path, custom_objects={'Sampling': Sampling})
    decoder = keras.models.load_model(decoder_path)
    print("✓ Models loaded successfully!")
    return encoder, decoder


def add_noise(images, noise_factor=0.4):
    """Add Gaussian noise to images"""
    noisy_images = images + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=images.shape)
    noisy_images = np.clip(noisy_images, 0., 1.)
    return noisy_images


def denoise_images(encoder, decoder, noisy_images):
    """Denoise images using trained VAE"""
    z_mean, _, _ = encoder.predict(noisy_images, verbose=0)
    denoised_images = decoder.predict(z_mean, verbose=0)
    return denoised_images


def visualize_results(noisy, denoised, clean=None, n_samples=10, save_path='denoised_output.png'):
    """Visualize denoising results"""
    n_samples = min(n_samples, len(noisy))
    
    if clean is not None:
        fig, axes = plt.subplots(3, n_samples, figsize=(20, 6))
        row_labels = ['Noisy Input', 'Denoised Output', 'Original Clean']
    else:
        fig, axes = plt.subplots(2, n_samples, figsize=(20, 4))
        row_labels = ['Noisy Input', 'Denoised Output']
    
    for i in range(n_samples):
        # Noisy image
        axes[0, i].imshow(noisy[i].squeeze(), cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_ylabel(row_labels[0], fontsize=12, fontweight='bold')
        
        # Denoised image
        axes[1, i].imshow(denoised[i].squeeze(), cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_ylabel(row_labels[1], fontsize=12, fontweight='bold')
        
        # Original clean image (if available)
        if clean is not None:
            axes[2, i].imshow(clean[i].squeeze(), cmap='gray')
            axes[2, i].axis('off')
            if i == 0:
                axes[2, i].set_ylabel(row_labels[2], fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved to '{save_path}'")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Denoise Fashion-MNIST images using trained VAE')
    parser.add_argument('--input', type=str, default='fashion-mnist_test.csv', 
                        help='Input CSV file path')
    parser.add_argument('--output', type=str, default='denoised_images.npy',
                        help='Output file path for denoised images')
    parser.add_argument('--encoder', type=str, default='models/vae_encoder.h5',
                        help='Path to encoder model')
    parser.add_argument('--decoder', type=str, default='models/vae_decoder.h5',
                        help='Path to decoder model')
    parser.add_argument('--noise-factor', type=float, default=0.4,
                        help='Noise factor for adding noise (default: 0.4)')
    parser.add_argument('--n-samples', type=int, default=10,
                        help='Number of samples to visualize (default: 10)')
    
    args = parser.parse_args()
    
    # Load models
    encoder, decoder = load_models(args.encoder, args.decoder)
    
    # Load data
    print(f"\nLoading data from '{args.input}'...")
    df = pd.read_csv(args.input)
    
    labels = df.iloc[:, 0].values
    pixels = df.iloc[:, 1:].values
    
    # Normalize and reshape
    X_clean = pixels.astype('float32') / 255.0
    X_clean = X_clean.reshape(-1, 28, 28, 1)
    
    print(f"✓ Loaded {len(X_clean)} images")
    
    # Add noise
    print(f"\nAdding noise (factor={args.noise_factor})...")
    X_noisy = add_noise(X_clean, noise_factor=args.noise_factor)
    
    # Denoise all images
    print("Denoising images...")
    X_denoised = denoise_images(encoder, decoder, X_noisy)
    
    # Save denoised images
    print(f"\nSaving denoised images to '{args.output}'...")
    np.save(args.output, X_denoised)
    
    # Also save as CSV in same format as input
    csv_output = args.output.replace('.npy', '.csv')
    denoised_pixels = (X_denoised.reshape(-1, 784) * 255).astype(int)
    denoised_df = pd.DataFrame(denoised_pixels)
    denoised_df.insert(0, 'label', labels)
    denoised_df.to_csv(csv_output, index=False)
    print(f"✓ Saved denoised images as CSV to '{csv_output}'")
    
    # Visualize results
    print(f"\nGenerating visualization...")
    visualize_results(X_noisy, X_denoised, X_clean, 
                     n_samples=args.n_samples, 
                     save_path='denoised_comparison.png')
    
    # Calculate metrics
    from sklearn.metrics import mean_squared_error
    
    mse_noisy = mean_squared_error(X_clean.flatten(), X_noisy.flatten())
    mse_denoised = mean_squared_error(X_clean.flatten(), X_denoised.flatten())
    improvement = ((mse_noisy - mse_denoised) / mse_noisy * 100)
    
    print(f"\n{'='*60}")
    print("DENOISING RESULTS")
    print(f"{'='*60}")
    print(f"Total images processed:     {len(X_denoised)}")
    print(f"MSE (Noisy vs Original):    {mse_noisy:.6f}")
    print(f"MSE (Denoised vs Original): {mse_denoised:.6f}")
    print(f"Improvement:                {improvement:.2f}%")
    print(f"{'='*60}")
    print(f"\n✓ Denoising complete!")
    print(f"✓ Output saved to: {args.output}")
    print(f"✓ CSV saved to: {csv_output}")


if __name__ == '__main__':
    main()
