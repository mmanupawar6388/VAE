"""
Variational Autoencoder for Fashion-MNIST Image Denoising
This script trains a VAE to denoise Fashion-MNIST images
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
import os

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("Loading Fashion-MNIST data...")
df = pd.read_csv('fashion-mnist_test.csv')

# Extract labels and pixel values
labels = df.iloc[:, 0].values
pixels = df.iloc[:, 1:].values

# Normalize pixel values to [0, 1]
X_clean = pixels.astype('float32') / 255.0
X_clean = X_clean.reshape(-1, 28, 28, 1)

print(f"Data shape: {X_clean.shape}")
print(f"Labels shape: {labels.shape}")

# Add noise to create noisy images
def add_noise(images, noise_factor=0.3):
    """Add Gaussian noise to images"""
    noisy_images = images + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=images.shape)
    noisy_images = np.clip(noisy_images, 0., 1.)
    return noisy_images

X_noisy = add_noise(X_clean, noise_factor=0.4)

# Split data
X_train_noisy, X_val_noisy, X_train_clean, X_val_clean = train_test_split(
    X_noisy, X_clean, test_size=0.2, random_state=42
)

print(f"Training samples: {X_train_noisy.shape[0]}")
print(f"Validation samples: {X_val_noisy.shape[0]}")


# VAE Sampling Layer
class Sampling(layers.Layer):
    """Uses (z_mean, z_log_var) to sample z, the vector encoding a digit."""
    
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


# Build VAE Encoder
def build_encoder(latent_dim=32):
    """Build the encoder network"""
    encoder_inputs = keras.Input(shape=(28, 28, 1), name='encoder_input')
    
    x = layers.Conv2D(32, 3, activation='relu', strides=2, padding='same')(encoder_inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, activation='relu', strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, activation='relu', strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    z_mean = layers.Dense(latent_dim, name='z_mean')(x)
    z_log_var = layers.Dense(latent_dim, name='z_log_var')(x)
    z = Sampling()([z_mean, z_log_var])
    
    encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name='encoder')
    return encoder


# Build VAE Decoder
def build_decoder(latent_dim=32):
    """Build the decoder network"""
    latent_inputs = keras.Input(shape=(latent_dim,), name='decoder_input')
    
    x = layers.Dense(7 * 7 * 128, activation='relu')(latent_inputs)
    x = layers.Reshape((7, 7, 128))(x)
    
    x = layers.Conv2DTranspose(128, 3, activation='relu', strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2DTranspose(64, 3, activation='relu', strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2DTranspose(32, 3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    
    decoder_outputs = layers.Conv2D(1, 3, activation='sigmoid', padding='same', name='decoder_output')(x)
    
    decoder = Model(latent_inputs, decoder_outputs, name='decoder')
    return decoder


# Build VAE Model
class VAE(Model):
    """Variational Autoencoder for denoising"""
    
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
    
    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]
    
    def train_step(self, data):
        noisy_images, clean_images = data
        
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(noisy_images)
            reconstruction = self.decoder(z)
            
            # Reconstruction loss
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(
                    keras.losses.binary_crossentropy(clean_images, reconstruction),
                    axis=(1, 2)
                )
            )
            
            # KL divergence loss
            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
            
            # Total loss
            total_loss = reconstruction_loss + 0.1 * kl_loss
        
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }
    
    def test_step(self, data):
        noisy_images, clean_images = data
        
        z_mean, z_log_var, z = self.encoder(noisy_images)
        reconstruction = self.decoder(z)
        
        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(
                keras.losses.binary_crossentropy(clean_images, reconstruction),
                axis=(1, 2)
            )
        )
        
        kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
        kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
        
        total_loss = reconstruction_loss + 0.1 * kl_loss
        
        return {
            "loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "kl_loss": kl_loss,
        }


# Build and compile the model
print("\nBuilding VAE model...")
latent_dim = 32
encoder = build_encoder(latent_dim)
decoder = build_decoder(latent_dim)
vae = VAE(encoder, decoder)

vae.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001))

print("\nEncoder summary:")
encoder.summary()
print("\nDecoder summary:")
decoder.summary()

# Callbacks
callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]

# Create models directory
os.makedirs('models', exist_ok=True)

# Train the model
print("\nTraining VAE...")
history = vae.fit(
    X_train_noisy, X_train_clean,
    epochs=50,
    batch_size=128,
    validation_data=(X_val_noisy, X_val_clean),
    callbacks=callbacks,
    verbose=1
)

# Save the final model
print("\nSaving models...")
encoder.save('models/vae_encoder.h5')
decoder.save('models/vae_decoder.h5')
vae.save_weights('models/vae_weights.h5')

# Plot training history
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Total Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 2)
plt.plot(history.history['reconstruction_loss'], label='Train Recon Loss')
plt.plot(history.history['val_reconstruction_loss'], label='Val Recon Loss')
plt.title('Reconstruction Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 3)
plt.plot(history.history['kl_loss'], label='Train KL Loss')
plt.plot(history.history['val_kl_loss'], label='Val KL Loss')
plt.title('KL Divergence Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
print("Training history saved to 'training_history.png'")

# Generate denoised samples
print("\nGenerating denoised samples...")
n_samples = 10
sample_indices = np.random.choice(len(X_val_noisy), n_samples, replace=False)

sample_noisy = X_val_noisy[sample_indices]
sample_clean = X_val_clean[sample_indices]

# Denoise using VAE
z_mean, _, _ = encoder.predict(sample_noisy)
sample_denoised = decoder.predict(z_mean)

# Visualize results
fig, axes = plt.subplots(3, n_samples, figsize=(20, 6))

for i in range(n_samples):
    # Noisy image
    axes[0, i].imshow(sample_noisy[i].squeeze(), cmap='gray')
    axes[0, i].axis('off')
    if i == 0:
        axes[0, i].set_title('Noisy', fontsize=12, fontweight='bold')
    
    # Denoised image
    axes[1, i].imshow(sample_denoised[i].squeeze(), cmap='gray')
    axes[1, i].axis('off')
    if i == 0:
        axes[1, i].set_title('Denoised', fontsize=12, fontweight='bold')
    
    # Original clean image
    axes[2, i].imshow(sample_clean[i].squeeze(), cmap='gray')
    axes[2, i].axis('off')
    if i == 0:
        axes[2, i].set_title('Original', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('denoising_results.png', dpi=150, bbox_inches='tight')
print("Denoising results saved to 'denoising_results.png'")

# Calculate metrics
from sklearn.metrics import mean_squared_error

mse_noisy = mean_squared_error(sample_clean.flatten(), sample_noisy.flatten())
mse_denoised = mean_squared_error(sample_clean.flatten(), sample_denoised.flatten())

print(f"\n{'='*60}")
print("DENOISING PERFORMANCE METRICS")
print(f"{'='*60}")
print(f"MSE (Noisy vs Original):    {mse_noisy:.6f}")
print(f"MSE (Denoised vs Original): {mse_denoised:.6f}")
print(f"Improvement:                {((mse_noisy - mse_denoised) / mse_noisy * 100):.2f}%")
print(f"{'='*60}")

print("\n✓ Training complete! Models saved in 'models/' directory")
print("✓ Ready for deployment!")
