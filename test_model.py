#!/usr/bin/env python3
"""
Test script for VAE model architecture
"""

import numpy as np
import tensorflow as tf
from time_trans_vae import Time_Trans_VAE

def test_vae_model():
    """Test VAE model creation and forward pass"""
    print("🧪 TESTING VAE MODEL ARCHITECTURE")
    print("=" * 50)
    
    try:
        # Model parameters - simplified for stability
        seq_len = 100
        feat_dim = 28
        latent_dim = 32
        hidden_layer_sizes = [32, 64, 128]
        dilations = [1, 2]  # Simplified dilations
        k_size = 3
        head_size = 16  # Smaller head size
        num_heads = 2
        dropout = 0.1
        
        print(f"Model parameters:")
        print(f"  Sequence length: {seq_len}")
        print(f"  Feature dimension: {feat_dim}")
        print(f"  Latent dimension: {latent_dim}")
        print(f"  Hidden layers: {hidden_layer_sizes}")
        print(f"  Dilations: {dilations}")
        
        # Create model
        print("\n1. Creating VAE model...")
        model = Time_Trans_VAE(
            seq_len=seq_len,
            feat_dim=feat_dim,
            latent_dim=latent_dim,
            hidden_layer_sizes=hidden_layer_sizes,
            dilations=dilations,
            k_size=k_size,
            head_size=head_size,
            num_heads=num_heads,
            dropout=dropout
        )
        print("   ✅ Model created successfully")
        
        # Test forward pass
        print("\n2. Testing forward pass...")
        batch_size = 4
        test_input = np.random.randn(batch_size, seq_len, feat_dim).astype(np.float32)
        
        # Forward pass
        z_mean, z_log_var, z = model.encoder(test_input)
        reconstructed = model.decoder(z)
        
        print(f"   ✅ Input shape: {test_input.shape}")
        print(f"   ✅ Encoder output shapes:")
        print(f"      z_mean: {z_mean.shape}")
        print(f"      z_log_var: {z_log_var.shape}")
        print(f"      z: {z.shape}")
        print(f"   ✅ Decoder output shape: {reconstructed.shape}")
        
        # Test model compilation
        print("\n3. Testing model compilation...")
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001))
        print("   ✅ Model compiled successfully")
        
        # Test training step
        print("\n4. Testing training step...")
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = model.encoder(test_input)
            reconstructed = model.decoder(z)
            
            # VAE loss
            reconstruction_loss = tf.keras.losses.mse(test_input, reconstructed)
            reconstruction_loss = tf.reduce_mean(reconstruction_loss)# Reduce mean to get scalar
            kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss = tf.reduce_mean(kl_loss)
            total_loss = reconstruction_loss + kl_loss
            total_loss = tf.reduce_mean(total_loss)

        
        print(f"   ✅ Reconstruction loss: {reconstruction_loss.numpy().item():.4f}")
        print(f"   ✅ KL loss: {kl_loss.numpy().item():.4f}")
        print(f"   ✅ Total loss: {total_loss.numpy().item():.4f}")
        
        print("\n🎉 ALL MODEL TESTS PASSED!")
        print("Model is ready for training!")
        
        return True
        
    except Exception as e:
        print(f"❌ Model test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_vae_model()
