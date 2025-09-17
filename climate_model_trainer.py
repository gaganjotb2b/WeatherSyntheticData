import numpy as np
import pandas as pd
import tensorflow as tf
import argparse
import os
from tensorflow.keras.optimizers.schedules import PolynomialDecay
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Import from existing modules
from time_trans_vae import Time_Trans_VAE
from time_trans_aae.aae import aae_model
from time_trans_aae.networks import cnn_enc, cautrans_dec, discriminator
from tools import MinMaxScaler
from data_preprocessing import ClimateDataProcessor

class ClimateModelTrainer:
    """
    Trainer class for Climate Time-Transformer models
    """
    
    def __init__(self, model_type='vae', seq_len=100, latent_dim=32):
        """
        Initialize the trainer
        
        Args:
            model_type: 'vae' or 'aae'
            seq_len: Length of time series sequences
            latent_dim: Latent dimension size
        """
        self.model_type = model_type
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.model = None
        self.history = None
        
    def load_data(self, dataset_name='climate_combined'):
        """
        Load preprocessed data
        
        Args:
            dataset_name: Name of the dataset file
            
        Returns:
            Training and validation data
        """
        processor = ClimateDataProcessor(seq_len=self.seq_len)
        data = processor.load_processed_data(f'{dataset_name}.npy')
        
        # Split into train/validation
        N = len(data)
        N_train = int(N * 0.8)
        N_valid = N - N_train
        
        # Shuffle data
        np.random.shuffle(data)
        
        train_data = data[:N_train]
        valid_data = data[N_train:]
        
        print(f"Training data shape: {train_data.shape}")
        print(f"Validation data shape: {valid_data.shape}")
        
        return train_data, valid_data
    
    def train_vae_model(self, train_data, valid_data, epochs=200, batch_size=64):
        """
        Train VAE-based Time-Transformer model
        
        Args:
            train_data: Training data
            valid_data: Validation data
            epochs: Number of training epochs
            batch_size: Batch size
        """
        print("Training VAE-based Time-Transformer model...")
        
        N, T, D = train_data.shape
        
        # Model parameters - simplified for stability
        hidden_layer_sizes = [32, 64, 128]  # Reduced for better compatibility
        dilations = [1, 2]  # Simplified dilations
        k_size = 3  # Smaller kernel size
        head_size = 16  # Smaller head size
        num_heads = 2  # Fewer heads
        dropout = 0.1  # Reduced dropout
        
        # Create VAE model
        self.model = Time_Trans_VAE(
            seq_len=T,
            feat_dim=D,
            latent_dim=self.latent_dim,
            hidden_layer_sizes=hidden_layer_sizes,
            dilations=dilations,
            k_size=k_size,
            head_size=head_size,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Compile model
        self.model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001))
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6)
        ]
        
        # Train model
        self.history = self.model.fit(
            train_data, train_data,
            validation_data=(valid_data, valid_data),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("VAE training completed!")
        return self.history
    
    def train_aae_model(self, train_data, valid_data, epochs=500, batch_size=128):
        """
        Train AAE-based Time-Transformer model
        
        Args:
            train_data: Training data
            valid_data: Validation data
            epochs: Number of training epochs
            batch_size: Batch size
        """
        print("Training AAE-based Time-Transformer model...")
        
        N, T, D = train_data.shape
        ts_shape = (T, D)
        
        # Create encoder
        encoder = cnn_enc(
            input_shape=ts_shape,
            latent_dim=self.latent_dim,
            n_filters=[64, 128, 256],
            k_size=4,
            dropout=0.2
        )
        
        # Create decoder
        decoder = cautrans_dec(
            input_shape=self.latent_dim,
            ts_shape=ts_shape,
            n_block=1,
            head_size=64,
            num_heads=3,
            n_filters=[128, 64],
            k_size=4,
            dilations=[1, 4],
            dropout=0.2
        )
        
        # Create discriminator
        disc = discriminator(input_shape=self.latent_dim, hidden_unit=32)
        
        # Create AAE model
        self.model = aae_model(
            encoder=encoder,
            decoder=decoder,
            discriminator=disc,
            latent_dim=self.latent_dim,
            dis_steps=1,
            gen_steps=1
        )
        
        # Optimizers
        ae_schedule = PolynomialDecay(initial_learning_rate=0.005, decay_steps=300, end_learning_rate=0.0025, power=0.5)
        dc_schedule = PolynomialDecay(initial_learning_rate=0.001, decay_steps=300, end_learning_rate=0.0001, power=0.5)
        ge_schedule = PolynomialDecay(initial_learning_rate=0.001, decay_steps=300, end_learning_rate=0.0001, power=0.5)
        
        ae_opt = tf.keras.optimizers.Adam(ae_schedule)
        dc_opt = tf.keras.optimizers.Adam(dc_schedule)
        ge_opt = tf.keras.optimizers.Adam(ge_schedule)
        
        # Loss functions
        def ae_loss(ori_ts, rec_ts):
            return tf.keras.metrics.mse(ori_ts, rec_ts)
        
        def dis_loss(y_true, y_pred):
            return tf.keras.metrics.binary_crossentropy(y_true=y_true, y_pred=y_pred, from_logits=True)
        
        def gen_loss(y_true, y_pred):
            return tf.keras.metrics.binary_crossentropy(y_true=y_true, y_pred=y_pred, from_logits=True)
        
        # Compile model
        self.model.compile(
            rec_opt=ae_opt, rec_obj=ae_loss,
            dis_opt=dc_opt, dis_obj=dis_loss,
            gen_opt=ge_opt, gen_obj=gen_loss
        )
        
        # Train model
        self.history = self.model.fit(
            train_data,
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        
        print("AAE training completed!")
        return self.history
    
    def generate_synthetic_data(self, num_samples=1000):
        """
        Generate synthetic climate data
        
        Args:
            num_samples: Number of synthetic samples to generate
            
        Returns:
            Generated synthetic data
        """
        print(f"Generating {num_samples} synthetic samples...")
        
        if self.model_type == 'vae':
            # Generate random latent vectors
            z = np.random.normal(0, 1, (num_samples, self.latent_dim))
            
            # Decode to generate synthetic data
            synthetic_data = self.model.decoder.predict(z, verbose=0)
            
        elif self.model_type == 'aae':
            # Generate random latent vectors
            z = np.random.normal(0, 1, (num_samples, self.latent_dim))
            
            # Decode to generate synthetic data
            synthetic_data = self.model.decoder.predict(z, verbose=0)
        
        print(f"Generated synthetic data shape: {synthetic_data.shape}")
        return synthetic_data
    
    def save_model(self, model_path):
        """
        Save trained model
        
        Args:
            model_path: Path to save the model
        """
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        
        if self.model_type == 'vae':
            # Save VAE model using custom save method
            try:
                self.model.save(model_path)
                print(f"VAE model saved using custom save method")
            except Exception as e:
                print(f"Custom save failed: {e}")
                # Fallback to standard save
                self.model.save_weights(os.path.join(model_path, 'vae_weights.h5'))
                print(f"VAE weights saved as fallback")
        else:
            # Save AAE model weights
            self.model.save_weights(os.path.join(model_path, 'aae_weights.h5'))
            # Also save the full model
            self.model.save(os.path.join(model_path, 'aae_model'))
        
        # Save training history
        if self.history is not None:
            history_df = pd.DataFrame(self.history.history)
            history_df.to_csv(os.path.join(model_path, 'training_history.csv'), index=False)
        
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path):
        """
        Load trained model
        
        Args:
            model_path: Path to load the model from
        """
        if self.model_type == 'vae':
            # Try to load using custom load method first
            try:
                from time_trans_vae import Time_Trans_VAE
                self.model = Time_Trans_VAE.load(model_path)
                print(f"VAE model loaded using custom load method from {model_path}")
            except Exception as e:
                print(f"Custom load failed: {e}")
                # Fallback to standard load
                try:
                    self.model.load_weights(os.path.join(model_path, 'vae_weights.h5'))
                    print(f"VAE weights loaded from {model_path}")
                except:
                    print(f"Could not load VAE model from {model_path}")
        else:
            # Try to load full model first, then weights
            try:
                self.model = tf.keras.models.load_model(os.path.join(model_path, 'aae_model'))
                print(f"Full AAE model loaded from {model_path}")
            except:
                self.model.load_weights(os.path.join(model_path, 'aae_weights.h5'))
                print(f"AAE weights loaded from {model_path}")

def main():
    """
    Main training function
    """
    parser = argparse.ArgumentParser(description='Train Climate Time-Transformer Model')
    parser.add_argument('--model_type', default='vae', choices=['vae', 'aae'], help='Model type')
    parser.add_argument('--dataset', default='climate_combined', help='Dataset name')
    parser.add_argument('--seq_len', default=100, type=int, help='Sequence length')
    parser.add_argument('--latent_dim', default=32, type=int, help='Latent dimension')
    parser.add_argument('--epochs', default=200, type=int, help='Number of epochs')
    parser.add_argument('--batch_size', default=64, type=int, help='Batch size')
    parser.add_argument('--save_path', default='saved_models', help='Model save path')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = ClimateModelTrainer(
        model_type=args.model_type,
        seq_len=args.seq_len,
        latent_dim=args.latent_dim
    )
    
    # Load data
    train_data, valid_data = trainer.load_data(args.dataset)
    
    # Train model
    if args.model_type == 'vae':
        trainer.train_vae_model(train_data, valid_data, args.epochs, args.batch_size)
    else:
        trainer.train_aae_model(train_data, valid_data, args.epochs, args.batch_size)
    
    # Save model
    model_path = os.path.join(args.save_path, f'{args.model_type}_climate_model')
    trainer.save_model(model_path)
    
    # Generate some synthetic data for testing
    synthetic_data = trainer.generate_synthetic_data(100)
    
    print("Training completed successfully!")
    print(f"Synthetic data sample shape: {synthetic_data.shape}")

if __name__ == "__main__":
    main()
