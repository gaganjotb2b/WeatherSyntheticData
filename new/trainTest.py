from sklearn.model_selection import train_test_split
import numpy as np
from new.app import combined_data_scaled



SEQ_LENGTH = 20
def create_sequences(data, seq_length):
    xs = []
    for i in range(len(data) - seq_length):
        xs.append(data[i:(i+seq_length)].values)
    return np.array(xs)

sequences= create_sequences(combined_data_scaled, SEQ_LENGTH)
print(sequences.shape)
# Train-validation-test split (70%-15%-15%)


train_val, test = train_test_split(sequences, test_size=0.15, random_state=42, shuffle=False)
train, val = train_test_split(train_val, test_size=0.1765, random_state=42, shuffle=False)  # 0.1765 * 85% ≈ 15%

print(f'Train shape: {train.shape}')
print(f'Validation shape: {val.shape}')
print(f'Test shape: {test.shape}')

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from time_trans_vae import Time_Trans_VAE  # ਤੁਹਾਡਾ model class

# Data ਤਿਆਰ ਕਰੋ - numpy arrays already ready ਹਨ
x_train = train.astype(np.float32)
x_train = np.nan_to_num(x_train, nan=0.0, posinf=1e10, neginf=-1e10)
x_val = val.astype(np.float32)
x_val = np.nan_to_num(x_val, nan=0.0, posinf=1e10, neginf=-1e10)
x_test = test.astype(np.float32)
x_test = np.nan_to_num(x_test, nan=0.0, posinf=1e10, neginf=-1e10)
print(x_train.shape,x_val.shape,x_test.shape,"shapes ")
print("NaNs in train:", np.isnan(x_train).sum())
print("Infs in train:", np.isinf(x_train).sum())

print("NaNs in validation:", np.isnan(x_val).sum())
print("Infs in validation:", np.isinf(x_val).sum())

print("NaNs in test:", np.isnan(x_test).sum())
print("Infs in test:", np.isinf(x_test).sum())

print("Total NaNs:", np.isnan(x_train).sum() + np.isnan(x_val).sum() + np.isnan(x_test).sum())
print("Total Infs:", np.isinf(x_train).sum() + np.isinf(x_val).sum() + np.isinf(x_test).sum())



print(f'Training data shape: {x_train.shape}')
print(f'Validation data shape: {x_val.shape}')
print(f'Test data shape: {x_test.shape}')

# Model initialize ਕਰੋ
model = Time_Trans_VAE(
    seq_len=SEQ_LENGTH,        # ਤੁਹਾਡੇ input sequences ਦੀ ਲੰਬਾਈ (20)
    feat_dim=x_train.shape[-1], # ਤੁਹਾਡੇ features ਦੀ ਗਿਣਤੀ
    latent_dim=32,
    hidden_layer_sizes=[32, 64, 128],
    dilations=[1, 2],
    k_size=3,
    head_size=16,
    num_heads=2,
    dropout=0.1
)

# Model compile ਕਰੋ
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5))

# Callbacks define ਕਰੋ
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
]

# Training Loop
num_epochs = 1 # 

print("Starting training...")
history = model.fit(
    x_train, x_train,  # Input and target (autoencoder)
    validation_data=(x_val, x_val),
    epochs=num_epochs,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

print("Training completed!")

# Generate synthetic data
print("Generating synthetic data...")
z = np.random.normal(0, 1, (1000, 32))  # 100 samples, 32D latent
synthetic_data = model.decoder.predict(z, verbose=0)
print(f"Synthetic data shape: {synthetic_data.shape}")

# Save model
model.save('saved_models/time_transformer_model.h5')
print("Model saved successfully!")