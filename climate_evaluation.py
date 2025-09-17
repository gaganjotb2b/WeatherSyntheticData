import numpy as np
import pandas as pd
import tensorflow as tf
import os
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

# Import from existing modules
from evaluation_model import disc_eva, fore_eva
from data_preprocessing import ClimateDataProcessor
from climate_model_trainer import ClimateModelTrainer
from time_trans_vae import Time_Trans_VAE

class ClimateEvaluator:
    """
    Evaluation class for Climate Time-Transformer models
    """
    
    def __init__(self, model_path, model_type='vae'):
        """
        Initialize the evaluator
        
        Args:
            model_path: Path to trained model
            model_type: 'vae' or 'aae'
        """
        self.model_path = model_path
        self.model_type = model_type
        self.model = None
        self.real_data = None
        self.synthetic_data = None
        
    def load_model(self, seq_len=100, latent_dim=32):
        """
        Load trained model
        
        Args:
            seq_len: Sequence length
            latent_dim: Latent dimension
        """
        trainer = ClimateModelTrainer(
            model_type=self.model_type,
            seq_len=seq_len,
            latent_dim=latent_dim
        )
        
        # First create the model with same parameters
        if self.model_type == 'vae':
            # Create VAE model with same parameters as training
            hidden_layer_sizes = [32, 64, 128]
            dilations = [1, 2]
            k_size = 3
            head_size = 16
            num_heads = 2
            dropout = 0.1
            
            trainer.model = Time_Trans_VAE(
                seq_len=seq_len,
                feat_dim=28,  # 28 features total
                latent_dim=latent_dim,
                hidden_layer_sizes=hidden_layer_sizes,
                dilations=dilations,
                k_size=k_size,
                head_size=head_size,
                num_heads=num_heads,
                dropout=dropout
            )
        
        # Now load the weights
        trainer.load_model(self.model_path)
        self.model = trainer.model
        print(f"Model loaded from {self.model_path}")
    
    def load_real_data(self, dataset_name='climate_combined'):
        """
        Load real climate data
        
        Args:
            dataset_name: Name of the dataset
        """
        processor = ClimateDataProcessor()
        self.real_data = processor.load_processed_data(f'{dataset_name}.npy')
        print(f"Real data loaded, shape: {self.real_data.shape}")
    
    def generate_synthetic_data(self, num_samples=None):
        """
        Generate synthetic climate data
        
        Args:
            num_samples: Number of samples to generate (default: same as real data)
        """
        if num_samples is None:
            num_samples = len(self.real_data)
        
        if self.model_type == 'vae':
            # Generate random latent vectors
            z = np.random.normal(0, 1, (num_samples, self.model.latent_dim))
            self.synthetic_data = self.model.decoder.predict(z, verbose=0)
        else:
            # For AAE model
            z = np.random.normal(0, 1, (num_samples, self.model.latent_dim))
            self.synthetic_data = self.model.decoder.predict(z, verbose=0)
        
        print(f"Synthetic data generated, shape: {self.synthetic_data.shape}")
    
    def calculate_statistical_metrics(self):
        """
        Calculate statistical similarity metrics between real and synthetic data
        
        Returns:
            Dictionary of statistical metrics
        """
        if self.real_data is None or self.synthetic_data is None:
            raise ValueError("Real and synthetic data must be loaded first")
        
        print("Calculating statistical metrics...")
        
        # Reshape data for statistical analysis
        real_flat = self.real_data.reshape(-1, self.real_data.shape[-1])
        synthetic_flat = self.synthetic_data.reshape(-1, self.synthetic_data.shape[-1])
        
        metrics = {}
        
        # Mean and std comparison
        real_mean = np.mean(real_flat, axis=0)
        synthetic_mean = np.mean(synthetic_flat, axis=0)
        real_std = np.std(real_flat, axis=0)
        synthetic_std = np.std(synthetic_flat, axis=0)
        
        metrics['mean_mse'] = np.mean((real_mean - synthetic_mean) ** 2)
        metrics['std_mse'] = np.mean((real_std - synthetic_std) ** 2)
        
        # Correlation analysis
        real_corr = np.corrcoef(real_flat.T)
        synthetic_corr = np.corrcoef(synthetic_flat.T)
        metrics['correlation_mse'] = np.mean((real_corr - synthetic_corr) ** 2)
        
        # Distribution similarity (KS test approximation)
        from scipy import stats
        ks_statistics = []
        for i in range(real_flat.shape[1]):
            ks_stat, _ = stats.ks_2samp(real_flat[:, i], synthetic_flat[:, i])
            ks_statistics.append(ks_stat)
        metrics['ks_statistic_mean'] = np.mean(ks_statistics)
        
        print("Statistical metrics calculated:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}")
        
        return metrics
    
    def discriminator_evaluation(self):
        """
        Evaluate synthetic data quality using discriminator
        
        Returns:
            Discriminator accuracy
        """
        if self.real_data is None or self.synthetic_data is None:
            raise ValueError("Real and synthetic data must be loaded first")
        
        print("Performing discriminator evaluation...")
        
        # Use smaller subset for faster evaluation
        n_samples = min(500, len(self.real_data), len(self.synthetic_data))
        real_subset = self.real_data[:n_samples]
        synthetic_subset = self.synthetic_data[:n_samples]
        
        # Prepare data
        real_labels = np.ones((n_samples, 1))
        synthetic_labels = np.zeros((n_samples, 1))
        
        X = np.concatenate([real_subset, synthetic_subset], axis=0)
        y = np.concatenate([real_labels, synthetic_labels], axis=0)
        
        # Shuffle data
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Create simpler discriminator model
        input_shape = (self.real_data.shape[1], self.real_data.shape[2])
        discriminator = disc_eva(input_shape, rnn_unit=[32, 16], dropout=0.3)
        
        # Compile and train with early stopping
        discriminator.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Train with early stopping
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy', 
            patience=5, 
            restore_best_weights=True
        )
        
        discriminator.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=30,
            batch_size=32,
            callbacks=[early_stopping],
            verbose=0
        )
        
        # Evaluate
        _, accuracy = discriminator.evaluate(X_test, y_test, verbose=0)
        
        print(f"Discriminator accuracy: {accuracy:.4f}")
        print(f"Quality score (1 - accuracy): {1 - accuracy:.4f}")
        
        # Additional quality assessment
        if accuracy > 0.8:
            print("⚠️  Warning: High discriminator accuracy indicates poor synthetic data quality")
        elif accuracy < 0.6:
            print("✅ Good: Low discriminator accuracy indicates high synthetic data quality")
        else:
            print("📊 Moderate: Discriminator accuracy suggests moderate synthetic data quality")
        
        return accuracy
    
    def tstr_experiment(self, task_type='classification', target_feature_idx=0):
        """
        Perform Train on Synthetic, Test on Real (TSTR) experiment
        
        Args:
            task_type: 'classification' or 'regression'
            target_feature_idx: Index of target feature for prediction
            
        Returns:
            TSTR results
        """
        if self.real_data is None or self.synthetic_data is None:
            raise ValueError("Real and synthetic data must be loaded first")
        
        print(f"Performing TSTR experiment for {task_type}...")
        
        # Prepare data
        real_X = self.real_data.reshape(len(self.real_data), -1)
        synthetic_X = self.synthetic_data.reshape(len(self.synthetic_data), -1)
        
        # Create target variable (example: predict temperature)
        real_y = self.real_data[:, -1, target_feature_idx]  # Last timestep of target feature
        synthetic_y = self.synthetic_data[:, -1, target_feature_idx]
        
        if task_type == 'classification':
            # Convert to binary classification (above/below median)
            threshold = np.median(real_y)
            real_y_binary = (real_y > threshold).astype(int)
            synthetic_y_binary = (synthetic_y > threshold).astype(int)
            
            # Train on synthetic data
            synthetic_model = RandomForestClassifier(n_estimators=100, random_state=42)
            synthetic_model.fit(synthetic_X, synthetic_y_binary)
            
            # Test on real data
            real_predictions = synthetic_model.predict(real_X)
            accuracy = accuracy_score(real_y_binary, real_predictions)
            
            print(f"TSTR Classification Accuracy: {accuracy:.4f}")
            
            # Classification report
            report = classification_report(real_y_binary, real_predictions, output_dict=True)
            print("Classification Report:")
            print(f"  Precision: {report['weighted avg']['precision']:.4f}")
            print(f"  Recall: {report['weighted avg']['recall']:.4f}")
            print(f"  F1-Score: {report['weighted avg']['f1-score']:.4f}")
            
            return {
                'accuracy': accuracy,
                'classification_report': report
            }
        
        elif task_type == 'regression':
            # Train on synthetic data using regression model
            from sklearn.ensemble import RandomForestRegressor
            synthetic_model = RandomForestRegressor(n_estimators=100, random_state=42)
            synthetic_model.fit(synthetic_X, synthetic_y)
            
            # Test on real data
            real_predictions = synthetic_model.predict(real_X)
            mse = np.mean((real_y - real_predictions) ** 2)
            mae = np.mean(np.abs(real_y - real_predictions))
            
            print(f"TSTR Regression MSE: {mse:.6f}")
            print(f"TSTR Regression MAE: {mae:.6f}")
            
            return {
                'mse': mse,
                'mae': mae
            }
    
    def visualize_comparison(self, num_samples=5, save_path=None):
        """
        Visualize comparison between real and synthetic data
        
        Args:
            num_samples: Number of samples to visualize
            save_path: Path to save the plot
        """
        if self.real_data is None or self.synthetic_data is None:
            raise ValueError("Real and synthetic data must be loaded first")
        
        print("Creating visualization...")
        
        fig, axes = plt.subplots(num_samples, 2, figsize=(15, 3*num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(num_samples):
            # Real data
            axes[i, 0].plot(self.real_data[i])
            axes[i, 0].set_title(f'Real Sample {i+1}')
            axes[i, 0].set_xlabel('Time')
            axes[i, 0].set_ylabel('Value')
            
            # Synthetic data
            axes[i, 1].plot(self.synthetic_data[i])
            axes[i, 1].set_title(f'Synthetic Sample {i+1}')
            axes[i, 1].set_xlabel('Time')
            axes[i, 1].set_ylabel('Value')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()
    
    def comprehensive_evaluation(self, num_synthetic_samples=None):
        """
        Perform comprehensive evaluation of synthetic data
        
        Args:
            num_synthetic_samples: Number of synthetic samples to generate
            
        Returns:
            Dictionary of all evaluation results
        """
        print("Starting comprehensive evaluation...")
        
        # Load model and data
        self.load_model()
        self.load_real_data()
        self.generate_synthetic_data(num_synthetic_samples)
        
        # Perform evaluations
        results = {}
        
        # Statistical metrics
        results['statistical'] = self.calculate_statistical_metrics()
        
        # Discriminator evaluation
        results['discriminator_accuracy'] = self.discriminator_evaluation()
        
        # TSTR experiments
        results['tstr_classification'] = self.tstr_experiment('classification')
        results['tstr_regression'] = self.tstr_experiment('regression')
        
        # Visualization
        self.visualize_comparison(save_path='climate_comparison.png')
        
        print("Comprehensive evaluation completed!")
        return results

def main():
    """
    Main evaluation function
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Climate Time-Transformer Model')
    parser.add_argument('--model_path', required=True, help='Path to trained model')
    parser.add_argument('--model_type', default='vae', choices=['vae', 'aae'], help='Model type')
    parser.add_argument('--num_samples', default=1000, type=int, help='Number of synthetic samples')
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = ClimateEvaluator(args.model_path, args.model_type)
    
    # Perform comprehensive evaluation
    results = evaluator.comprehensive_evaluation(args.num_samples)
    
    # Save results
    import json
    with open('evaluation_results.json', 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            return obj
        
        results_serializable = json.loads(json.dumps(results, default=convert_numpy))
        json.dump(results_serializable, f, indent=2)
    
    print("Evaluation results saved to evaluation_results.json")

if __name__ == "__main__":
    main()
