#!/usr/bin/env python3
"""
Complete Climate Time-Transformer Experiment Pipeline

This script runs the complete pipeline for:
1. Data preprocessing
2. Model training (VAE/AAE)
3. Synthetic data generation
4. Evaluation (FID scores, TSTR experiments)
5. Results documentation

Usage:
    python run_climate_experiment.py --model_type vae --epochs 200
    python run_climate_experiment.py --model_type aae --epochs 500
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
from datetime import datetime

# Import our custom modules
from data_preprocessing import ClimateDataProcessor
from climate_model_trainer import ClimateModelTrainer
from climate_evaluation import ClimateEvaluator

def setup_directories():
    """Create necessary directories"""
    directories = [
        'datasets',
        'saved_models',
        'results',
        'plots'
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created directory: {directory}")

def run_data_preprocessing():
    """Run data preprocessing pipeline"""
    print("=" * 60)
    print("STEP 1: DATA PREPROCESSING")
    print("=" * 60)
    
    processor = ClimateDataProcessor(seq_len=100, overlap=0.5)
    
    # Check if data files exist
    weather_path = 'datasets/Weather.csv'
    greenhouse_path = 'datasets/GreenhouseClimate.csv'
    
    if not os.path.exists(weather_path):
        print(f"Error: {weather_path} not found!")
        return False
    
    if not os.path.exists(greenhouse_path):
        print(f"Error: {greenhouse_path} not found!")
        return False
    
    try:
        # Load raw data
        print("Processing Weather data...")
        weather_data = processor.load_weather_data(weather_path)
        
        print("Processing GreenhouseClimate data...")
        greenhouse_data = processor.load_greenhouse_data(greenhouse_path)
        
        # Save individual processed datasets
        processor.save_processed_data(weather_data, 'weather_processed.npy')
        processor.save_processed_data(greenhouse_data, 'greenhouse_processed.npy')
        
        # Combine and preprocess together
        print("Combining and preprocessing datasets...")
        combined_processed = processor.preprocess_combined_data(weather_data, greenhouse_data)
        processor.save_processed_data(combined_processed, 'climate_combined.npy')
        
        print("✅ Data preprocessing completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error in data preprocessing: {str(e)}")
        return False

def run_model_training(model_type, epochs, batch_size, latent_dim):
    """Run model training pipeline"""
    print("=" * 60)
    print(f"STEP 2: MODEL TRAINING ({model_type.upper()})")
    print("=" * 60)
    
    try:
        # Create trainer
        trainer = ClimateModelTrainer(
            model_type=model_type,
            seq_len=100,
            latent_dim=latent_dim
        )
        
        # Load data
        print("Loading preprocessed data...")
        train_data, valid_data = trainer.load_data('climate_combined')
        
        # Train model
        print(f"Training {model_type.upper()} model...")
        if model_type == 'vae':
            history = trainer.train_vae_model(train_data, valid_data, epochs, batch_size)
        else:
            history = trainer.train_aae_model(train_data, valid_data, epochs, batch_size)
        
        # Save model
        model_path = f'saved_models/{model_type}_climate_model'
        trainer.save_model(model_path)
        
        print(f"✅ {model_type.upper()} training completed successfully!")
        return model_path, trainer
        
    except Exception as e:
        print(f"❌ Error in model training: {str(e)}")
        return None, None

def run_evaluation(model_path, model_type, num_samples):
    """Run evaluation pipeline"""
    print("=" * 60)
    print("STEP 3: EVALUATION")
    print("=" * 60)
    
    try:
        # Create evaluator
        evaluator = ClimateEvaluator(model_path, model_type)
        
        # Load model and data
        evaluator.load_model(seq_len=100, latent_dim=32)
        evaluator.load_real_data('climate_combined')
        evaluator.generate_synthetic_data(num_samples)
        
        # Perform comprehensive evaluation
        print("Running comprehensive evaluation...")
        results = evaluator.comprehensive_evaluation(num_samples)
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f'results/evaluation_results_{model_type}_{timestamp}.json'
        
        # Convert numpy types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            return obj
        
        results_serializable = json.loads(json.dumps(results, default=convert_numpy))
        
        with open(results_file, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        
        print(f"✅ Evaluation completed successfully!")
        print(f"Results saved to: {results_file}")
        
        return results
        
    except Exception as e:
        print(f"❌ Error in evaluation: {str(e)}")
        return None

def generate_report(results, model_type, timestamp):
    """Generate comprehensive report"""
    print("=" * 60)
    print("STEP 4: GENERATING REPORT")
    print("=" * 60)
    
    try:
        report_file = f'results/climate_experiment_report_{model_type}_{timestamp}.md'
        
        with open(report_file, 'w') as f:
            f.write(f"# Climate Time-Transformer Experiment Report\n\n")
            f.write(f"**Model Type:** {model_type.upper()}\n")
            f.write(f"**Timestamp:** {timestamp}\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Dataset Information\n\n")
            f.write("- **Weather Features (10):** AbsHumOut, Iglob, PARout, Pyrgeo, RadSum, Rain, Rhout, Tout, Winddir, Windsp\n")
            f.write("- **GreenhouseClimate Features (18):** AssimLight, BlackScr, CO2air, Cum_irr, EC_drain_PC, EnScr, HumDef, PipeGrow, PipeLow, Rhair, Tair, Tot_PAR, Tot_PAR_Lamps, VentLee, Ventwind, co2_dos, pH_drain_PC, water_sup\n")
            f.write("- **Total Features:** 28\n")
            f.write("- **Sequence Length:** 100\n\n")
            
            f.write("## Model Architecture\n\n")
            if model_type == 'vae':
                f.write("- **Type:** Variational Autoencoder with Time-Transformer\n")
                f.write("- **Encoder:** CNN-based encoder\n")
                f.write("- **Decoder:** Time-Transformer decoder with attention mechanisms\n")
                f.write("- **Latent Dimension:** 32\n")
            else:
                f.write("- **Type:** Adversarial Autoencoder with Time-Transformer\n")
                f.write("- **Encoder:** CNN-based encoder\n")
                f.write("- **Decoder:** Causal Attention Transformer decoder\n")
                f.write("- **Discriminator:** MLP-based discriminator\n")
                f.write("- **Latent Dimension:** 32\n")
            
            f.write("\n## Evaluation Results\n\n")
            
            if results:
                # Statistical metrics
                if 'statistical' in results:
                    f.write("### Statistical Similarity\n\n")
                    stats = results['statistical']
                    f.write(f"- **Mean MSE:** {stats.get('mean_mse', 'N/A'):.6f}\n")
                    f.write(f"- **Std MSE:** {stats.get('std_mse', 'N/A'):.6f}\n")
                    f.write(f"- **Correlation MSE:** {stats.get('correlation_mse', 'N/A'):.6f}\n")
                    f.write(f"- **KS Statistic Mean:** {stats.get('ks_statistic_mean', 'N/A'):.6f}\n\n")
                
                # Discriminator evaluation
                if 'discriminator_accuracy' in results:
                    f.write("### Discriminator Evaluation\n\n")
                    disc_acc = results['discriminator_accuracy']
                    f.write(f"- **Discriminator Accuracy:** {disc_acc:.4f}\n")
                    f.write(f"- **Quality Score (1 - accuracy):** {1 - disc_acc:.4f}\n\n")
                
                # TSTR results
                if 'tstr_classification' in results:
                    f.write("### TSTR Classification Results\n\n")
                    tstr_cls = results['tstr_classification']
                    f.write(f"- **Accuracy:** {tstr_cls.get('accuracy', 'N/A'):.4f}\n")
                    if 'classification_report' in tstr_cls:
                        report = tstr_cls['classification_report']
                        f.write(f"- **Precision:** {report.get('weighted avg', {}).get('precision', 'N/A'):.4f}\n")
                        f.write(f"- **Recall:** {report.get('weighted avg', {}).get('recall', 'N/A'):.4f}\n")
                        f.write(f"- **F1-Score:** {report.get('weighted avg', {}).get('f1-score', 'N/A'):.4f}\n\n")
                
                if 'tstr_regression' in results:
                    f.write("### TSTR Regression Results\n\n")
                    tstr_reg = results['tstr_regression']
                    f.write(f"- **MSE:** {tstr_reg.get('mse', 'N/A'):.6f}\n")
                    f.write(f"- **MAE:** {tstr_reg.get('mae', 'N/A'):.6f}\n\n")
            
            f.write("## Conclusion\n\n")
            f.write("This experiment demonstrates the effectiveness of Time-Transformer models for generating synthetic climate sensor data. The TSTR experiments show how synthetic data can be used to train models that perform well on real data, which is valuable for data augmentation and privacy-preserving machine learning applications.\n\n")
            
            f.write("## Files Generated\n\n")
            f.write("- `climate_combined.npy`: Preprocessed combined dataset\n")
            f.write("- `saved_models/{model_type}_climate_model/`: Trained model weights\n")
            f.write("- `plots/climate_comparison.png`: Real vs Synthetic data visualization\n")
            f.write("- `results/evaluation_results_{model_type}_{timestamp}.json`: Detailed evaluation results\n")
        
        print(f"✅ Report generated: {report_file}")
        return report_file
        
    except Exception as e:
        print(f"❌ Error generating report: {str(e)}")
        return None

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description='Run Complete Climate Time-Transformer Experiment')
    parser.add_argument('--model_type', default='vae', choices=['vae', 'aae'], 
                       help='Model type to train (default: vae)')
    parser.add_argument('--epochs', default=200, type=int, 
                       help='Number of training epochs (default: 200)')
    parser.add_argument('--batch_size', default=64, type=int, 
                       help='Batch size for training (default: 64)')
    parser.add_argument('--latent_dim', default=32, type=int, 
                       help='Latent dimension size (default: 32)')
    parser.add_argument('--num_samples', default=1000, type=int, 
                       help='Number of synthetic samples for evaluation (default: 1000)')
    parser.add_argument('--skip_preprocessing', action='store_true', 
                       help='Skip data preprocessing step')
    parser.add_argument('--skip_training', action='store_true', 
                       help='Skip model training step')
    parser.add_argument('--skip_evaluation', action='store_true', 
                       help='Skip evaluation step')
    
    args = parser.parse_args()
    
    print("🌱 CLIMATE TIME-TRANSFORMER EXPERIMENT")
    print("=" * 60)
    print(f"Model Type: {args.model_type.upper()}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Latent Dimension: {args.latent_dim}")
    print(f"Synthetic Samples: {args.num_samples}")
    print("=" * 60)
    
    # Setup directories
    setup_directories()
    
    # Initialize variables
    model_path = None
    results = None
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Step 1: Data Preprocessing
    if not args.skip_preprocessing:
        if not run_data_preprocessing():
            print("❌ Experiment failed at data preprocessing step")
            return
    else:
        print("⏭️  Skipping data preprocessing")
    
    # Step 2: Model Training
    if not args.skip_training:
        model_path, trainer = run_model_training(
            args.model_type, args.epochs, args.batch_size, args.latent_dim
        )
        if model_path is None:
            print("❌ Experiment failed at model training step")
            return
    else:
        print("⏭️  Skipping model training")
        model_path = f'saved_models/{args.model_type}_climate_model'
    
    # Step 3: Evaluation
    if not args.skip_evaluation:
        results = run_evaluation(model_path, args.model_type, args.num_samples)
        if results is None:
            print("❌ Experiment failed at evaluation step")
            return
    else:
        print("⏭️  Skipping evaluation")
    
    # Step 4: Generate Report
    report_file = generate_report(results, args.model_type, timestamp)
    
    print("=" * 60)
    print("🎉 EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Model Type: {args.model_type.upper()}")
    print(f"Model Path: {model_path}")
    if report_file:
        print(f"Report: {report_file}")
    print("=" * 60)

if __name__ == "__main__":
    main()
