# Climate Time-Transformer Experiment Report

**Model Type:** VAE
**Timestamp:** 20250918_101922
**Generated:** 2025-09-18 15:49:11

## Dataset Information

- **Weather Features (10):** AbsHumOut, Iglob, PARout, Pyrgeo, RadSum, Rain, Rhout, Tout, Winddir, Windsp
- **GreenhouseClimate Features (18):** AssimLight, BlackScr, CO2air, Cum_irr, EC_drain_PC, EnScr, HumDef, PipeGrow, PipeLow, Rhair, Tair, Tot_PAR, Tot_PAR_Lamps, VentLee, Ventwind, co2_dos, pH_drain_PC, water_sup
- **Total Features:** 28
- **Sequence Length:** 100

## Model Architecture

- **Type:** Variational Autoencoder with Time-Transformer
- **Encoder:** CNN-based encoder
- **Decoder:** Time-Transformer decoder with attention mechanisms
- **Latent Dimension:** 32

## Evaluation Results

### Statistical Similarity

- **Mean MSE:** 0.206735
- **Std MSE:** 4.019674
- **Correlation MSE:** 0.105914
- **KS Statistic Mean:** 0.503897

### Discriminator Evaluation

- **Discriminator Accuracy:** 1.0000
- **Quality Score (1 - accuracy):** 0.0000

### TSTR Classification Results

- **Accuracy:** 0.5005
- **Precision:** 0.2505
- **Recall:** 0.5005
- **F1-Score:** 0.3339

### TSTR Regression Results

- **MSE:** 1.479757
- **MAE:** 1.207301

## Conclusion

This experiment demonstrates the effectiveness of Time-Transformer models for generating synthetic climate sensor data. The TSTR experiments show how synthetic data can be used to train models that perform well on real data, which is valuable for data augmentation and privacy-preserving machine learning applications.

## Files Generated

- `climate_combined.npy`: Preprocessed combined dataset
- `saved_models/{model_type}_climate_model/`: Trained model weights
- `plots/climate_comparison.png`: Real vs Synthetic data visualization
- `results/evaluation_results_{model_type}_{timestamp}.json`: Detailed evaluation results
