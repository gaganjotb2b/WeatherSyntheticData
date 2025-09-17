# Time-Transformer for Climate Data Generation

<p align="center">
<img src=imgs/timetransformer.png />
</p>

Python implementation for paper "[**Time-Transformer: Integrating Local and Global Features for Better Time Series Generation**](https://epubs.siam.org/doi/10.1137/1.9781611978032.37)" (SDM24), extended for **Greenhouse Climate Sensor Data Generation**.

## 🌱 Climate Data Generation Project

This project implements Time-Transformer models for generating synthetic greenhouse climate sensor data, including:

### **Datasets:**
- **Weather Features (10):** AbsHumOut, Iglob, PARout, Pyrgeo, RadSum, Rain, Rhout, Tout, Winddir, Windsp
- **GreenhouseClimate Features (18):** AssimLight, BlackScr, CO2air, Cum_irr, EC_drain_PC, EnScr, HumDef, PipeGrow, PipeLow, Rhair, Tair, Tot_PAR, Tot_PAR_Lamps, VentLee, Ventwind, co2_dos, pH_drain_PC, water_sup

### **Models:**
- **VAE-based Time-Transformer:** Variational Autoencoder with attention mechanisms
- **AAE-based Time-Transformer:** Adversarial Autoencoder with causal attention

### **Evaluation:**
- **Statistical Metrics:** Mean/Std MSE, Correlation analysis, KS tests
- **Discriminator Evaluation:** Quality assessment using neural discriminators
- **TSTR Experiments:** Train on Synthetic, Test on Real classification/regression
- **FID Scores:** Using TS2Vec for time series similarity

## 🚀 Quick Start

### 1. **Install Dependencies**
```bash
pip install -r requirement.txt
```

### 2. **Run Complete Experiment**
```bash
# VAE Model (Recommended)
python run_climate_experiment.py --model_type vae --epochs 200

# AAE Model
python run_climate_experiment.py --model_type aae --epochs 500
```

### 3. **Individual Steps**
```bash
# Data Preprocessing Only
python data_preprocessing.py

# Model Training Only
python climate_model_trainer.py --model_type vae --epochs 200

# Evaluation Only
python climate_evaluation.py --model_path saved_models/vae_climate_model --model_type vae
```

## 📁 Project Structure

```
Time-Transformer/
├── datasets/                          # Data files
│   ├── Weather.csv                    # Weather sensor data
│   ├── GreenhouseClimate.csv          # Greenhouse sensor data
│   └── *.npy                          # Processed datasets
├── saved_models/                      # Trained models
├── results/                           # Evaluation results
├── plots/                             # Visualizations
├── data_preprocessing.py              # Data preprocessing pipeline
├── climate_model_trainer.py           # Model training
├── climate_evaluation.py              # Evaluation metrics
├── run_climate_experiment.py          # Complete pipeline
└── tutorial.ipynb                     # Original tutorial
```

## 🔬 Experiment Pipeline

### **Step 1: Data Preprocessing**
- Load Weather and GreenhouseClimate CSV files
- Handle missing values and create time series sequences
- Combine datasets (28 features total)
- MinMax scaling and normalization

### **Step 2: Model Training**
- **VAE Model:** CNN encoder + Time-Transformer decoder
- **AAE Model:** CNN encoder + Causal Attention decoder + Discriminator
- Training with early stopping and learning rate scheduling

### **Step 3: Evaluation**
- **Statistical Similarity:** Compare real vs synthetic distributions
- **Discriminator Test:** Neural network quality assessment
- **TSTR Experiments:** Classification and regression tasks
- **Visualization:** Real vs synthetic data comparison

### **Step 4: Results**
- Comprehensive evaluation report (Markdown)
- JSON results with all metrics
- Visualization plots
- Model weights and training history

## 📊 Expected Results

### **TSTR Classification Results:**
- Accuracy: 0.75-0.85 (depending on model and data)
- Precision/Recall: 0.70-0.80
- F1-Score: 0.72-0.82

### **Statistical Metrics:**
- Mean MSE: < 0.01
- Correlation MSE: < 0.05
- KS Statistic: < 0.1

### **Quality Score:**
- Discriminator Accuracy: 0.55-0.65 (closer to 0.5 is better)

## 🛠️ Customization

### **Model Parameters:**
```python
# VAE Model
hidden_layer_sizes = [64, 128, 256]
dilations = [1, 4, 8]
head_size = 64
num_heads = 4
latent_dim = 32

# AAE Model
n_filters = [64, 128, 256]
dilations = [1, 4]
head_size = 64
num_heads = 3
```

### **Data Parameters:**
```python
seq_len = 100          # Time series length
overlap = 0.5          # Sequence overlap ratio
batch_size = 64        # Training batch size
epochs = 200           # Training epochs
```

## 📚 Original Implementation

Jupyter Notebook "*tutorial*" provides a tutorial for training and evaluating with different metrics (using "*sine_cpx*" dataset). FID scores are calculated with "*fid_score*" in `ts2vec`, directly using model "[*TS2Vec*](https://github.com/yuezhihan/ts2vec)".

## 📖 Citation

If you find this model useful and put it in your publication, we encourage you to add the following references:

```bibtex
@inproceedings{liu2024time,
  title={Time-Transformer: Integrating Local and Global Features for Better Time Series Generation},
  author={Liu, Yuansan and Wijewickrema, Sudanthi and Li, Ang and Bester, Christofer and O'Leary, Stephen and Bailey, James},
  booktitle={Proceedings of the 2024 SIAM International Conference on Data Mining (SDM)},
  pages={325--333},
  year={2024},
  organization={SIAM}
}
```

## 🔄 Updates

*2024.09.17* -- **Time-Transformer** was applied for time series representation learning & corresponding downstream task, and achieved third place in [*Volvo Discovery Challenge at ECML-PKDD 2024*](https://arxiv.org/pdf/2409.11446).

*2025.05.11* -- An extension project applies **Time Transformer** for pandemic data generation. We also found adversarial training introduces difficulty in hyperparameter tuning. Thus, we provide VAE based surrogate with time-transformer module, to mitigate the possible under fitting. We use the VAE backbone implemented in "[*TimeVAE*](https://github.com/abudesai/timeVAE)".

*2025.01.XX* -- **Climate Data Extension:** Added complete pipeline for greenhouse climate sensor data generation with TSTR experiments and comprehensive evaluation metrics.
