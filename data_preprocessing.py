import numpy as np
import pandas as pd
import os
from tools import MinMaxScaler

class ClimateDataProcessor:
    """
    Data preprocessing class for Weather and GreenhouseClimate datasets
    """
    
    def __init__(self, seq_len=100, overlap=0.5):
        """
        Initialize the data processor
        
        Args:
            seq_len: Length of time series sequences
            overlap: Overlap ratio between consecutive sequences
        """
        self.seq_len = seq_len
        self.overlap = overlap
        self.scaler = MinMaxScaler()
        
        # Weather features (A)
        self.weather_features = [
            'AbsHumOut', 'Iglob', 'PARout', 'Pyrgeo', 'RadSum', 
            'Rain', 'Rhout', 'Tout', 'Winddir', 'Windsp'
        ]
        
        # GreenhouseClimate features (B) - selected subset
        self.greenhouse_features = [
            'AssimLight', 'BlackScr', 'CO2air', 'Cum_irr', 'EC_drain_PC', 
            'EnScr', 'HumDef', 'PipeGrow', 'PipeLow', 'Rhair', 'Tair', 
            'Tot_PAR', 'Tot_PAR_Lamps', 'VentLee', 'Ventwind', 'co2_dos', 
            'pH_drain_PC', 'water_sup'
        ]
    
    def load_weather_data(self, file_path):
        """
        Load and preprocess Weather dataset
        
        Args:
            file_path: Path to Weather.csv file
            
        Returns:
            numpy array of shape (N, seq_len, 10)
        """
        print("Loading Weather data...")
        df = pd.read_csv(file_path)
        
        # Remove time column and select weather features
        weather_data = df[self.weather_features].values
        
        # Convert to numeric and handle missing values
        weather_data = pd.DataFrame(weather_data)
        weather_data = weather_data.apply(pd.to_numeric, errors='coerce')
        weather_data = weather_data.fillna(method='ffill').fillna(method='bfill').values
        
        # Create sequences
        sequences = self._create_sequences(weather_data)
        print(f"Weather data shape: {sequences.shape}")
        
        return sequences
    
    def load_greenhouse_data(self, file_path):
        """
        Load and preprocess GreenhouseClimate dataset
        
        Args:
            file_path: Path to GreenhouseClimate.csv file
            
        Returns:
            numpy array of shape (N, seq_len, 18)
        """
        print("Loading GreenhouseClimate data...")
        df = pd.read_csv(file_path)
        
        # Remove time column and select greenhouse features
        greenhouse_data = df[self.greenhouse_features].values
        
        # Convert to numeric and handle missing values
        greenhouse_data = pd.DataFrame(greenhouse_data)
        greenhouse_data = greenhouse_data.apply(pd.to_numeric, errors='coerce')
        greenhouse_data = greenhouse_data.fillna(method='ffill').fillna(method='bfill').values
        
        # Create sequences
        sequences = self._create_sequences(greenhouse_data)
        print(f"GreenhouseClimate data shape: {sequences.shape}")
        
        return sequences
    
    def _create_sequences(self, data):
        """
        Create time series sequences from raw data
        
        Args:
            data: Raw time series data of shape (T, D)
            
        Returns:
            numpy array of shape (N, seq_len, D)
        """
        T, D = data.shape
        step_size = int(self.seq_len * (1 - self.overlap))
        
        sequences = []
        for i in range(0, T - self.seq_len + 1, step_size):
            sequences.append(data[i:i + self.seq_len])
        
        return np.array(sequences)
    
    def combine_datasets(self, weather_data, greenhouse_data):
        """
        Combine Weather and GreenhouseClimate datasets
        
        Args:
            weather_data: Weather sequences (N1, seq_len, 10)
            greenhouse_data: GreenhouseClimate sequences (N2, seq_len, 18)
            
        Returns:
            Combined dataset (N, seq_len, 28)
        """
        print("Combining Weather and GreenhouseClimate datasets...")
        
        # Find minimum number of samples
        min_samples = min(len(weather_data), len(greenhouse_data))
        
        # Truncate to same length
        weather_data = weather_data[:min_samples]
        greenhouse_data = greenhouse_data[:min_samples]
        
        # Combine along feature dimension
        combined_data = np.concatenate([weather_data, greenhouse_data], axis=-1)
        
        print(f"Combined data shape: {combined_data.shape}")
        return combined_data
    
    def preprocess_data(self, data, fit_scaler=True):
        """
        Preprocess data using MinMax scaling
        
        Args:
            data: Input data of shape (N, seq_len, D)
            fit_scaler: Whether to fit the scaler or use existing one
            
        Returns:
            Scaled data
        """
        print("Preprocessing data...")
        
        if fit_scaler:
            # Reshape for scaling: (N*seq_len, D)
            N, T, D = data.shape
            data_reshaped = data.reshape(-1, D)
            
            # Fit and transform
            scaled_data = self.scaler.fit_transform(data_reshaped)
            
            # Reshape back: (N, seq_len, D)
            scaled_data = scaled_data.reshape(N, T, D)
        else:
            # Use existing scaler
            N, T, D = data.shape
            data_reshaped = data.reshape(-1, D)
            scaled_data = self.scaler.transform(data_reshaped)
            scaled_data = scaled_data.reshape(N, T, D)
        
        return scaled_data
    
    def preprocess_combined_data(self, weather_data, greenhouse_data):
        """
        Preprocess both datasets separately and then combine
        
        Args:
            weather_data: Weather sequences (N1, seq_len, 10)
            greenhouse_data: GreenhouseClimate sequences (N2, seq_len, 18)
            
        Returns:
            Combined and scaled data (N, seq_len, 28)
        """
        print("Preprocessing combined data...")
        
        # Find minimum number of samples
        min_samples = min(len(weather_data), len(greenhouse_data))
        
        # Truncate to same length
        weather_data = weather_data[:min_samples]
        greenhouse_data = greenhouse_data[:min_samples]
        
        # Combine first, then scale
        combined_data = np.concatenate([weather_data, greenhouse_data], axis=-1)
        
        # Now scale the combined data
        scaled_data = self.preprocess_data(combined_data, fit_scaler=True)
        
        return scaled_data
    
    def save_processed_data(self, data, filename):
        """
        Save processed data to .npy file
        
        Args:
            data: Processed data
            filename: Output filename
        """
        output_path = os.path.join('datasets', filename)
        np.save(output_path, data)
        print(f"Saved processed data to {output_path}")
    
    def load_processed_data(self, filename):
        """
        Load processed data from .npy file
        
        Args:
            filename: Input filename
            
        Returns:
            Loaded data
        """
        file_path = os.path.join('datasets', filename)
        data = np.load(file_path)
        print(f"Loaded data from {file_path}, shape: {data.shape}")
        return data

def main():
    """
    Main function to preprocess both datasets
    """
    processor = ClimateDataProcessor(seq_len=100, overlap=0.5)
    
    # Load raw data
    weather_data = processor.load_weather_data('datasets/Weather.csv')
    greenhouse_data = processor.load_greenhouse_data('datasets/GreenhouseClimate.csv')
    
    # Save individual processed datasets
    processor.save_processed_data(weather_data, 'weather_processed.npy')
    processor.save_processed_data(greenhouse_data, 'greenhouse_processed.npy')
    
    # Combine and preprocess together
    combined_processed = processor.preprocess_combined_data(weather_data, greenhouse_data)
    processor.save_processed_data(combined_processed, 'climate_combined.npy')
    
    print("Data preprocessing completed!")
    print(f"Final combined dataset shape: {combined_processed.shape}")
    print(f"Features: {len(processor.weather_features)} Weather + {len(processor.greenhouse_features)} Greenhouse = {combined_processed.shape[-1]} total")

if __name__ == "__main__":
    main()
