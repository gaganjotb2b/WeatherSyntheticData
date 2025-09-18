import numpy as np
import pandas as pd
from new.trainTest import synthetic_data


# synthetic_data shape: (samples, seq_len, features)
samples, seq_len, features = synthetic_data.shape

# Reshape 3D array ਨੂੰ 2D ਵਿੱਚ ਕਰਨਾ (har row ਇੱਕ time-step, har column feature)
synthetic_2d = synthetic_data.reshape(samples * seq_len, features)

# Column names ਬਣਾਓ
column_names = [f'feature_{i}' for i in range(features)]

# Pandas DataFrame ਤਿਆਰ ਕਰੋ
df = pd.DataFrame(synthetic_2d, columns=column_names)

# CSV ਵਿੱਚ save ਕਰੋ
df.to_csv('synthetic_data.csv', index=False)

print("Synthetic data saved successfully to synthetic_data.csv")
