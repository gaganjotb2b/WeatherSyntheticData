import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# -----------------------------
# 1. Load datasets
# -----------------------------
weather_df = pd.read_csv(r'I:\code\deepLearning\Time-Transformer\datasets\Weather.csv')
greenhouse_df = pd.read_csv(r'I:\code\deepLearning\Time-Transformer\datasets\GreenhouseClimate.csv', low_memory=False)

greenhouse_features = [
    'AssimLight', 'BlackScr', 'CO2air', 'Cum_irr', 'EC_drain_PC', 'EnScr', 'HumDef',
    'PipeGrow', 'PipeLow', 'Rhair', 'Tair', 'Tot_PAR', 'Tot_PAR_Lamps',
    'VentLee', 'Ventwind', 'co2_dos', 'pH_drain_PC', 'water_sup'
]
weather_features = [
    'AbsHumOut', 'Iglob', 'PARout', 'Pyrgeo', 'RadSum', 'Rain',
    'Rhout', 'Tout', 'Winddir', 'Windsp'
]

# Subset features
weather_data = weather_df[weather_features]
greenhouse_data = greenhouse_df[greenhouse_features]

# Combine into one dataframe
combined_data = pd.concat([weather_data, greenhouse_data], axis=1)

# -----------------------------
# 2. Handle NaN values
# -----------------------------
# Drop rows with NaNs
combined_data = combined_data.dropna(axis=0).reset_index(drop=True)

# Scale values between 0 and 1
scaler = MinMaxScaler()
combined_data_scaled = pd.DataFrame(
    scaler.fit_transform(combined_data),
    columns=combined_data.columns
)

# -----------------------------
# 3. Load synthetic data
# -----------------------------
synthetic_data = pd.read_csv(r"I:\code\deepLearning\Time-Transformer\synthetic_data.csv")

# Ensure same row count between real & synthetic
min_rows = min(len(combined_data_scaled), len(synthetic_data))
combined_data_scaled = combined_data_scaled.iloc[:min_rows].reset_index(drop=True)
synthetic_data = synthetic_data.iloc[:min_rows].reset_index(drop=True)

# -----------------------------
# 4. Statistics comparison
# -----------------------------
print("Mean comparison:\n", combined_data_scaled.mean(), "\n", synthetic_data.mean())
print("\nStd deviation comparison:\n", combined_data_scaled.std(), "\n", synthetic_data.std())
print("\nCorrelation comparison:\n", combined_data_scaled.corr(), "\n", synthetic_data.corr())

# -----------------------------
# 5. t-SNE embedding visualization
# -----------------------------
if synthetic_data.shape[1] == combined_data_scaled.shape[1]:
    synthetic_data.columns = combined_data_scaled.columns
else:
    raise ValueError(f"Column mismatch: real={combined_data_scaled.shape[1]}, synthetic={synthetic_data.shape[1]}")


print("t-sne data columns",combined_data_scaled.columns, synthetic_data.columns)

print("t-sne data correlation",combined_data_scaled.corr(), synthetic_data.corr() )
print("t-sne data std", combined_data_scaled.std(), synthetic_data.std(), )
print("t-sne data max",combined_data_scaled.max(), synthetic_data.max(), )
print("t-sne data min",combined_data_scaled.min(), synthetic_data.min(), )

combined_concat = pd.concat([combined_data_scaled, synthetic_data], ignore_index=True)
combined_concat = combined_concat.dropna(axis=0).reset_index(drop=True)


tsne = TSNE(n_components=2, random_state=42, perplexity=5)
tsne_results = tsne.fit_transform(combined_concat)

plt.figure(figsize=(10, 6))
plt.scatter(tsne_results[:len(combined_data_scaled), 0], tsne_results[:len(combined_data_scaled), 1], label='Real Data', alpha=0.7)
plt.scatter(tsne_results[len(combined_data_scaled):, 0], tsne_results[len(combined_data_scaled):, 1], label='Synthetic Data', alpha=0.7)
plt.title('t-SNE Embeddings of Real vs Synthetic Data')
plt.legend()
plt.show()

# -----------------------------
# 6. Dynamic Time Warping (DTW)
# -----------------------------
# def dtw_distance(s1, s2):
#     n, m = len(s1), len(s2)
#     dtw_matrix = np.full((n+1, m+1), np.inf)
#     dtw_matrix[0, 0] = 0
#     for i in range(1, n+1):
#         for j in range(1, m+1):
#             cost = abs(s1[i-1] - s2[j-1])
#             dtw_matrix[i, j] = cost + min(
#                 dtw_matrix[i-1, j],    # insertion
#                 dtw_matrix[i, j-1],    # deletion
#                 dtw_matrix[i-1, j-1]   # match
#             )
#     return dtw_matrix[n, m]

# dtw_scores = {}
# for col in combined_data_scaled.columns:
#     dtw_scores[col] = dtw_distance(combined_data_scaled[col].values, synthetic_data[col].values)

# print("\nDTW Scores per feature:")
# for feature, score in dtw_scores.items():
#     print(f"{feature}: {score}")

# mean_dtw_score = np.mean(list(dtw_scores.values()))
# print(f"\nMean DTW score: {mean_dtw_score}")

# -----------------------------
# 7. Visualization: Real vs Synthetic
# -----------------------------
plt.figure(figsize=(14, 6))
for col in combined_data_scaled.columns:
    plt.plot(combined_data_scaled[col], label=f'Real {col}', linestyle='-')
    plt.plot(synthetic_data[col], label=f'Synthetic {col}', linestyle='--')
plt.title('Line plots of Real vs Synthetic Data')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')  # prevent overlap
plt.tight_layout()
plt.show()


# -----------------------------
# Plot Real Data (all features)
# -----------------------------

plt.figure(figsize=(14, 6))
for col in combined_data_scaled.columns:
    plt.plot(combined_data_scaled[col].values, label=col)
plt.title("Real Data (All Features)")
plt.xlabel("Time index")
plt.ylabel("Scaled value")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()


# -----------------------------
# Plot Synthetic Data (all features)
# -----------------------------
plt.figure(figsize=(14, 6))
for col in synthetic_data.columns:
    plt.plot(synthetic_data[col].values, label=col)
plt.title("Synthetic Data (All Features)")
plt.xlabel("Time index")
plt.ylabel("Scaled value")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()
