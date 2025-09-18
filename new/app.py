import pandas as pd
weather_df=pd.read_csv(r'I:\code\deepLearning\Time-Transformer\datasets\Weather.csv');
greenhouse_df=pd.read_csv(r'I:\code\deepLearning\Time-Transformer\datasets\GreenhouseClimate.csv',low_memory=False);
greenhouse_features = ['AssimLight', 'BlackScr', 'CO2air', 'Cum_irr', 'EC_drain_PC', 'EnScr', 'HumDef', 'PipeGrow', 'PipeLow', 'Rhair', 'Tair', 'Tot_PAR', 'Tot_PAR_Lamps', 'VentLee', 'Ventwind', 'co2_dos', 'pH_drain_PC', 'water_sup']
weather_features= ['AbsHumOut', 'Iglob', 'PARout', 'Pyrgeo', 'RadSum', 'Rain', 'Rhout', 'Tout', 'Winddir', 'Windsp']
weather_data = weather_df[weather_features]
greenhouse_data = greenhouse_df[greenhouse_features]

combined_data = pd.concat([weather_data, greenhouse_data], axis=1)
print(combined_data.columns)


from sklearn.preprocessing import MinMaxScaler

missing_count = combined_data.isnull().sum().sum()
print(f"Missing values count: {missing_count}")


combined_data_filled = combined_data.dropna(axis=0)

scaler = MinMaxScaler()
combined_data_scaled = pd.DataFrame(scaler.fit_transform(combined_data_filled), columns=combined_data.columns)


import matplotlib.pyplot as plt

# Example: First 100 rows da line graph banau
plt.figure(figsize=(14,8))
for col in combined_data_scaled.columns:
    plt.plot(combined_data_scaled[col][:100], label=col)
plt.title('scalled Sensor Data (First 100 Rows)')
plt.xlabel('Time Index')
plt.ylabel('Sensor Value')
plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.05))
plt.show()


