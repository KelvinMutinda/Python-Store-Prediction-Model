import os
import matplotlib
import opendatasets as od
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

sns.set_style('darkgrid')
matplotlib.rcParams['font.size'] = 14
matplotlib.rcParams['figure.figsize'] = (10, 6)

# od.download('https://www.kaggle.com/datasets/pratyushakar/rossmann-store-sales')

os.listdir('rossmann-store-sales')

ross_df = pd.read_csv('./rossmann-store-sales/train.csv', dtype={'StateHoliday': str})
store_df = pd.read_csv('./rossmann-store-sales/store.csv')
test_df = pd.read_csv('./rossmann-store-sales/test.csv')

# Merging the 2 dataframes 
merged_df = ross_df.merge(store_df, how='left', on='Store')

# Data cleaning 
# Remove zero days sales 
merged_df = merged_df[merged_df.Open == 1].copy()


# 2. Check correlations 
merged_df.corr(numeric_only=True)['Sales'].sort_values(ascending=False)

# 3. Feature Engineering (Extract Day, Month, Year)
# THE CRITICAL FIX: Convert the Date column from text to datetime objects FIRST
merged_df['Date'] = pd.to_datetime(merged_df['Date'])

# Now you can extract the features
merged_df['Day'] = merged_df['Date'].dt.day
merged_df['Month'] = merged_df['Date'].dt.month
merged_df['Year'] = merged_df['Date'].dt.year

# Do the same for the test dataset (uncommented and fixed)
merged_test_df = test_df.merge(store_df, how='left', on='Store')
merged_test_df['Date'] = pd.to_datetime(merged_test_df['Date'])
merged_test_df['Day'] = merged_test_df['Date'].dt.day
merged_test_df['Month'] = merged_test_df['Date'].dt.month
merged_test_df['Year'] = merged_test_df['Date'].dt.year

"""
# 4. Visualize Sales by Year
plt.figure(figsize=(10, 6))
sns.barplot(data=merged_df, x='Year', y='Sales')
plt.xlabel('Year')
plt.ylabel('Sales Amount')
plt.show()

# 5. Visualize Sales by Month
plt.figure(figsize=(10, 6)) 
sns.barplot(data=merged_df, x='Month', y='Sales')
plt.xlabel('Month')
plt.ylabel('Sales Amount')
plt.show()

# 1. Plot Histogram
plt.figure(figsize=(10, 6)) 
# Note: plotting x and y on a histplot creates a 2D density plot. 
# If you just want Sales, remove y='Customers'.
sns.histplot(data=merged_df, x='Sales', y='Customers', bins=30, kde=True, color='blue')
plt.title('Distribution of Sales')
plt.xlabel('Sales Amount')
plt.ylabel('Customers')
plt.show()

"""

from sklearn.model_selection import train_test_split


from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# 1. Split the data
train_df, val_df = train_test_split(merged_df, test_size=0.2, random_state=42)

input_cols = ['Store','DayOfWeek','Promo','StateHoliday','Day','Month','StoreType','Year']
target_col = 'Sales'

# 2. Extract Inputs and Targets
train_inputs = train_df[input_cols].copy()
train_targets = train_df[target_col].copy()

val_inputs = val_df[input_cols].copy()
val_targets = val_df[target_col].copy()

# THE FIX: Use merged_test_df, and DO NOT extract test_targets (they don't exist!)
test_inputs = merged_test_df[input_cols].copy()

# 3. Identify Numeric and Categorical Columns
numeric_cols = train_inputs.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = train_inputs.select_dtypes(include=['object', 'category']).columns.tolist()

print("Numeric Columns:", numeric_cols)
print("Categorical Columns:", categorical_cols)

# 4. Imputation (Fixing the syntax errors)
# Impute numeric columns
num_imputer = SimpleImputer(strategy='mean').fit(train_inputs[numeric_cols])
train_inputs[numeric_cols] = num_imputer.transform(train_inputs[numeric_cols])
val_inputs[numeric_cols] = num_imputer.transform(val_inputs[numeric_cols])
test_inputs[numeric_cols] = num_imputer.transform(test_inputs[numeric_cols])

# Impute categorical columns (Fill missing text with the most frequent)
cat_imputer = SimpleImputer(strategy='most_frequent').fit(train_inputs[categorical_cols])
train_inputs[categorical_cols] = cat_imputer.transform(train_inputs[categorical_cols])
val_inputs[categorical_cols] = cat_imputer.transform(val_inputs[categorical_cols])
test_inputs[categorical_cols] = cat_imputer.transform(test_inputs[categorical_cols])

# 5. Scaling (Fixing the MinMaxScaler syntax)
scaler = MinMaxScaler().fit(train_inputs[numeric_cols])

train_inputs[numeric_cols] = scaler.transform(train_inputs[numeric_cols])
val_inputs[numeric_cols] = scaler.transform(val_inputs[numeric_cols])
test_inputs[numeric_cols] = scaler.transform(test_inputs[numeric_cols])

# 6. One Hot Encoding (Updated for modern Scikit-Learn)
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore').fit(train_inputs[categorical_cols])
encoded_cols = list(encoder.get_feature_names_out(categorical_cols))

train_inputs[encoded_cols] = encoder.transform(train_inputs[categorical_cols])
val_inputs[encoded_cols] = encoder.transform(val_inputs[categorical_cols])
test_inputs[encoded_cols] = encoder.transform(test_inputs[categorical_cols])

# 7. Extract out the final numeric data
X_train = train_inputs[numeric_cols + encoded_cols]
X_val = val_inputs[numeric_cols + encoded_cols]
X_test = test_inputs[numeric_cols + encoded_cols]

print("X_train shape:", X_train.shape)
print("X_val shape:", X_val.shape)
print("X_test shape:", X_test.shape)

#Metric and Model Evaluation 
def return_mean(inputs):
    return np.full(len(inputs),merged_df.Sales.mean())

# Let's define a model that always returns the mean value of sales as the prediction.
def return_mean(inputs):
    return np.full(len(inputs), merged_df.Sales.mean())

# Generate predictions
train_preds = return_mean(X_train)
train_preds

# Let's evaluate this using the RMSE score.
# Let's evaluate this using the RMSE score.
from sklearn.metrics import root_mean_squared_error

# Calculate RMSE for training data
train_rmse = root_mean_squared_error(train_targets, train_preds)
print(f"Train RMSE: {train_rmse}")

# Calculate RMSE for validation data
val_preds = return_mean(X_val)
val_rmse = root_mean_squared_error(val_targets, val_preds)
print(f"Validation RMSE: {val_rmse}")