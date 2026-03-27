import pandas as pd
from sklearn.model_selection import train_test_split

print("Reading the original dataset (PS_20174392719_1491204439457_log.csv)...")
df = pd.read_csv('data/PS_20174392719_1491204439457_log.csv')

# --- THIS IS THE MODIFIED LINE ---
# Use a 1% sample (frac=0.01) for a much smaller, faster-processing dataset.
print("Taking a 1% random sample of the dataset...")
df_sample = df.sample(frac=0.05, random_state=42)

print("Splitting the 1% sample into training and testing sets (80/20 split)...")
train_df, test_df = train_test_split(df_sample, test_size=0.2, random_state=42, stratify=df_sample['isFraud'])

print("--- New File Sizes ---")
print(f"Original dataset rows: {len(df)}")
print(f"Sampled dataset rows:  {len(df_sample)}")
print(f"Training set rows:     {len(train_df)}")
print(f"Testing set rows:      {len(test_df)}")
print("------------------------")

print("Saving new 'fraudtrain.csv' and 'fraudtest.csv' files...")
train_df.to_csv('data/fraudtrain.csv', index=False)
test_df.to_csv('data/fraudtest.csv', index=False)

print("Data preparation complete. Your new, smaller files are ready.")