import pandas as pd
import numpy as np
import xgboost as xgb
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load your dataset
print("Loading crime data...")
df = pd.read_csv('crime_data.csv')

print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())
print(f"\nDataset info:")
print(df.info())
print(f"\nMissing values:")
print(df.isnull().sum())

# Handle missing values
df.fillna(method='ffill', inplace=True)

# Fix data types - convert numeric columns
print("\n🔧 Fixing data types...")

# Convert Previous_Breakins: 'No' -> 0, 'Yes' -> 1, or keep as number
if df['Previous_Breakins'].dtype == 'object':
    df['Previous_Breakins'] = df['Previous_Breakins'].replace({'No': 0, 'Yes': 1})
    df['Previous_Breakins'] = pd.to_numeric(df['Previous_Breakins'], errors='coerce').fillna(0).astype(int)
else:
    df['Previous_Breakins'] = pd.to_numeric(df['Previous_Breakins'], errors='coerce').fillna(0).astype(int)

# Convert Residents_Present to 0/1 if it's Yes/No
if df['Residents_Present'].dtype == 'object':
    df['Residents_Present'] = df['Residents_Present'].map({'Yes': 1, 'No': 0, 'yes': 1, 'no': 0})
    df['Residents_Present'] = df['Residents_Present'].fillna(0).astype(str)  # Convert back to string for encoding

# Ensure all numerical columns are numeric
numerical_cols = ['Distance_to_Police_km', 'Suspected_Number_of_Intruders', 'Estimated_Loss_Rs']
for col in numerical_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

print("✓ Data types fixed")

# Feature Engineering: Create a 'Crime_Pattern_ID' based on similarities
def create_crime_pattern(row):
    """Create a pattern signature based on key crime characteristics"""
    pattern = (
        f"{row['Entry_Method']}_{row['Weapon_Used']}_"
        f"{row['Property_Stolen']}_{row['House_Type']}_"
        f"{row['Day_Type']}"
    )
    return pattern

df['Crime_Pattern'] = df.apply(create_crime_pattern, axis=1)

# Encode the pattern as target variable
le_pattern = LabelEncoder()
df['Pattern_ID'] = le_pattern.fit_transform(df['Crime_Pattern'])

print(f"\nNumber of unique crime patterns detected: {df['Pattern_ID'].nunique()}")
print(f"\nPattern distribution:")
print(df['Pattern_ID'].value_counts().head(10))

# SOLUTION: Filter out rare patterns (with less than 2 occurrences)
pattern_counts = df['Pattern_ID'].value_counts()
valid_patterns = pattern_counts[pattern_counts >= 2].index
df_filtered = df[df['Pattern_ID'].isin(valid_patterns)].copy()

print(f"\n🔧 Filtering rare patterns...")
print(f"   Original samples: {len(df)}")
print(f"   Removed patterns with < 2 samples: {len(df) - len(df_filtered)} rows")
print(f"   Remaining samples: {len(df_filtered)}")
print(f"   Remaining patterns: {df_filtered['Pattern_ID'].nunique()}")

# If filtering removed everything, fall back to using all data
if len(df_filtered) == 0:
    print("\n⚠️  All patterns are rare (< 2 occurrences). Disabling rare-pattern filter and using all data.")
    df_filtered = df.copy()

# Re-encode Pattern_ID after filtering
le_pattern_filtered = LabelEncoder()
df_filtered['Pattern_ID'] = le_pattern_filtered.fit_transform(df_filtered['Crime_Pattern'])

# Prepare features for the model
numerical_features = [
    'Distance_to_Police_km', 
    'Previous_Breakins', 
    'Suspected_Number_of_Intruders',
    'Estimated_Loss_Rs'
]

categorical_features = [
    'District', 'Region', 'House_Type', 'Day_Type', 
    'Residents_Present', 'Entry_Method', 'Weapon_Used',
    'Property_Stolen', 'CCTV_Available', 'Night_Light',
    'Household_Income_Bracket'
]

# Encode categorical variables
label_encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    df_filtered[col + '_encoded'] = le.fit_transform(df_filtered[col].astype(str))
    label_encoders[col] = le

# Extract time features
df_filtered['Date'] = pd.to_datetime(df_filtered['Date'])
df_filtered['Month'] = df_filtered['Date'].dt.month
df_filtered['Day_of_Week'] = df_filtered['Date'].dt.dayofweek

# Handle different time formats (HH:MM or HH:MM:SS)
try:
    df_filtered['Hour'] = pd.to_datetime(df_filtered['Time'], format='%H:%M:%S').dt.hour
except ValueError:
    df_filtered['Hour'] = pd.to_datetime(df_filtered['Time'], format='%H:%M').dt.hour

# Prepare feature matrix
feature_columns = (
    numerical_features + 
    [col + '_encoded' for col in categorical_features] +
    ['Month', 'Day_of_Week', 'Hour']
)

X = df_filtered[feature_columns]
y = df_filtered['Pattern_ID']

print(f"\nFeature matrix shape: {X.shape}")
print(f"Number of features: {len(feature_columns)}")

# Determine number of classes and guard against invalid scenarios
num_classes = int(len(np.unique(y)))
if num_classes < 2:
    print("\n⚠️  Only one crime pattern class present after preprocessing.\n   Multi-class training requires at least 2 classes.")
    print("   Please collect more data or relax filtering so multiple classes exist.")
    # Save processed data for inspection and exit gracefully
    df_filtered.to_csv('crime_data_with_patterns.csv', index=False)
    print("✓ Processed data saved as 'crime_data_with_patterns.csv'")
    sys.exit(0)

# Ensure feature dtypes are acceptable to XGBoost (int, float, bool or category)
# Try to convert object columns to numeric first; if that fails, convert to 'category'
for col in X.columns:
    if X[col].dtype == 'object':
        # attempt numeric conversion (coerce non-numeric to NaN)
        X[col] = pd.to_numeric(X[col], errors='coerce')
    # If still object (e.g., mixed types or lists), convert to categorical
    if X[col].dtype == 'object':
        X[col] = X[col].astype('category')

# Fill numeric NaNs with 0 (or consider a better imputation strategy)
num_cols = X.select_dtypes(include=[np.number]).columns
X[num_cols] = X[num_cols].fillna(0)

# Check if we have enough data for train/test split
if len(df_filtered) < 10:
    print("\n⚠️  WARNING: Very small dataset. Consider collecting more data.")
    print("   Training on full dataset without test split...")
    X_train, X_test = X, X
    y_train, y_test = y, y
    use_test_set = False
else:
    # Split data with stratification (now safe because we filtered rare patterns)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        use_test_set = True
        print(f"\nTraining set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
    except ValueError as e:
        print(f"\n⚠️  Stratified split failed: {e}")
        print("   Using random split instead...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        use_test_set = True
        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")

# Ensure all classes are present in the training set; otherwise disable test split
if use_test_set:
    classes_all = np.unique(y)
    classes_train = np.unique(y_train)
    missing_in_train = np.setdiff1d(classes_all, classes_train)
    if missing_in_train.size > 0:
        print("\n⚠️  Some classes appear only in the test set and not in training:", missing_in_train)
        print("   Disabling test split to ensure valid training labels.")
        X_train, y_train = X, y
        X_test, y_test = X, y
        use_test_set = False

# Train XGBoost model
print("\n" + "="*60)
print("Training Crime Pattern Detection Model...")
print("="*60)

model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=8,
    learning_rate=0.1,
    objective='multi:softmax',
    num_class=num_classes,
    random_state=42,
    eval_metric='mlogloss',
    enable_categorical=True
)

if use_test_set:
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False
    )
else:
    model.fit(X_train, y_train, verbose=False)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
print(f"\n{'='*60}")
print(f"MODEL PERFORMANCE")
print(f"{'='*60}")
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

if use_test_set and len(np.unique(y_test)) > 1:
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 15 Most Important Features for Pattern Detection:")
print(feature_importance.head(15).to_string(index=False))

# Save outputs
model.save_model('crime_pattern_model.json')
print("\n✓ Model saved as 'crime_pattern_model.json'")

feature_importance.to_csv('feature_importance.csv', index=False)
print("✓ Feature importance saved as 'feature_importance.csv'")

# Save label encoders and pattern mapping for future use
import pickle
with open('label_encoders.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)
with open('pattern_encoder.pkl', 'wb') as f:
    pickle.dump(le_pattern_filtered, f)
print("✓ Encoders saved")

# Save the full dataframe with patterns for prediction script
df_filtered.to_csv('crime_data_with_patterns.csv', index=False)
print("✓ Processed data saved")

# Function to find similar crimes
def find_similar_crimes(new_crime_index, top_n=5):
    """Find crimes with similar patterns to a given crime"""
    if new_crime_index not in df_filtered.index:
        print(f"Index {new_crime_index} not found in filtered data")
        return None
    
    pattern_id = df_filtered.loc[new_crime_index, 'Pattern_ID']
    similar_crimes = df_filtered[df_filtered['Pattern_ID'] == pattern_id]
    
    print(f"\nCrime at index {new_crime_index}:")
    print(f"Pattern: {df_filtered.loc[new_crime_index, 'Crime_Pattern']}")
    print(f"\nFound {len(similar_crimes)-1} similar crimes:")
    print(similar_crimes[['Date', 'District', 'Entry_Method', 
                          'Weapon_Used', 'Property_Stolen', 
                          'Estimated_Loss_Rs']].head(top_n))
    
    return similar_crimes

# Example: Find similar crimes
if len(df_filtered) > 0:
    print("\n" + "="*60)
    print("EXAMPLE: Finding Similar Crime Patterns")
    print("="*60)
    example_idx = df_filtered.index[0]
    similar = find_similar_crimes(example_idx, top_n=5)

# Confusion matrix visualization
if use_test_set and len(np.unique(y_test)) > 1:
    plt.figure(figsize=(12, 8))
    cm = confusion_matrix(y_test, y_pred)
    
    # Show only top patterns if too many
    if len(np.unique(y)) > 20:
        top_patterns = df_filtered['Pattern_ID'].value_counts().head(20).index
        mask = np.isin(y_test, top_patterns)
        if mask.sum() > 0:
            cm_subset = confusion_matrix(y_test[mask], y_pred[mask])
            sns.heatmap(cm_subset, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix (Top 20 Patterns)')
    else:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix - Crime Pattern Detection')
    
    plt.xlabel('Predicted Pattern')
    plt.ylabel('Actual Pattern')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("✓ Confusion matrix saved as 'confusion_matrix.png'")

# Feature importance plot
plt.figure(figsize=(10, 8))
top_features = feature_importance.head(15)
plt.barh(top_features['feature'], top_features['importance'])
plt.xlabel('Importance Score')
plt.title('Top 15 Features for Crime Pattern Detection')
plt.tight_layout()
plt.savefig('feature_importance_plot.png', dpi=300, bbox_inches='tight')
print("✓ Feature importance plot saved as 'feature_importance_plot.png'")

print(f"\n{'='*60}")
print("Training Complete! Files saved in project folder.")
print(f"{'='*60}")

# Print summary statistics
print(f"\n📊 FINAL SUMMARY:")
print(f"   Total crime records: {len(df)}")
print(f"   Records used for training: {len(df_filtered)}")
print(f"   Unique patterns detected: {df_filtered['Pattern_ID'].nunique()}")
print(f"   Model accuracy: {accuracy*100:.2f}%")
print(f"   Features used: {len(feature_columns)}")