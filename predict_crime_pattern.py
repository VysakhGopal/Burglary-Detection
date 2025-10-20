import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Load the trained model
print("Loading crime pattern detection model...")
try:
    model = xgb.XGBClassifier()
    model.load_model('crime_pattern_model.json')
    
    # Load encoders
    with open('label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    with open('pattern_encoder.pkl', 'rb') as f:
        pattern_encoder = pickle.load(f)
    
    # Load processed dataset
    df_original = pd.read_csv('crime_data_with_patterns.csv')
    df_original['Date'] = pd.to_datetime(df_original['Date'])
    
    print("✓ Model loaded successfully!\n")
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    print("Please run the training script first to generate the model files.")
    exit()


def predict_crime_pattern(new_crime):
    """
    Predict if a new crime matches any previous crime patterns
    
    Parameters:
    new_crime: dict with keys matching the dataset columns
    
    Returns:
    pattern_id, confidence, similar_crimes dataframe, pattern_signature
    """
    
    # Create dataframe from input
    df_new = pd.DataFrame([new_crime])
    
    # Feature engineering
    df_new['Date'] = pd.to_datetime(df_new['Date'])
    df_new['Month'] = df_new['Date'].dt.month
    df_new['Day_of_Week'] = df_new['Date'].dt.dayofweek
    
    # Handle different time formats
    try:
        df_new['Hour'] = pd.to_datetime(df_new['Time'], format='%H:%M:%S').dt.hour
    except ValueError:
        try:
            df_new['Hour'] = pd.to_datetime(df_new['Time'], format='%H:%M').dt.hour
        except ValueError:
            print(f"⚠️  Warning: Could not parse time '{df_new['Time'][0]}', using 0")
            df_new['Hour'] = 0
    
    # Encode categorical features
    categorical_features = [
        'District', 'Region', 'House_Type', 'Day_Type', 
        'Residents_Present', 'Entry_Method', 'Weapon_Used',
        'Property_Stolen', 'CCTV_Available', 'Night_Light',
        'Household_Income_Bracket'
    ]
    
    for col in categorical_features:
        if col in label_encoders:
            try:
                df_new[col + '_encoded'] = label_encoders[col].transform(df_new[col].astype(str))
            except ValueError as e:
                print(f"⚠️  Warning: Unknown value '{df_new[col][0]}' for {col}")
                # Use most common value
                df_new[col + '_encoded'] = 0
    
    # Handle Previous_Breakins conversion (Yes/No to 1/0)
    if df_new['Previous_Breakins'].dtype == 'object':
        df_new['Previous_Breakins'] = df_new['Previous_Breakins'].replace({'No': 0, 'Yes': 1, 'no': 0, 'yes': 1})
        df_new['Previous_Breakins'] = pd.to_numeric(df_new['Previous_Breakins'], errors='coerce').fillna(0).astype(int)
    else:
        df_new['Previous_Breakins'] = pd.to_numeric(df_new['Previous_Breakins'], errors='coerce').fillna(0).astype(int)
    
    # Ensure all numerical columns are numeric
    numerical_features = [
        'Distance_to_Police_km', 
        'Previous_Breakins', 
        'Suspected_Number_of_Intruders',
        'Estimated_Loss_Rs'
    ]
    
    for col in numerical_features:
        df_new[col] = pd.to_numeric(df_new[col], errors='coerce').fillna(0)
    
    feature_columns = (
        numerical_features + 
        [col + '_encoded' for col in categorical_features] +
        ['Month', 'Day_of_Week', 'Hour']
    )
    
    X_new = df_new[feature_columns]
    
    # Ensure all columns are numeric or categorical
    for col in X_new.columns:
        if X_new[col].dtype == 'object':
            X_new[col] = pd.to_numeric(X_new[col], errors='coerce').fillna(0)
    
    # Predict pattern
    pattern_pred = model.predict(X_new)[0]
    pattern_proba = model.predict_proba(X_new)[0]
    confidence = pattern_proba[pattern_pred]
    
    # Create pattern signature
    pattern_signature = (
        f"{new_crime['Entry_Method']}_{new_crime['Weapon_Used']}_"
        f"{new_crime['Property_Stolen']}_{new_crime['House_Type']}_"
        f"{new_crime['Day_Type']}"
    )
    
    # Find similar crimes in database
    similar_crimes = df_original[df_original['Crime_Pattern'] == pattern_signature]
    
    return pattern_pred, confidence, similar_crimes, pattern_signature


# Example: Check a new crime
print("="*70)
print("CRIME PATTERN DETECTION SYSTEM")
print("="*70)

# Example new crime based on your sample data
# New crime data - different from existing 20 records
new_crime = {
    'Date': '2025-08-12',
    'Time': '02:20:00',
    'District': 'Ernakulam',
    'Region': 'Kakkanad',
    'House_Type': 'Detached House',
    'Day_Type': 'Weekday',
    'Residents_Present': '0',
    'Entry_Method': 'Forced Door',
    'Weapon_Used': 'Crowbar',
    'Property_Stolen': 'Gold',
    'CCTV_Available': 'Yes',
    'Distance_to_Police_km':  6.2,
    'Previous_Breakins': 'No',
    'Suspected_Number_of_Intruders': 2,
    'Estimated_Loss_Rs': 120000,
    'Household_Income_Bracket': 'High',
    'Night_Light': 'Yes'
}

print("\nAnalyzing new crime incident...")
print("-" * 70)

try:
    pattern_id, confidence, similar_crimes, pattern_sig = predict_crime_pattern(new_crime)
    
    print(f"\n📊 ANALYSIS RESULTS:")
    print(f"   Crime Pattern Signature: {pattern_sig}")
    print(f"   Pattern ID: {pattern_id}")
    print(f"   Confidence: {confidence*100:.2f}%")
    print(f"   Similar crimes found: {len(similar_crimes)}")
    
    if len(similar_crimes) > 0:
        print(f"\n⚠️  WARNING: This crime resembles {len(similar_crimes)} previous incidents!")
        print("\n🔍 SIMILAR CRIME DETAILS:")
        print("-" * 70)
        
        display_cols = ['Date', 'District', 'Entry_Method', 'Weapon_Used', 
                        'Property_Stolen', 'Estimated_Loss_Rs']
        
        # Check if Arrest_Made column exists
        if 'Arrest_Made' in similar_crimes.columns:
            display_cols.append('Arrest_Made')
        
        print(similar_crimes[display_cols].head(10).to_string(index=False))
        
        # Calculate statistics
        if 'Arrest_Made' in similar_crimes.columns:
            arrest_rate = (similar_crimes['Arrest_Made'] == 'Yes').mean() * 100
            print(f"\n📈 PATTERN STATISTICS:")
            print(f"   Historical arrest rate: {arrest_rate:.1f}%")
        else:
            print(f"\n📈 PATTERN STATISTICS:")
        
        avg_loss = similar_crimes['Estimated_Loss_Rs'].mean()
        print(f"   Average loss: ₹{avg_loss:,.2f}")
        print(f"   Most common district: {similar_crimes['District'].mode()[0]}")
        print(f"   Time period: {similar_crimes['Date'].min()} to {similar_crimes['Date'].max()}")
        
        print(f"\n💡 RECOMMENDATION:")
        if 'Arrest_Made' in similar_crimes.columns:
            if arrest_rate > 50:
                print(f"   High arrest rate ({arrest_rate:.0f}%) suggests strong evidence")
                print(f"   Review investigative methods from similar cases")
            else:
                print(f"   Low arrest rate ({arrest_rate:.0f}%) - this pattern is challenging")
                print(f"   Consider additional surveillance or investigative resources")
        else:
            print(f"   Review similar cases for investigative patterns")
            print(f"   Consider common factors: location, time, entry method")
    else:
        print("\n✓ No similar crime patterns found in database")
        print("  This appears to be a unique incident")
        print("  Recommendation: Focus on standard investigative procedures")
    
except Exception as e:
    print(f"\n❌ Error during prediction: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*70)


# Interactive prediction function
def predict_from_user_input():
    """Interactive function to get user input and predict"""
    print("\n\n" + "="*70)
    print("ENTER NEW CRIME DETAILS")
    print("="*70)
    
    crime_data = {}
    
    try:
        # Get user inputs with error handling
        crime_data['Date'] = input("Date (YYYY-MM-DD) [default: 2025-01-15]: ") or "2025-01-15"
        crime_data['Time'] = input("Time (HH:MM:SS) [default: 22:30:00]: ") or "22:30:00"
        crime_data['District'] = input("District: ") or "Unknown"
        crime_data['Region'] = input("Region: ") or "Unknown"
        crime_data['House_Type'] = input("House Type: ") or "Unknown"
        crime_data['Day_Type'] = input("Day Type (Weekday/Weekend): ") or "Weekday"
        crime_data['Residents_Present'] = input("Residents Present (Yes/No): ") or "No"
        crime_data['Entry_Method'] = input("Entry Method: ") or "Unknown"
        crime_data['Weapon_Used'] = input("Weapon Used: ") or "None"
        crime_data['Property_Stolen'] = input("Property Stolen: ") or "Unknown"
        crime_data['CCTV_Available'] = input("CCTV Available (Yes/No): ") or "No"
        
        dist_input = input("Distance to Police (km) [default: 5.0]: ")
        crime_data['Distance_to_Police_km'] = float(dist_input) if dist_input else 5.0
        
        prev_input = input("Previous Break-ins [default: 0]: ")
        crime_data['Previous_Breakins'] = int(prev_input) if prev_input else 0
        
        intruders_input = input("Number of Intruders [default: 1]: ")
        crime_data['Suspected_Number_of_Intruders'] = int(intruders_input) if intruders_input else 1
        
        loss_input = input("Estimated Loss (Rs) [default: 50000]: ")
        crime_data['Estimated_Loss_Rs'] = float(loss_input) if loss_input else 50000.0
        
        crime_data['Household_Income_Bracket'] = input("Household Income Bracket: ") or "Middle"
        crime_data['Night_Light'] = input("Night Light (Yes/No): ") or "No"
        
        # Predict
        pattern_id, confidence, similar_crimes, pattern_sig = predict_crime_pattern(crime_data)
        
        # Display results
        print(f"\n{'='*70}")
        print(f"PATTERN MATCH FOUND: {len(similar_crimes)} similar crimes")
        print(f"Confidence: {confidence*100:.2f}%")
        print(f"Pattern: {pattern_sig}")
        print(f"{'='*70}")
        
        if len(similar_crimes) > 0:
            display_cols = ['Date', 'District', 'Entry_Method', 'Estimated_Loss_Rs']
            if 'Arrest_Made' in similar_crimes.columns:
                display_cols.append('Arrest_Made')
            print("\nSimilar crimes:")
            print(similar_crimes[display_cols].head(10))
        else:
            print("\nNo similar crimes found - unique pattern")
            
    except KeyboardInterrupt:
        print("\n\nInput cancelled by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


# Uncomment to use interactive mode:
# predict_from_user_input()

print("\n💡 TIP: Uncomment the last line to enable interactive crime input mode")
print("    Or modify the 'new_crime' dictionary above to test different scenarios")