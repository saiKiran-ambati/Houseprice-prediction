from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model and feature names
model = joblib.load('house_price_model.pkl')
feature_names = joblib.load('feature_names.pkl')

# Define only the most essential features
ESSENTIAL_FEATURES = {
    'numeric': [
        'Gr Liv Area',        # Living Area (MANDATORY)
        'Lot Area',           # Lot Size (MANDATORY)
        'Year Built',         # Year Built (MANDATORY)
        'Bedroom AbvGr',      # Bedrooms (MANDATORY)
        'Full Bath'           # Full Bathrooms (MANDATORY)
    ],
    'categorical': [
        'Neighborhood'        # Location (MANDATORY)
    ]
}

@app.route('/')
def home():
    return render_template('ultra_simple.html', features=ESSENTIAL_FEATURES)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = request.get_json()
        
        # Load original dataset to get sample data for missing features
        df_original = pd.read_csv('data/AmesHousing.csv')
        
        # Create a DataFrame with default values for all features
        input_data = {}
        
        # Add the essential features from form
        for feature in ESSENTIAL_FEATURES['numeric']:
            value = data.get(feature, 0)
            try:
                input_data[feature] = float(value)
            except (ValueError, TypeError):
                input_data[feature] = 0.0
        
        for feature in ESSENTIAL_FEATURES['categorical']:
            value = data.get(feature, 'Unknown')
            input_data[feature] = str(value)
        
        # Add default values for all other features from the original dataset
        for col in df_original.columns:
            if col not in input_data and col != 'SalePrice':
                if df_original[col].dtype in ['int64', 'float64']:
                    input_data[col] = df_original[col].mean()
                else:
                    input_data[col] = df_original[col].mode()[0] if len(df_original[col].mode()) > 0 else 'Unknown'
        
        # Create DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Preprocess the input data the same way as training data
        # Fill missing values
        numeric_columns = input_df.select_dtypes(include=['number']).columns
        input_df[numeric_columns] = input_df[numeric_columns].fillna(input_df[numeric_columns].mean())
        
        categorical_columns = input_df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            input_df[col] = input_df[col].fillna('Unknown')
        
        # Create dummy variables
        input_df = pd.get_dummies(input_df)
        
        # Ensure SalePrice is not in the features
        if 'SalePrice' in input_df.columns:
            input_df = input_df.drop('SalePrice', axis=1)
        
        # Align features with training data
        for feature in feature_names:
            if feature not in input_df.columns:
                input_df[feature] = 0
        
        # Select only the features used in training
        input_df = input_df[feature_names]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        
        return jsonify({
            'success': True,
            'predicted_price': f"${prediction:,.2f}",
            'predicted_price_raw': prediction
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000) 