from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

app = Flask(__name__)

# Load the trained model
model = joblib.load('house_price_model.pkl')

# Load the original data to get feature names and statistics
df_original = pd.read_csv('data/AmesHousing.csv')

# Get numeric columns for the form
numeric_features = df_original.select_dtypes(include=['number']).columns.tolist()
numeric_features = [col for col in numeric_features if col != 'SalePrice']

# Get categorical columns for the form
categorical_features = df_original.select_dtypes(include=['object']).columns.tolist()

@app.route('/')
def home():
    return render_template('index.html', 
                         numeric_features=numeric_features,
                         categorical_features=categorical_features)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = request.get_json()
        
        # Create a DataFrame with the input data
        input_data = {}
        
        # Add numeric features
        for feature in numeric_features:
            value = data.get(feature, 0)
            try:
                input_data[feature] = float(value)
            except (ValueError, TypeError):
                input_data[feature] = 0.0
        
        # Add categorical features
        for feature in categorical_features:
            value = data.get(feature, 'Unknown')
            input_data[feature] = str(value)
        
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
        
        # Ensure all columns from training data are present
        # This is a simplified approach - in production you'd want to save the column names
        # and ensure exact matching
        if 'SalePrice' in input_df.columns:
            input_df = input_df.drop('SalePrice', axis=1)
        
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

@app.route('/features')
def get_features():
    """Return available features for the frontend"""
    return jsonify({
        'numeric_features': numeric_features,
        'categorical_features': categorical_features
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000) 