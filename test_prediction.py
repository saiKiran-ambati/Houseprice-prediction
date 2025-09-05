import requests
import json

# Test data with the example values you provided
test_data = {
    "Neighborhood": "North Ames",
    "Gr Liv Area": 1500,
    "Lot Area": 8000,
    "Year Built": 2000,
    "Bedroom AbvGr": 3,
    "Full Bath": 2
}

def test_prediction():
    try:
        # Make prediction request
        response = requests.post(
            'http://localhost:5000/predict',
            headers={'Content-Type': 'application/json'},
            data=json.dumps(test_data)
        )
        
        if response.status_code == 200:
            result = response.json()
            if result['success']:
                print("🎉 Prediction Successful!")
                print("=" * 50)
                print("📋 Test Data Applied:")
                print(f"📍 Neighborhood: {test_data['Neighborhood']}")
                print(f"🏠 Living Area: {test_data['Gr Liv Area']} sq ft")
                print(f"📏 Lot Area: {test_data['Lot Area']} sq ft")
                print(f"📅 Year Built: {test_data['Year Built']}")
                print(f"🛏️ Bedrooms: {test_data['Bedroom AbvGr']}")
                print(f"🚿 Full Bathrooms: {test_data['Full Bath']}")
                print("=" * 50)
                print(f"💰 Predicted House Price: {result['predicted_price']}")
                print("=" * 50)
                print("✅ The system is working perfectly!")
            else:
                print(f"❌ Prediction failed: {result['error']}")
        else:
            print(f"❌ HTTP Error: {response.status_code}")
            print(f"Response: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to the web server.")
        print("Make sure the Flask app is running on http://localhost:5000")
    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    print("🧪 Testing House Price Prediction System...")
    print("Applying the example values you provided...")
    test_prediction() 