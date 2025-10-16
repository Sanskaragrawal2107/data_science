from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

model = joblib.load('sales_prediction_model.pkl')
scaler = joblib.load('scaler.pkl')
print("Model और scaler loaded successfully!")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        tv = float(data['tv'])
        radio = float(data['radio']) 
        newspaper = float(data['newspaper'])

        features = np.array([[tv, radio, newspaper]])
        
        features_scaled = scaler.transform(features)
        
        prediction = model.predict(features_scaled)[0]
        
        return jsonify({
            'predicted_sales': round(prediction, 2),
            'input_data': {
                'tv': tv,
                'radio': radio,
                'newspaper': newspaper
            },
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 400

if __name__ == '__main__':
    print(" Sales Prediction API starting...")
    print("🌐 Open browser at: http://localhost:5000")
    app.run(debug=True, port=5000)
