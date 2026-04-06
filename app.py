from flask import Flask, request, jsonify, send_from_directory
import joblib
import os
import traceback

app = Flask(__name__, static_folder='.', static_url_path='')

# Global variable for the model
model = None

# Mappings (These match the mappings used during notebook training)
CUT_MAP = {'Fair': 1, 'Good': 2, 'Very Good': 3, 'Ideal': 4, 'Premium': 5}
COLOR_MAP = {'E': 0, 'D': 2, 'F': 3, 'J': 4, 'I': 5, 'G': 6, 'H': 7}
CLARITY_MAP = {'VVS1': 0, 'IF': 1, 'VVS2': 2, 'I1': 3, 'VS1': 4, 'SI1': 5, 'SI2': 6, 'VS2': 7}

@app.before_request
def load_model():
    global model
    if model is None:
        model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            print("Model loaded successfully.")
        else:
            print("Model file not found. Ensure train_and_export.py has been run.")

@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
        
    try:
        data = request.json
        
        # 1. Extract values
        carat = float(data.get('carat'))
        cut_raw = data.get('cut')
        color_raw = data.get('color')
        clarity_raw = data.get('clarity')
        depth = float(data.get('depth'))
        table = float(data.get('table'))
        x = float(data.get('x'))
        y = float(data.get('y'))
        z = float(data.get('z'))
        
        # 2. Map categorical to numerical
        cut = CUT_MAP.get(cut_raw, 0)
        color = COLOR_MAP.get(color_raw, 0)
        clarity = CLARITY_MAP.get(clarity_raw, 0)
        
        # 3. Create feature array matching training order
        # Order in notebook: carat, cut, color, clarity, depth, table, x, y, z
        features = [[carat, cut, color, clarity, depth, table, x, y, z]]
        
        # 4. Predict
        prediction = model.predict(features)[0]
        
        # Return properly formatted
        return jsonify({
            'success': True,
            'price': float(prediction)
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    print("Starting Flask Backend...")
    app.run(host='0.0.0.0', port=8000, debug=True)
