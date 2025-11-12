import pickle
from flask import Flask, jsonify, request, render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
application = Flask(__name__)
app= application
scaler = pickle.load(open('models/scaler.pkl','rb'))
ridgecv = pickle.load(open('models/ridgecv.pkl','rb'))

@application.route('/')
def index():
    return render_template('index.html')
@application.route('/predict', methods=['POST','GET'])
def predict():
    if request.method == 'POST':
        temperature = float(request.form.get('Temperature'))
        rh = float(request.form.get('RH'))
        ws = float(request.form.get('WS'))
        rain = float(request.form.get('Rain'))
        ffmc = float(request.form.get('FFMC'))
        dmc = float(request.form.get('DMC'))
        isi = float(request.form.get('ISI'))
        classes = float(request.form.get('Classes'))
        region = float(request.form.get('Region'))
        
        input_query = np.array([[temperature, rh, ws, rain, ffmc, dmc, isi, classes, region]])
        input_query_scaled = scaler.transform(input_query)
        prediction = ridgecv.predict(input_query_scaled)
        return render_template('home.html', prediction_text='The predicted Fire Occurrence is: {:.2f}'.format(prediction[0]))
    else:
        return render_template('home.html')
      
if __name__ == '__main__':
    application.run(host='0.0.0.0', port=5000, debug=True)


    
