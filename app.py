from flask import Flask,render_template,request
import joblib
app=Flask(__name__)

#load the trained model 
#make sure 'house_rediction_model' file is in the same directory
model=joblib.load('house_pricess_model.joblib')
print("model loaded from 'house_pricess_model.joblib'")

@app.route('/')
def home():
    return render_template('index.html')

#step 4:
@app.route('/predict', methods=['POST'])
def predict():
    size_sqrt = int(request.form['size_sqrt'])
    bedrooms=int(request.form['bedrooms'])
    age_years=int(request.form['age_years'])
    features=[[size_sqrt,bedrooms,age_years ]]
    prediction=model.predict(features)[0]
    predicted_price=f"{prediction:,.2f}"

    return render_template('index.html', prediction=predicted_price)

#step 5: Run the app
if __name__ == '__main__':
    app.run(debug=True)