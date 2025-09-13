import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib

#step 1: Load the dataset
#this line reads our csv file into a pandas DataFrame.
df = pd.read_csv('house_pricess.csv')
print("Dataset loaded successfully.")

#step 2: handle missing value 
print("/nchecking for  missing values")
print(df.isnull().sum())

#step 3: define features(x) and target(y)
X=df[['Size_sqft','Bedrooms','Age_years']]
y=df['Price']

#step 4: Split the data for training and testing
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

#step 5:Apply Random forest
model=RandomForestRegressor(n_estimators=100, random_state=42)

#step 6: Train the model
print("/nTrainig the RAndom Forest Regressor model..")
model.fit(X_train, y_train)
print("Model training complete.")

#step:7 Make predictions on test data
y_pred = model.predict(X_test)

#step 8: Evaluate the model
r2 = r2_score(y_test,y_pred)
print(f"\nModel R-squared (Accuracy) Score: {r2: 2%}")

#step 9: Save the Trained Model
joblib.dump(model,'house_pricess_model.joblib')
print("\nmodel saved as 'house_pricess_model.joblib'")#joblib is used for large no of nnumpy array and 