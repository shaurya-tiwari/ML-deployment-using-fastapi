# ┌────────────────────────────────────────────────────────────────────────────┐
# │ Step 1 -> Import libraries (dataset, model, split, metrics, pandas, save)  │
# │ Why    -> Ready-made ML tools so we don't write math/algorithms by hand    │
# └────────────────────────────────────────────────────────────────────────────┘
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor # regresor form predict number 
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,r2_score # what we predict and how man diffence our mdoel and data 
import pandas as pd
import joblib # save file of trained data

#                                      ║
#                                      ║
#                                      ▼
# ┌────────────────────────────────────────────────────────────────────────────┐
# │ Step 2 -> Load dataset & separate inputs (X) from target price (Y)         │
# │ Why    -> Model needs clues (X: rooms, income, etc.) to predict price (Y)  │
# └────────────────────────────────────────────────────────────────────────────┘
print("loadinfg dataset ")
data = fetch_california_housing()
X=pd.DataFrame(data.data,columns=data.feature_names) # input features -> house details
Y = data.target # target output -> actual house price (in $100,000s)

print(f"records :{X.shape[0]}") # 0 means rows , 1 mena columns 

#                                      ║
#                                      ║
#                                      ▼
# ┌────────────────────────────────────────────────────────────────────────────┐
# │ Step 3 -> Split data: 80% training (learning), 20% testing (exam)          │
# │ Why    -> If tested on training data, model just memorizes instead of      │
# │           learning; random_state=42 keeps the same split every run         │
# └────────────────────────────────────────────────────────────────────────────┘
x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

#                                      ║
#                                      ║
#                                      ▼
# ┌────────────────────────────────────────────────────────────────────────────┐
# │ Step 4 -> Create RandomForestRegressor (100 decision trees)                │
# │ Why    -> 1 tree can make mistakes; averaging 100 trees gives accurate,    │
# │           stable house price predictions                                   │
# └────────────────────────────────────────────────────────────────────────────┘
model = RandomForestRegressor(
    n_estimators=100, #increase accracy but slow the training
    random_state=42
)

#                                      ║
#                                      ║
#                                      ▼
# ┌────────────────────────────────────────────────────────────────────────────┐
# │ Step 5 -> Train the model with model.fit(x_train, y_train)                 │
# │ Why    -> Actual learning happens here: trees find patterns between        │
# │           house features (x_train) and real prices (y_train)               │
# └────────────────────────────────────────────────────────────────────────────┘
model.fit(x_train,y_train)

#                                      ║
#                                      ║
#                                      ▼
# ┌────────────────────────────────────────────────────────────────────────────┐
# │ Step 6 -> Predict on unseen 20% data (x_test) & measure MAE + R2 score     │
# │ Why    -> Checks real-world accuracy before deploying; MAE = avg $ error,  │
# │           R2 = how well model explains prices (closer to 1.0 is better)    │
# └────────────────────────────────────────────────────────────────────────────┘
y_predict = model.predict(x_test)
mae = mean_absolute_error(y_test,y_predict) # average error in $100,000s
r2 = r2_score(y_test,y_predict) # accuracy score (closer to 1.0 = better)

print(f"average error ${mae*100000:,.0f}")

#                                      ║
#                                      ║
#                                      ▼
# ┌────────────────────────────────────────────────────────────────────────────┐
# │ Step 7 -> Save trained model & column names to .joblib files               │
# │ Why    -> FastAPI loads these saved files to predict instantly without     │
# │           re-training the model on every API request                       │
# └────────────────────────────────────────────────────────────────────────────┘
joblib.dump(model,"housemodeljoblibe.joblib") 
joblib.dump(list(X.columns),"house_features.joblib")