import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#sklearn preprocessing

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


#Regression model

from sklearn.linear_model import LinearRegression,Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor



from sklearn.ensemble import VotingRegressor, StackingRegressor


#metrices

from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
# from ydata_profiling import ProfileReport

import warnings
import pickle
warnings.filterwarnings("ignore")

df = pd.read_csv('insurance.csv')

num_cols = ['age', 'bmi', 'children']
cat_cols = ['sex', 'smoker', 'region']

num_transformer = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]
)

cat_transformer = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehotencoding', OneHotEncoder(handle_unknown='ignore'))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ]
)

X = df.drop('charges', axis=1)
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.2, random_state=42
)

reg_lr = LinearRegression()
reg_rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
reg_gb = GradientBoostingRegressor(
    n_estimators=100,
    random_state=42,
    subsample=0.8
)

stackingRegressor = StackingRegressor(
    estimators=[
        ('rf', reg_rf),
        ('gb', reg_gb)
    ],
    final_estimator=Ridge(),
    n_jobs=-1,
    cv=5
)

pipe = Pipeline(
    [
        ('preprocessor', preprocessor),
        ('model', stackingRegressor)
    ]
)

pipe.fit(X_train, y_train)

with open("insurance_stacking_regressor.pkl", "wb") as f:
    pickle.dump(pipe, f)

print("✅ Stacking Regressor pipeline saved as insurance_stacking_regressor.pkl")