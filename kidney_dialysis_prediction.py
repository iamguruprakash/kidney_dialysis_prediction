import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

data_set=pd.read_csv('kidney_disease_dataset.csv')


X=data_set[["Age","Creatinine_Level","BUN","Hypertension","GFR","Urine_Output","CKD_Status"]]
y=data_set["Dialysis_Needed"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=1)

# checking for missing values
missing_values = data_set.isnull().sum()
print("Missing values in each column:")
print(missing_values)

#using logistic regression for trainning
model=LogisticRegression(max_iter=10000)
model.fit(X_train,y_train)

joblib.dump(model, "dialysis_model.pkl")
