from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
import joblib

data = load_iris()

X = data.data
y = data.target

model = LogisticRegression(max_iter=200)

model.fit(X,y)

joblib.dump(model, "model.joblib")

print("model trained and saved successfuly")