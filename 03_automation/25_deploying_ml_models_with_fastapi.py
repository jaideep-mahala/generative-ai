"""25 | Deploying ML Models With FastAPI

Train Gaussian Naive Bayes on Iris and expose a validated POST endpoint.
Each field is a positive length in centimetres. Keep the same feature order
at training and inference. The default test exercises valid and invalid JSON.

Run from the repository root
    python 03_automation/25_deploying_ml_models_with_fastapi.py
    python 03_automation/25_deploying_ml_models_with_fastapi.py --serve

Try it yourself
    Send a zero petal length to /predict and inspect the validation error.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/machine-learning/deploying-ml-models-as-api-using-fastapi/
"""

import sys

from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.datasets import load_iris
from sklearn.naive_bayes import GaussianNB

data = load_iris()
model = GaussianNB().fit(data.data, data.target)
app = FastAPI(title="Iris prediction lab")


class Flower(BaseModel):
    sepal_length: float = Field(gt=0, le=30)
    sepal_width: float = Field(gt=0, le=30)
    petal_length: float = Field(gt=0, le=30)
    petal_width: float = Field(gt=0, le=30)


@app.post("/predict")
def predict(flower: Flower):
    row = [
        flower.sepal_length,
        flower.sepal_width,
        flower.petal_length,
        flower.petal_width,
    ]
    label = int(model.predict([row])[0])
    return {"species": str(data.target_names[label])}


if __name__ == "__main__":
    if "--serve" in sys.argv:
        import uvicorn

        uvicorn.run(app, host="127.0.0.1", port=8010)
    else:
        from fastapi.testclient import TestClient

        sample = dict(
            sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2
        )
        with TestClient(app) as client:
            result = client.post("/predict", json=sample)
            print(result.status_code, result.json())
            assert result.json() == {"species": "setosa"}
            bad = client.post("/predict", json={**sample, "petal_width": -1})
            print("Invalid input", bad.status_code)
            assert bad.status_code == 422
