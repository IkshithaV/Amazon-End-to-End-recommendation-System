from fastapi import FastAPI
import pandas as pd
import pickle
import numpy as np
from scipy.sparse import csr_matrix

app = FastAPI(title="Amazon-Style Recommendation API")

# Load data
df = pd.read_csv("data/processed/clean_reviews.csv")

# Encode IDs
df["user_id"] = df["user_id"].astype("category").cat.codes
df["product_id"] = df["product_id"].astype("category").cat.codes

# Create product mapping
product_map = dict(enumerate(df["product_id"].astype("category").cat.categories))

# Create user-item matrix
user_item_matrix = csr_matrix(
    (df["rating"], (df["user_id"], df["product_id"]))
)

# Load trained model
with open("models/svd_model.pkl", "rb") as f:
    model = pickle.load(f)


def recommend_products(user_id: int, n: int = 5):
    if user_id >= user_item_matrix.shape[0]:
        return []

    user_vector = user_item_matrix[user_id]
    scores = model.transform(user_vector).dot(model.components_)
    top_items = np.argsort(scores[0])[::-1][:n]

    return [str(product_map[i]) for i in top_items]


@app.get("/")
def home():
    return {"message": "Amazon-Style Recommendation API is running"}


@app.get("/recommend/{user_id}")
def recommend(user_id: int, n: int = 5):
    recommendations = recommend_products(user_id, n)
    return {
        "user_id": user_id,
        "recommendations": recommendations
    }
