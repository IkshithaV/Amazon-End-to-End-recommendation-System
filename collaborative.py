import pandas as pd
import numpy as np
import pickle
import os
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


def load_data():
    return pd.read_csv("data/processed/clean_reviews.csv")


def create_interaction_matrix(df):
    # Convert IDs to numeric
    df["user_id"] = df["user_id"].astype("category").cat.codes
    df["product_id"] = df["product_id"].astype("category").cat.codes

    user_item_matrix = csr_matrix(
        (df["rating"], (df["user_id"], df["product_id"]))
    )

    return user_item_matrix, df


def train_svd_model(matrix, n_components=50):
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=42
    )
    svd.fit(matrix)
    return svd


def save_model(model):
    os.makedirs("models", exist_ok=True)
    with open("models/svd_model.pkl", "wb") as f:
        pickle.dump(model, f)


if __name__ == "__main__":
    df = load_data()
    matrix, df = create_interaction_matrix(df)
    model = train_svd_model(matrix)
    save_model(model)

    print("✅ Collaborative Filtering model (SVD) trained and saved")
