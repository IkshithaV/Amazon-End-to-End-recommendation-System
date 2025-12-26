import pandas as pd
import pickle
import numpy as np
from scipy.sparse import csr_matrix


# Load cleaned data
df = pd.read_csv("data/processed/clean_reviews.csv")

# Convert IDs to numeric (same as training)
df["user_id"] = df["user_id"].astype("category").cat.codes
df["product_id"] = df["product_id"].astype("category").cat.codes

# Save mappings for later use
user_map = dict(enumerate(df["user_id"].astype("category").cat.categories))
product_map = dict(enumerate(df["product_id"].astype("category").cat.categories))

# Create user-item matrix
user_item_matrix = csr_matrix(
    (df["rating"], (df["user_id"], df["product_id"]))
)

# Load trained model
with open("models/svd_model.pkl", "rb") as f:
    model = pickle.load(f)


def recommend_products(user_id, n=5):
    """
    Recommend top-N products for a given user
    """
    # Get user vector
    user_vector = user_item_matrix[user_id]

    # Predict scores
    scores = model.transform(user_vector).dot(model.components_)

    # Rank products
    top_items = np.argsort(scores[0])[::-1][:n]

    recommended_products = [product_map[i] for i in top_items]
    return recommended_products


if __name__ == "__main__":
    test_user = 0  # try different user IDs
    recommendations = recommend_products(test_user, n=5)
    print(f"✅ Recommendations for user {test_user}:")
    print(recommendations)
