import pandas as pd
import os


def load_data():
    path = "data/raw/amazon_reviews.csv"
    df = pd.read_csv(path)
    return df


def preprocess(df):
    # Rename columns
    df = df.rename(columns={
        "UserId": "user_id",
        "ProductId": "product_id",
        "Rating": "rating",
        "Timestamp": "timestamp"
    })

    # Remove missing values
    df = df.dropna()

    # Keep valid ratings only
    df = df[df["rating"].between(1, 5)]

    return df


def save_processed_data(df):
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/clean_reviews.csv", index=False)


if __name__ == "__main__":
    df = load_data()
    clean_df = preprocess(df)
    save_processed_data(clean_df)
    print("✅ Data cleaned and saved to data/processed/clean_reviews.csv")
