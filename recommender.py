import pandas as pd
import numpy as np
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("flipkart_product.csv", encoding='latin1')

# Keep only required columns
df = df[['ProductName', 'Price', 'Rate', 'Review', 'Summary']]
df.dropna(inplace=True)


# -----------------------------
# 2. Data Cleaning
# -----------------------------

def clean_name(text):
    return re.sub(r'[^A-Za-z0-9\s\-\(\),]', '', str(text)).strip()

df['ProductName'] = df['ProductName'].apply(clean_name)

# Fix encoding issues in text
df['ProductName'] = df['ProductName'].astype(str)
df['Review'] = df['Review'].astype(str)
df['Summary'] = df['Summary'].astype(str)

# Clean price (remove currency symbols)
df['Price'] = (
    df['Price']
    .astype(str)
    .str.replace(r'[^\d]', '', regex=True)
)

df['Price'] = df['Price'].replace('', np.nan)
df.dropna(subset=['Price'], inplace=True)
df['Price'] = df['Price'].astype(int)

# Ensure rating is numeric
df['Rate'] = pd.to_numeric(df['Rate'], errors='coerce')
df.dropna(subset=['Rate'], inplace=True)


# -----------------------------
# 3. Feature Engineering
# -----------------------------

# Combine all text for NLP
df['combined_text'] = (
    df['ProductName'] + " " +
    df['Review'] + " " +
    df['Summary']
)


# -----------------------------
# 4. TF-IDF Vectorization
# -----------------------------
vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

tfidf_matrix = vectorizer.fit_transform(df['combined_text'])


# -----------------------------
# 5. Recommendation Function
# -----------------------------
def recommend_products(user_query, top_n=5):
    query_vec = vectorizer.transform([user_query])
    similarity_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    df['similarity'] = similarity_scores

    # Filter relevant products
    filtered = df[df['similarity'] > 0.1]

    if filtered.empty:
        return "No relevant products found."

    # Aggregate by product
    result = (
        filtered
        .groupby('ProductName')
        .agg(
            avg_rating=('Rate', 'mean'),
            avg_price=('Price', 'mean'),
            relevance=('similarity', 'mean'),
            review_count=('Rate', 'count')
        )
        .reset_index()
    )

    # Final ranking logic
    result = result.sort_values(
        by=['relevance', 'avg_rating', 'review_count'],
        ascending=False
    )

    return result.head(top_n)


# -----------------------------
# 6. User Input Loop
# -----------------------------
if __name__ == "__main__":
    print("🔍 Product Recommendation System")
    print("Type 'exit' to quit\n")

    while True:
        query = input("Enter product name: ")
        if query.lower() == 'exit':
            break

        recommendations = recommend_products(query)

        if isinstance(recommendations, str):
            print(recommendations)
        else:
            print("\nTop Recommended Products:\n")
            for idx, row in recommendations.iterrows():
                print(f"🛒 {row['ProductName']}")
                print(f"⭐ Rating: {row['avg_rating']:.1f}")
                print(f"💰 Price: ₹{int(row['avg_price'])}")
                print(f"📝 Reviews: {row['review_count']}")
                print("-" * 50)
