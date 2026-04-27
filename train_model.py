import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

df = pd.read_csv("netflix_titles.csv")

# Feature engineering
df = df.dropna(subset=["rating", "duration", "listed_in", "country"])
df["is_movie"] = (df["type"] == "Movie").astype(int)
df["runtime"] = df["duration"].str.extract(r"(\d+)").astype(float)
df["genre"] = df["listed_in"].str.split(",").str[0].str.strip()
df["country"] = df["country"].str.split(",").str[0].str.strip()

# Target: "Hit" if rating is TV-MA or TV-14 (proxy for popularity)
df["success"] = df["rating"].isin(["TV-MA", "TV-14"]).astype(int)

# Encode categoricals
le_genre = LabelEncoder()
le_country = LabelEncoder()
df["genre_enc"] = le_genre.fit_transform(df["genre"])
df["country_enc"] = le_country.fit_transform(df["country"])

features = ["is_movie", "runtime", "genre_enc", "country_enc"]
X = df[features].fillna(0)
y = df["success"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

with open("model.pkl", "wb") as f:
    pickle.dump((model, le_genre, le_country, le_genre.classes_, le_country.classes_), f)

print(f"Model accuracy: {model.score(X_test, y_test):.2f}")