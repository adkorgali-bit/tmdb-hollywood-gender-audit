import pandas as pd
import numpy as np
import json
import gender_guesser.detector as gender
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

# Reconstruct the same 70/15/15 split as before (random_state=42)
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")
detector = gender.Detector()

df = pd.merge(movies, credits, left_on="id", right_on="movie_id", how="left", validate="one_to_one")
df = df.drop(columns=["movie_id", "title_y"]).rename(columns={"title_x": "title"})
df = df.where(pd.notnull(df), None)

for col in ["crew", "genres"]:
    df[f"p_{col}"] = df[col].apply(lambda x: json.loads(x) if isinstance(x, str) else [])

def extract_director(records):
    matches = [(item.get("gender", 0), item.get("name", "")) for item in records if item.get("job") == "Director"]
    return matches[0] if matches else (0, "")

def check_g(d_gen_name):
    code, name = d_gen_name
    if code == 0 and name != "":
        find_g = detector.get_gender(name.split()[0])
        if find_g in ("male", "mostly_male"):
            code = 2
        elif find_g in ("female", "mostly_female"):
            code = 1
    return code

df["all_gen_crew"] = df["p_crew"].apply(extract_director).apply(check_g)
df["movie_des"] = df["tagline"].fillna("").str.strip() + " " + df["overview"].fillna("").str.strip()

df["has_budget"] = (df["budget"] > 0).astype(float)
df["has_revenue"] = (df["revenue"] > 0).astype(float)
for col in ["budget", "revenue", "popularity", "vote_count"]:
    df[col] = np.log1p(df[col])

df["runtime"] = df["runtime"].replace(0, np.nan).fillna(df["runtime"].median())
genre_categories = df["p_genres"].apply(lambda items: [d["name"] for d in items]).str.join("|").str.get_dummies().astype(float)
df = pd.concat([df, genre_categories], axis=1)

df_clean = df[df["all_gen_crew"].isin([1, 2])].copy()
df_clean["target"] = (df_clean["all_gen_crew"] == 1).astype(int)

train_df, temp_df = train_test_split(df_clean, test_size=0.30, random_state=42, stratify=df_clean["target"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["target"])

num_cols = ["budget", "revenue", "popularity", "vote_count", "vote_average", "runtime", "has_budget", "has_revenue"]
genre_cols = list(genre_categories.columns)

scaler = StandardScaler()
X_tab_train = np.hstack([scaler.fit_transform(train_df[num_cols]), train_df[genre_cols].values])
X_tab_test  = np.hstack([scaler.transform(test_df[num_cols]),     test_df[genre_cols].values])
y_train, y_test = train_df["target"].values, test_df["target"].values

# Test whether combining text + numbers actually analyzes the data better than using just one type of data on the exact same 702 test movies

# Option 1: Tabular-Only Model (Budget, Revenue, Genres)
tab_clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
tab_clf.fit(X_tab_train, y_train)
tab_probs = tab_clf.predict_proba(X_tab_test)[:, 1]
tab_preds = tab_clf.predict(X_tab_test)

# Option 2: Text-Only Model (Tagline + Overview)
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
X_txt_train = tfidf.fit_transform(train_df["movie_des"])
X_txt_test  = tfidf.transform(test_df["movie_des"])

txt_clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
txt_clf.fit(X_txt_train, y_train)
txt_probs = txt_clf.predict_proba(X_txt_test)[:, 1]
txt_preds = txt_clf.predict(X_txt_test)

# 3. Load the Multimodal neural network results from previous analyses to compare all three side-by-side
multi_df = pd.read_csv("test_audit_results.csv")
multi_probs = multi_df["prob_female_dir"].values
multi_preds = multi_df["pred_label"].values

# Compare All Three options Side-by-Side
results = pd.DataFrame([
    {
        "Model": "1. Tabular-Only (Metadata + Genres)",
        "ROC-AUC": roc_auc_score(y_test, tab_probs),
        "Female Precision": precision_score(y_test, tab_preds, pos_label=1),
        "Female Recall": recall_score(y_test, tab_preds, pos_label=1),
        "Female F1": f1_score(y_test, tab_preds, pos_label=1),
    },
    {
        "Model": "2. Text-Only (Tagline + Overview)",
        "ROC-AUC": roc_auc_score(y_test, txt_probs),
        "Female Precision": precision_score(y_test, txt_preds, pos_label=1),
        "Female Recall": recall_score(y_test, txt_preds, pos_label=1),
        "Female F1": f1_score(y_test, txt_preds, pos_label=1),
    },
    {
        "Model": "3. Multimodal (DistilBERT + MLP)",
        "ROC-AUC": roc_auc_score(y_test, multi_probs),
        "Female Precision": precision_score(y_test, multi_preds, pos_label=1),
        "Female Recall": recall_score(y_test, multi_preds, pos_label=1),
        "Female F1": f1_score(y_test, multi_preds, pos_label=1),
    },
])

print("\n--- MODALITY ABLATION STUDY (BLIND TEST SET, N=702) ---")
print(results.to_string(index=False))

# WHAT THE ABLATION NUMBERS MEAN:
# - Tabular-Only (ROC-AUC 0.672, Female F1 0.188): Catches 58% of female directors by guessing low-budget dramas,
#   but gets lots of false alarms (only 11% precision).
# - Text-Only (ROC-AUC 0.659, Female F1 0.147): Plot words alone miss most female directors (only 16% recall).
# - Multimodal (ROC-AUC 0.729, Female F1 0.284): Combining text + numbers beats both single models on ROC-AUC and F1,
#   and nearly doubles Female Precision (21%)—proving both plot themes and production budgets carry gender signals.


# Find which numbers/genres and plot words pushed predictions toward "Female Director" (positive weights)
feature_names = num_cols + genre_cols
top_tab_idx = np.argsort(tab_clf.coef_[0])[-8:][::-1]
print("\n- TOP TABULAR PREDICTORS FOR FEMALE DIRECTOR -")
for idx in top_tab_idx:
    print(f"{feature_names[idx]:<20} weight: {tab_clf.coef_[0][idx]:+.4f}")

vocab = np.array(tfidf.get_feature_names_out())
top_txt_idx = np.argsort(txt_clf.coef_[0])[-10:][::-1]
print("\n- TOP TEXT N-GRAMS FOR FEMALE DIRECTOR -")
for idx in top_txt_idx:
    print(f"{vocab[idx]:<20} weight: {txt_clf.coef_[0][idx]:+.4f}")

# WHAT THE TOP PREDICTORS MEAN:
# - Top genres: Romance (+0.58), Documentary (+0.49), Drama (+0.42), and Music (+0.35) strongly correlate with female directors.
# - Top words: Words like "mother" (+2.96), "female" (+2.87), "girls" (+2.17), and "bridget" show that female-directed films
#   disproportionately center on women and family stories (while "po" comes from Kung Fu Panda, directed by Jennifer Yuh Nelson).