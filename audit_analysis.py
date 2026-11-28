import pandas as pd
import numpy as np

# Load the saved test predictions to see what patterns the model used
dfH = pd.read_csv("test_audit_results.csv")

# Undo log1p so budgets are in real US dollars again
dfH["real_budget"] = np.expm1(dfH["budget"])

# Label each movie based on whether the model got it right or wrong
conditions = [
    (dfH["target"] == 1) & (dfH["pred_label"] == 1),
    (dfH["target"] == 0) & (dfH["pred_label"] == 1),
    (dfH["target"] == 0) & (dfH["pred_label"] == 0),
    (dfH["target"] == 1) & (dfH["pred_label"] == 0),
]
quadrant_names = [
    "True Positive (Female -> Female)",
    "False Positive (Male -> Female)",
    "True Negative (Male -> Male)",
    "False Negative (Female -> Male)",
]
dfH["quadrant"] = np.select(conditions, quadrant_names, default="Unknown")

# Calculate the percentage of movies in each group that are Romance, Drama, Action, or have a reported budget
genre_audit = dfH.groupby("quadrant").agg(
    count=("target", "count"),
    avg_prob_female=("prob_female_dir", "mean"),
    pct_has_budget=("has_budget", "mean"),
    pct_romance=("Romance", "mean"),
    pct_drama=("Drama", "mean"),
    pct_action=("Action", "mean"),
)

# Find the median dollar budget ONLY among movies that actually reported a budget (> $0)
budget_audit = (
    dfH[dfH["has_budget"] == 1]
    .groupby("quadrant")["real_budget"]
    .median()
    .rename("median_budget_usd")
)

# Combine and display cleanly
audit_summary = genre_audit.join(budget_audit)
print("\n--- QUANTITATIVE PROXY & ERROR AUDIT ---")
print(audit_summary.to_string())

# WHAT THESE AUDIT NUMBERS MEAN:
# - Budget gap: Female-directed films caught by the model had a $10M median budget (and 59% had no reported budget at all),
#   while Male-directed films had a $25M median budget.
# - Why the model misses some women (False Negatives): The 28 female directors predicted as Male had a higher median budget ($18M)
#   and included Action movies (10.7%), showing the model associates big budgets and Action with men.
# - Genre gap: 0% of caught female-directed films were Action, while 59% were Drama and 36% were Romance.
# - Top 5 False Positives: Male-directed movies like "Mystic Pizza" and "Joy" got >91% female probability because they have
#   lower/unreported budgets, are Dramas/Comedies, and focus on mothers, daughters, and women's lives.

# Print the top 5 highest-confidence False Positives (Male movies mistaken for Female)
print("\n--- TOP 5 FALSE POSITIVES (Highest Female Probability) ---")
fp_top = dfH[dfH["quadrant"] == "False Positive (Male -> Female)"].sort_values(
    by="prob_female_dir", ascending=False
)
print(
    fp_top[["title", "prob_female_dir", "real_budget", "all_genre", "movie_des"]]
    .head(5)
    .to_string(index=False)
)