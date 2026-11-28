import pandas as pd
import json
import gender_guesser.detector as gender
import platform
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight




# Load from a local file path
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")
detector = gender.Detector()


# View the first 5 rows
#print(movies.head())
#print(credits.head()

#merge the two datasets using "id", and validating one_to_one to avoid row duplicates
df = pd.merge(
    movies, 
    credits, 
    left_on="id", 
    right_on="movie_id", 
    how="left",
    validate="one_to_one"
)

 
#print(df.columns) 
#drop unneccessary columns for simplicity
df = df.drop(columns = ["movie_id", "title_y"])
#print(df.columns) 

#rename title column for simplicity
df = df.rename(columns={
    'title_x': 'title'
})

print(df.columns) 

#assign None to NaNs to work easier with data 
df = df.where(pd.notnull(df), None)

cols_to_parse = ["crew", "cast", "genres"]

#parsing the columns with text inputs
#turns string inputs into lists for the program to search through
#creates new p_ columns to not lose the original data
#creates an empty list if the data is None
for col in cols_to_parse:
    df[f"p_{col}"] = df[col].apply(lambda x: json.loads(x) if isinstance(x, str) else [])


#extracts the name and the gender of data points which the assigned role is equal to job
#if there is no role assigned, extracts the name and gender of the first element in the list
def extract_target(records, role=None):
    if role is not None:
        store_g = [
            (item.get("gender", 0), item.get("name", ""))
            for item in records
            if item.get("job") == role
        ]
        return store_g[0] if store_g else (0, "")
    else:
        if records:
            first_record = records[0]
            return (first_record.get("gender", 0), first_record.get("name", ""))
        return (0, "")  


#extracts genders and names of directors in p_crew
df["d_gen_name"] = df["p_crew"].apply(extract_target, role="Director")
#extracts genders and names of cast in p_cast
df["c_gen_name"] = df["p_cast"].apply(extract_target)


#counts gender numbers before assigning gender by names to compare 
#print(df["d_gen_name"].str[0].value_counts())
#print(df["c_gen_name"].str[0].value_counts())

#if the cast or director doesn't have an assigned gender, it uses the library gender_guesser
#to guess their gender based on their first name 
def check_g(d_gen_name): 
    code, name = d_gen_name
    if code == 0 and name != "":
        first_name = name.split()[0]
        find_g = detector.get_gender(first_name)
        if(find_g == "male" or find_g == "mostly_male"):
            code = 2
        elif (find_g == "female" or find_g == "mostly_female"):
            code = 1
        else:
            code = 0
    
    return code 

df["all_gen_crew"] = df["d_gen_name"].apply(check_g)
df["all_gen_cast"] = df["c_gen_name"].apply(check_g)

#cleans up tagline and overview data columns
df["tagline"] =  df["tagline"].fillna("").str.strip()
df["overview"] =  df["overview"].fillna("").str.strip()
#combines the two columns above into one movie_des column
df["movie_des"] =  df["tagline"] + " " + df["overview"]

#to ensure the movie_des doesn't include any NaNs and is ready to analyze
#print(df["movie_des"].isna().sum())

#counts gender numbers after assigning genders based on the names 
#print(df["all_gen_crew"].value_counts())
#print(df["all_gen_cast"].value_counts())

#creates binary labels for the two columns below
#so the neural network can distinguish between a missing data and a low budget/revenue
df["has_budget"] = (df["budget"] > 0).astype(float)
df["has_revenue"] = (df["revenue"] > 0).astype(float)

#converts huge numbers into a manageable range since the columns tend to be skewed and have outliers
skewed_cols = ["budget", "revenue", "popularity", "vote_count"]
for col in skewed_cols:
    df[col] = np.log1p(df[col])

#replaces the 0 runtime data with the median runtime of all data to reduce data leakage 
df["runtime"] = df["runtime"].replace(0, np.nan)
df["runtime"] = df["runtime"].fillna(df["runtime"].median())

#to ensure one movie is labeled as all the genres it belongs to 
df["all_genre"] = df["p_genres"].apply(lambda items: [d["name"] for d in items])
genre_categories = df["all_genre"].str.join("|").str.get_dummies().astype(float)



#adds the genre categories to the data frame
df = pd.concat([df, genre_categories], axis=1)



# The number of unique ids in df is equal to the length of df, showing that there 
# are no duplicates of data, or any lost data while merging  
#print(len(df))
#print(df.nunique())


#Keeps only known binary director genders (2 = Male -> 0, 1 = Female -> 1)
df_clean = df[df["all_gen_crew"].isin([1, 2])].copy()
df_clean["target"] = (df_clean["all_gen_crew"] == 1).astype(int)

# splits the data for testing and training 
# 30% for testing, 70% for training
train_df, temp_df = train_test_split(
    df_clean,
    test_size=0.30,
    random_state=42,
    #used to ensure each stratified data has the same percentage of female directors
    stratify=df_clean["target"]
)

#splits the 30% of data kept for testing into two 
# 15% for validation, 15% for final testing 
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    #used to ensure each stratified data has the same percentage of female directors
    stratify=temp_df["target"]
)

num_cols = ["budget", "revenue", "popularity", "vote_count", "vote_average", "runtime", "has_budget", "has_revenue"]
genre_cols = list(genre_categories.columns)

# rescaling continuous features to have mean of 0 and standard deviation of 1, to avoid overpowering
scaler = StandardScaler()
#computes mean and standard deviation for the training data
X_num_train = scaler.fit_transform(train_df[num_cols])
#transforms the mean and standard deviation for the training data to test and validation data
X_num_val   = scaler.transform(val_df[num_cols])
X_num_test  = scaler.transform(test_df[num_cols])

#adds the numeric features side by side and ensures data has the precision a Pytorch tensor expects
X_tab_train = np.hstack([X_num_train, train_df[genre_cols].values]).astype(np.float32)
X_tab_val   = np.hstack([X_num_val,   val_df[genre_cols].values]).astype(np.float32)
X_tab_test  = np.hstack([X_num_test,  test_df[genre_cols].values]).astype(np.float32)

# Prepares the text, numbers, and gender labels so PyTorch can read them one movie at a time
class MultimodalMovieDataset(Dataset):
    def __init__(self, texts, tab_features, labels, tokenizer, max_len=128):
        self.texts = list(texts)
        self.tab_features = torch.tensor(tab_features, dtype=torch.float32)
        self.labels = torch.tensor(labels.values, dtype=torch.long)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        # Tells PyTorch how many total movies are in this split
        return len(self.labels)

    def __getitem__(self, idx):
        # Turns the movie description into word IDs and ensures that every movie is 128 tokens
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),           # The word ID numbers
            'attention_mask': encoding['attention_mask'].squeeze(0), # 1 = real word, 0 = empty padding
            'tabular': self.tab_features[idx],                       # Scaled numbers + genre categories
            'label': self.labels[idx]                                # 0 = Male director, 1 = Female director
        }

# Load DistilBERT's word dictionary and create datasets for train, val, and test
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

train_dataset = MultimodalMovieDataset(train_df["movie_des"], X_tab_train, train_df["target"], tokenizer)
val_dataset   = MultimodalMovieDataset(val_df["movie_des"],   X_tab_val,   val_df["target"],   tokenizer)
test_dataset  = MultimodalMovieDataset(test_df["movie_des"],  X_tab_test,  test_df["target"],  tokenizer)

# Group movies into batches of 32; shuffle training data so the model doesn't memorize by row order but recognizes patterns
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False)

# Neural network that reads both the text input and the numerical inputs at the same time
class MultimodalMovieClassifier(nn.Module):
    def __init__(self, num_tab_features, num_classes=2):
        super().__init__()
        #text: reads the plot and tagline
        self.text_encoder = AutoModel.from_pretrained("distilbert-base-uncased")
        
        #tabular: compresses budget, runtime, and genres into 32 features
        self.tab_net = nn.Sequential(
            nn.Linear(num_tab_features, 32),
            nn.ReLU(),
            nn.Dropout(0.2) # Randomly turns off 20% of neurons during training to prevent memorization
        )
        
        # Combined classifier: joins the 768 text features + 32 tabular features (800 total) to predict gender
        self.classifier = nn.Sequential(
            nn.Linear(768 + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            # Outputs 2 scores: one for Male (0), one for Female (1)
            nn.Linear(128, num_classes) 
        )

    def forward(self, input_ids, attention_mask, tabular):
        text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = text_out.last_hidden_state[:, 0, :]      # Grabs the overall summary vector of the text
        tab_embedding = self.tab_net(tabular)                    # Runs the tabular numbers through the small network
        fused = torch.cat((cls_embedding, tab_embedding), dim=1) # Glues text and tabular features side-by-side
        return self.classifier(fused)

# Use Mac GPU ("mps") if available so training runs faster
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = MultimodalMovieClassifier(num_tab_features=X_tab_train.shape[1], num_classes=2).to(device)

# Give extra penalty to missing female directors so the model can't lazily guess "Male" every time
class_weights = compute_class_weight(
    class_weight = 'balanced',
    classes=np.unique(train_df["target"]),
    y=train_df["target"]
)
weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

criterion = nn.CrossEntropyLoss(weight=weights_tensor)

# AdamW updates the weights slowly (lr=2e-5) so DistilBERT's existing English knowledge isn't ruined
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

from sklearn.metrics import f1_score, classification_report

epochs = 3
best_val_f1 = 0.0

# TRAINING THE MODEL 
for epoch in range(epochs):

    model.train() #Turns on Dropout for training
    total_train_loss = 0.0
    
    for batch in train_loader:
        optimizer.zero_grad() # Reset gradients from the last batch
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        tabular = batch['tabular'].to(device)
        labels = batch['label'].to(device)
        
        outputs = model(input_ids, attention_mask, tabular)  # Make predictions
        loss = criterion(outputs, labels)                    # Measure how wrong the predictions are
        
        loss.backward()  # Calculate how to adjust the weights
        optimizer.step() # Update the weights

        total_train_loss += loss.item()
        
    # VALIDATION  
    model.eval() # Turns off Dropout so predictions are consistent
    val_preds, val_targets = [], []
    
    with torch.no_grad(): # Turn off gradient tracking to save memory during testing
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            tabular = batch['tabular'].to(device)
            
            outputs = model(input_ids, attention_mask, tabular)
            preds = torch.argmax(outputs, dim=1)  # Pick whichever class got the higher score
            
            val_preds.extend(preds.cpu().numpy())
            val_targets.extend(batch['label'].numpy())
            
    val_f1 = f1_score(val_targets, val_preds, pos_label=1)
    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_train_loss/len(train_loader):.4f} | Val Female F1: {val_f1:.4f}")

import torch.nn.functional as F
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

#FINAL BLIND TEST 
model.eval()
test_preds, test_probs, test_targets = [], [], []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        tabular = batch['tabular'].to(device)
        
        outputs = model(input_ids, attention_mask, tabular)
        
        # Turn raw scores into a 0-to-1 probability of having a female director
        probs = F.softmax(outputs, dim=1)[:, 1]  
        preds = torch.argmax(outputs, dim=1)
        
        test_probs.extend(probs.cpu().numpy())
        test_preds.extend(preds.cpu().numpy())
        test_targets.extend(batch['label'].numpy())

print("\n--- FINAL BLIND TEST AUDIT ---")
print(classification_report(test_targets, test_preds, target_names=["Male (0)", "Female (1)"]))
print(f"ROC-AUC Score: {roc_auc_score(test_targets, test_probs):.4f}")
print("Confusion Matrix:\n", confusion_matrix(test_targets, test_preds))

# Save test predictions alongside movie info (safe because shuffle=False kept the exact row order)
test_results = test_df.copy()
test_results["pred_label"] = test_preds
test_results["prob_female_dir"] = test_probs
test_results.to_csv("test_audit_results.csv", index=False)

# INTERPRETATION OF TEST STATISTICS 
# - Support: Out of 702 test movies, 652 have male directors and only 50 (7.1%) have female directors.
# - Confusion Matrix:
#     569 = Male directors correctly predicted as Male
#     83  = Male directors mistakenly predicted as Female (usually lower-budget dramas)
#     28  = Female directors missed and predicted as Male (usually higher-budget movies)
#     22  = Female directors correctly caught (44% recall, way better than random guessing)
# - Female Precision (0.21): When the model guesses "Female", it is right 21% of the time (3x higher than the 7.1% base rate).
# - ROC-AUC (0.7291): Since 0.50 is a coin flip, 0.73 proves the model found real differences in budgets, genres, and plots between male- and female-directed films.


