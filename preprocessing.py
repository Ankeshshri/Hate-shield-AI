import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download necessary NLTK data (run once)
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('punkt_tab')


# Load dataset
df = pd.read_csv("cleaned_dataset.csv")

# Drop unnecessary ID column
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# Function: Clean text
def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r"http\S+|www.\S+", "", text)  # remove URLs
    text = re.sub(r"@\w+", "", text)  # remove @mentions
    text = re.sub(r"#\w+", "", text)  # remove hashtags
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    text = re.sub(r"\d+", "", text)  # remove numbers
    text = text.strip()
    return text

# Apply the cleaning function
df["clean_tweet"] = df["tweet"].apply(clean_text)

# Stopwords
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Function: Tokenization + Stopword removal + Lemmatization
def preprocess_tokens(text):
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

# Apply text preprocessing
df["processed_tweet"] = df["clean_tweet"].apply(preprocess_tokens)

# Save cleaned dataset
df.to_csv("cleaned_dataset.csv", index=False)

print("Preprocessing completed successfully!")
print(df.head())
