"""
Prétraitement du texte (Partie 1).
- Minuscules
- Suppression des URLs
- Suppression des mentions @user et hashtags (on garde le mot du hashtag)
- Suppression des caractères spéciaux / ponctuation
- Suppression des stop words (anglais, car le dataset est majoritairement anglophone)
- Lemmatisation (WordNet)
"""
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

URL_RE = re.compile(r"http\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#")
SPECIAL_CHARS_RE = re.compile(r"[^a-zA-Z\s]")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub("", text)  # on garde le mot, on retire le symbole
    text = SPECIAL_CHARS_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()

    tokens = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    tokens = [LEMMATIZER.lemmatize(w) for w in tokens]
    return " ".join(tokens)


def main():
    df = pd.read_csv("data/raw/tweets_suspect.csv")
    df = df.drop_duplicates(subset=["message"]).reset_index(drop=True)

    df["clean_message"] = df["message"].apply(clean_text)
    df = df[df["clean_message"].str.len() > 0].reset_index(drop=True)

    df[["message", "clean_message", "label"]].to_csv(
        "data/processed/clean_tweets.csv", index=False
    )
    print(f"Prétraitement terminé : {len(df)} lignes conservées.")
    print(df[["message", "clean_message"]].head(5).to_string())


if __name__ == "__main__":
    main()
