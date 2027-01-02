
import re
<<<<<<< HEAD
=======
import yaml
>>>>>>> a26be4fe2981d5c483fdbc6b76c4a3d655bac435
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

<<<<<<< HEAD
INPUT_FILE = ROOT / "data/raw/tickets.csv"
OUTPUT_DIR = ROOT / "data/processed"

RANDOM_STATE = 42
TEST_SIZE = 0.2


=======
with open(ROOT / "params.yaml") as f:
    params = yaml.safe_load(f)

INPUT_FILE = ROOT / "data/raw/tickets.csv"
OUTPUT_DIR = ROOT / "data/processed"

>>>>>>> a26be4fe2981d5c483fdbc6b76c4a3d655bac435
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

<<<<<<< HEAD

=======
>>>>>>> a26be4fe2981d5c483fdbc6b76c4a3d655bac435
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    df["text"] = (
        df["subject"].fillna("") + " " +
        df["description"].fillna("")
    ).apply(clean_text)

    df = df[["ticket_id", "text", "queue"]]
    df = df.dropna()
    df = df.drop_duplicates(subset=["ticket_id"])

<<<<<<< HEAD
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
=======
    config = params["preprocess"]

    train_df, test_df = train_test_split(
        df,
        test_size=config["test_size"],
        random_state=config["random_state"],
>>>>>>> a26be4fe2981d5c483fdbc6b76c4a3d655bac435
        stratify=df["queue"]
    )

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("Preprocessing completed")
    print("Total records:", len(df))
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
<<<<<<< HEAD
    print("\nTraining distribution:")
    print(train_df["queue"].value_counts())

=======
>>>>>>> a26be4fe2981d5c483fdbc6b76c4a3d655bac435

if __name__ == "__main__":
    main()
