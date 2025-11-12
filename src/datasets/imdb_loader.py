import os
import pandas as pd

DATA_PATH = os.path.join("data", "raw", "imdb_50k.csv")

def load_imdb_raw():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Expected IMDb file at {DATA_PATH}. "
            "Please download it (see README)."
        )
    df = pd.read_csv(DATA_PATH)
    
    return df