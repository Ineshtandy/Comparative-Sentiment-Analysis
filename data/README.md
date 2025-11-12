# Data

This project uses the "IMDb Dataset of 50K Movie Reviews" from Kaggle.

Expected layout:

- `data/raw/imdb_50k.csv` : Original 50k labeled reviews (review, sentiment).
- `data/processed/`       : Tokenized, indexed, and padded datasets produced by preprocessing scripts.

To (re)download:
- Use Kaggle UI, download zip, extract the csv file and store in raw folder