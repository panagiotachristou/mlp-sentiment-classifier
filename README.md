# MLP Sentiment Classifier

A binary sentiment-analysis project that compares multilayer perceptron (MLP) classifiers trained on text representations of the Cornell Movie Review Polarity dataset.

The project uses 2,000 balanced movie reviews (1,000 negative and 1,000 positive) and evaluates TF-IDF/SVD features and pretrained Word2Vec centroid features.

## Project Notebook

The complete analysis is in [`3rd_exercise_MLP_Panagiota_Christou.ipynb`](3rd_exercise_MLP_Panagiota_Christou.ipynb). It includes:

- Dataset download and checksum verification
- Reproducible stratified train, validation, and test splits
- Text normalization and negation handling
- TF-IDF unigram/bigram extraction
- Truncated SVD dimensionality reduction
- Pretrained Word2Vec embedding coverage analysis
- Plain and IDF-weighted review centroids
- MLP hyperparameter evaluation
- Classification reports, confusion matrices, and result plots

## Dataset

The notebook downloads the Cornell Movie Review Polarity archive from:

```text
https://www.cs.cornell.edu/people/pabo/movie-review-data/review_polarity.tar.gz
```

The archive is stored in `data/review_polarity.tar.gz` and checked against a fixed SHA-256 checksum before use.

Each review is mapped to one of two labels:

| Label | Class |
|---:|---|
| 0 | Negative |
| 1 | Positive |

The sealed test set is created before model and feature-development decisions:

| Split | Reviews |
|---|---:|
| Training | 1,050 |
| Validation | 350 |
| Test | 600 |

A fixed random seed (`2026`) and stratified splitting are used to keep the experiment reproducible.

## Feature Representations

### TF-IDF + SVD

The notebook applies text normalization, then creates word unigram and bigram TF-IDF features:

- Minimum document frequency: 2
- Maximum vocabulary: 5,000 features
- Sublinear term frequency
- L2-normalized vectors
- No stop-word removal
- Truncated SVD with 500 components

The resulting matrices contain 1,050 training, 350 validation, and 600 test rows.

### Word2Vec Centroids

A pretrained `word2vec-google-news-300` model is downloaded and used to represent every review as a 300-dimensional vector.

Two centroid variants are evaluated:

1. Plain mean of the in-vocabulary token vectors
2. Mean weighted by document corpus IDF values

The custom tokenizer preserves negations and handles common contractions, possessives, hyphenated words, capitalization, and punctuation.

## Setup

Python 3 is required. It is strongly recommended to run the notebook in Google Colab or use a virtual environment.

Clone the repository:

```bash
git clone https://github.com/panagiotachristou/mlp-sentiment-classifier.git
cd mlp-sentiment-classifier
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with:

```powershell
.venv\Scripts\activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install jupyter
```

Then launch Jupyter:

```bash
jupyter notebook
```

Open `3rd_exercise_MLP_Panagiota_Christou.ipynb` and run the cells from top to bottom.

## Google Colab

Open the notebook directly in Google Colab:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/panagiotachristou/mlp-sentiment-classifier/blob/main/3rd_exercise_MLP_Panagiota_Christou.ipynb)

Colab is the environment used to build the notebook. It provides easy access to Jupyter, plotting, and the large pretrained Word2Vec model.

## Dependencies

The main packages are listed in [`requirements.txt`](requirements.txt):

- NumPy
- SciPy
- Pandas
- scikit-learn
- Matplotlib
- Gensim
- Seaborn
- PyTorch
- IPython

The notebook also installs additional packages for preprocessing and analysis, including NLTK, UMAP, spaCy, and spaCy lookups.

## Repository Structure

```text
.
├── 3rd_exercise_MLP_Panagiota_Christou.ipynb
├── README.md
└── requirements.txt
```

`data/` is created during notebook execution and contains the downloaded movie-review archive.

## Reproducibility Notes

- The dataset split uses `SEED = 2026`.
- The same seed is used where supported by scikit-learn and NumPy.
- The original archive checksum is verified before parsing.
- Duplicate review texts are checked before splitting.
- Validation and test matrices are transformed using only the training-fitted vectorizer or dimensionality-reduction model.
- The final test set is described as sealed until the model configuration is chosen.

## Author

Panagiota Christou
