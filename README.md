# Netflix: Movie vs TV Show Classification

Can we predict whether a Netflix title is a **Movie** or a **TV Show** from its content (genre, country, release year and description)? This project builds and compares classifiers, and focuses on finding and removing **data leakage** so the results are honest.

## Dataset

- **Source:** [Netflix Movies and TV Shows (Kaggle)](https://www.kaggle.com/datasets/shivamb/netflix-shows)
- **Size:** 8,807 titles (6,131 Movies and 2,676 TV Shows, so about 70% are Movies)
- **Split:** 80% train and 20% test (1,762 test titles: 1,227 Movies and 535 TV Shows)

> **Download `netflix_titles.csv` from Kaggle and place it at `data/netflix_titles.csv`.**
> The data file is not included in this repository.

## Key findings

- **`duration` leaks the answer.** It is in minutes for movies and seasons for shows, so it alone gives **99.9%** accuracy. It is excluded.
- **Genre names leak the label.** Netflix uses separate genre lists for movies and shows ("Dramas" vs "TV Dramas"). Filtering by keyword still gave **94.4%** accuracy from a simple rule, so genres were normalized and only genres shared by both types are kept.
- **Having a director listed predicts the type almost by itself** (95.3% accuracy). Netflix rarely lists directors for shows, so this is a catalog artifact. It is reported as a separate tier and not as real content signal.

## Approach

1. Quick EDA of types, genres, countries and release years
2. Removed leaking columns and normalized genres
3. Built feature tiers: **content-only**, **content + metadata**, and **description text (TF-IDF)**
4. Compared a dummy baseline, Logistic Regression, Random Forest and Hist Gradient Boosting
5. Evaluated with **5-fold cross-validation** and a held-out test set, using balanced accuracy and ROC-AUC because the classes are imbalanced
6. Error analysis with a classification report and confusion matrix

## Results (held-out test set)

| Tier | Model | Accuracy | Balanced accuracy | ROC-AUC |
|---|---|---|---|---|
| Baseline | Dummy | 69.6% | 50.0% | 0.500 |
| Content-only | Logistic Regression | 69.9% | 70.3% | 0.783 |
| Content-only | Random Forest | 81.0% | 73.6% | 0.865 |
| Content-only | Hist Gradient Boosting | 81.3% | 74.1% | 0.871 |
| Description text only (TF-IDF) | Logistic Regression | 73.7% | 70.5% | 0.767 |
| **Content + description text** | Logistic Regression | 77.8% | **76.1%** | **0.838** |
| Content + metadata (incl. director) | Random Forest | 95.4% | 93.8% | 0.978 |
| Content + metadata + text | Logistic Regression | 95.1% | 93.8% | 0.970 |

- The honest content-only scores are about **70-76% balanced accuracy**. The 94-95% scores come from the director artifact, not from understanding the content.
- Adding the description text to a linear model raised balanced accuracy from 70.3% to **76.1%**.
- Tree-based content-only models reached a higher ROC-AUC (0.87) than the content + text Logistic Regression (0.84). Adding text to the tree models is a natural next step.

## Limitations

- The data comes from a single Kaggle snapshot, and the genre and director conventions are specific to Netflix's catalog.
- The model separates titles by catalog conventions, so it should not be read as understanding what makes a movie different from a show.

## How to Run

1. Clone this repository.
2. Create a `data` folder and place `netflix_titles.csv` inside it (download it from the Kaggle link above).
3. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
4. Open the notebook and run **Kernel > Restart & Run All**.

## Tech Stack

Python, Pandas, NumPy, Scikit-learn (TF-IDF, Logistic Regression, Random Forest, Hist Gradient Boosting), Matplotlib, Jupyter Notebook

## Author

**Pothamsetty Suresh Babu**
Email: pothamsuresh02@gmail.com
