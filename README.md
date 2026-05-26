# Airbnb Occupancy Rate & Revenue Prediction

Predicting **occupancy days** and **annual revenue** for Airbnb listings in New York City using machine learning. Built as part of the Data Science for Business course (GB-2336) at NYU Stern, Fall 2025.

## Business Problem

Airbnb hosts in NYC face a core challenge: maximizing occupancy and revenue while navigating strict short-term rental regulations. This project identifies the key factors driving listing performance and builds predictive models that help hosts make data-driven pricing and availability decisions.

**Two prediction tasks:**
- **Occupancy Prediction (Regression):** Predict the number of nights a listing is expected to be occupied per year
- **Revenue Prediction (Regression + Classification):** Predict annual revenue and classify listings likely to fall in the top 10% of earners

## Dataset

- **Source:** [Inside Airbnb](http://insideairbnb.com/) (New York City)
- **Size:** ~36,000 listings, 79 features (scraped August 2025)
- **After cleaning:** 11,059 active listings, 83 predictor columns

> **Note:** The raw dataset (`new_york_listings.csv`, ~77MB) is not included in this repo due to size. Download it from [Inside Airbnb - NYC](http://insideairbnb.com/get-the-data/).

## Methodology

### Data Preparation
- Removed leakage columns (review counts, review scores) to ensure the model generalizes to new listings
- KNN imputation for numeric features, mode-based filling for categorical flags
- Sentiment analysis on listing text fields (name, description, neighborhood overview, host about) using VADER
- Reduced 25 sentiment features to 5 compound scores
- One-hot encoded categorical variables (room type, property type, borough, host response time)

### Models Evaluated
| Model | Occupancy RMSE | Occupancy R² | Revenue RMSE | Revenue R² |
|-------|---------------|-------------|-------------|-----------|
| Linear Regression | 74.12 | 0.215 | $18,498 | 0.187 |
| Ridge Regression | 73.90 | 0.220 | $17,838 | 0.244 |
| Lasso Regression | 73.93 | 0.219 | $17,790 | 0.248 |
| Random Forest | 65.70 | 0.383 | $12,594 | 0.623 |
| Gradient Boosting | 66.99 | 0.359 | $12,929 | 0.603 |
| **XGBoost (Tuned)** | **64.14** | **0.412** | **$12,102** | **0.652** |
| CatBoost | 65.20 | 0.393 | $12,110 | 0.652 |
| Decision Tree | 69.73 | 0.305 | $13,887 | — |
| Ensemble (XGB+Cat+RF) | 64.21 | 0.411 | — | — |

**Best model: XGBoost** with hyperparameter tuning via RandomizedSearchCV.

### Classification (Top 10% Earners)
| Model | AUC |
|-------|-----|
| Logistic Regression | 0.762 |
| Decision Tree | 0.858 |
| SVC | 0.794 |
| Random Forest | 0.899 |
| **XGBoost** | **0.939** |

## Key Findings

### Top Drivers of Occupancy
1. **Superhost status** — strongest predictor of high occupancy
2. **Minimum nights requirement** — lower minimums lead to more bookings
3. **Room type** — hotel-style units perform best
4. **Host acceptance rate** — higher acceptance correlates with higher occupancy

### Top Drivers of Revenue
1. **Minimum nights** — shorter requirements enable more frequent booking cycles
2. **Location** — Manhattan and Greenwich Village attract premium pricing
3. **Accommodation capacity** — larger spaces (more beds/bedrooms) earn more

## Project Structure

```
.
├── README.md
├── notebooks/
│   └── airbnb_occupancy_revenue_prediction.ipynb   # Full analysis notebook
├── src/
│   └── airbnb_occupancy_revenue_prediction.py      # Python script version
├── reports/
│   └── project_report.pdf                          # Final project report
└── .gitignore
```

## Tech Stack

- **Python** (Pandas, NumPy, Matplotlib, Seaborn)
- **Scikit-learn** (Linear/Ridge/Lasso Regression, Random Forest, Decision Tree, SVM)
- **XGBoost**, **CatBoost** (Gradient Boosting)
- **NLTK / VADER** (Sentiment Analysis)
- **Google Colab** (Development Environment)

## Team

- Sean Coyne
- Charles Greenstein
- Prathamesh Kandpal
- Rithujaa Rajendrakumar

*NYU Stern — Data Science and AI for Business (GB-2336, Section 10) — Fall 2025*
