# 🍽️ Zomato Bangalore Restaurant Analysis

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=flat-square&logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557C?style=flat-square)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12%2B-4C72B0?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

> A full **Exploratory Data Analysis (EDA)** of the [Zomato Bangalore Restaurants](https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants) dataset — revealing patterns in ratings, cuisines, locations, pricing, and more.

---

## 📑 Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Visualisations](#visualisations)
- [Key Insights](#key-insights)
- [Deploy to GitHub](#deploy-to-github)
- [License](#license)

---

## Project Overview

This project answers questions like:
- Which areas of Bangalore have the most restaurants?
- What cuisines dominate the city?
- How are restaurants distributed by rating and cost?
- What percentage offer online ordering or table booking?
- Is there a correlation between cost and rating?

---

## Dataset

| Field | Details |
|---|---|
| **Source** | Kaggle – Zomato Bangalore Restaurants |
| **URL** | https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants |
| **File** | `zomato.csv` (~51k rows) |
| **Key columns** | `name`, `location`, `cuisines`, `rating`, `cost_for_two`, `votes`, `online_order`, `book_table`, `rest_type` |

---

## Project Structure

```
zomato-bangalore-analysis/
├── zomato.csv                  ← dataset (download from Kaggle)
├── zomato_eda.py               ← standalone Python script (all 10 charts)
├── zomato_analysis.ipynb       ← interactive Jupyter notebook
├── requirements.txt
├── plots/                      ← auto-generated PNG charts
│   ├── 01_rating_distribution.png
│   ├── 02_top_locations.png
│   ├── 03_top_cuisines.png
│   ├── 04_service_features.png
│   ├── 05_cost_distribution.png
│   ├── 06_rating_vs_cost.png
│   ├── 07_avg_rating_by_location.png
│   ├── 08_restaurant_types.png
│   ├── 09_top_voted_restaurants.png
│   └── 10_correlation_heatmap.png
└── README.md
```

---

## Setup & Installation

### Step 1 — Clone the repository
```bash
git clone https://github.com/<your-username>/zomato-bangalore-analysis.git
cd zomato-bangalore-analysis
```

### Step 2 — Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Download the dataset

**Option A — Kaggle CLI**
```bash
pip install kaggle
kaggle datasets download -d himanshupoddar/zomato-bangalore-restaurants
unzip zomato-bangalore-restaurants.zip
```

**Option B — Manual**  
Visit the [Kaggle page](https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants), download `zomato.csv`, and place it in the project root.

---

## How to Run

### Option A — Python script (generates all 10 plots instantly)
```bash
python zomato_eda.py
```
Charts are saved to `./plots/`.

### Option B — Jupyter Notebook (interactive, step-by-step)
```bash
jupyter notebook zomato_analysis.ipynb
```
Run each cell sequentially. The notebook mirrors the script with inline visualisations and markdown commentary.

---

## Visualisations

| # | Chart | Description |
|---|---|---|
| 1 | **Rating Distribution** | Histogram + bucketed bar chart of restaurant ratings |
| 2 | **Top 15 Locations** | Areas with the highest restaurant count |
| 3 | **Top 15 Cuisines** | Most-served cuisines (multi-label exploded) |
| 4 | **Service Features** | Donut charts — online ordering & table booking availability |
| 5 | **Cost Distribution** | Cost-for-two histogram + cost-bucket bar chart |
| 6 | **Rating vs Cost** | Scatter plot coloured by vote count |
| 7 | **Avg Rating by Location** | Top areas by average rating (min 50 restaurants) |
| 8 | **Restaurant Types** | Breakdown by dining format (Quick Bites, Casual Dining, etc.) |
| 9 | **Top 20 Most-Voted** | Horizontal bar chart of most-reviewed restaurants |
| 10 | **Correlation Heatmap** | Lower-triangle heatmap of numeric features |

---

## Key Insights

> Numbers are indicative; run the script on your downloaded dataset for exact figures.

- 🏙️ **BTM, Koramangala, and Indiranagar** consistently rank as the top restaurant hubs.
- ⭐ The **average rating** sits around **3.7 / 5**, with the majority of restaurants scoring between 3.5 and 4.0.
- 🍛 **North Indian** and **Chinese** cuisines are the most prevalent across the city.
- 📱 Roughly **two-thirds** of restaurants support online ordering, but only ~**25%** offer table booking.
- 💰 The most common price point is **₹200–₹600 for two**, reflecting a strong mid-market segment.
- 📊 Rating and cost show a **weak positive correlation** — more expensive restaurants tend to rate slightly higher, but there are many affordable hidden gems.

---

## Deploy to GitHub

```bash
# 1. Initialise git (if not already done)
git init

# 2. Add all files
git add .

# 3. Commit
git commit -m "feat: initial Zomato Bangalore EDA"

# 4. Create the repo on GitHub (via gh CLI or the website), then push
git remote add origin https://github.com/<your-username>/zomato-bangalore-analysis.git
git branch -M main
git push -u origin main
```

> **Tip:** Add `zomato.csv` to `.gitignore` if the file is large (>25 MB), since GitHub limits individual file sizes. Link to the Kaggle download in the README instead.

---

## License

MIT © 2024 — feel free to fork, adapt, and share.
