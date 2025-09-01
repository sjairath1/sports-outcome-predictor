# Sports-Lite Predictor

A simple Streamlit application for predicting sports game outcomes using machine learning. The app uses Elo ratings, recent form, rest days, and betting odds to predict home team win probabilities.

## Features

- **Upload/Update**: Import game data via CSV files
- **Train**: Build and train machine learning models with time-based cross-validation
- **Predict**: Make predictions for upcoming games
- **Games Dashboard**: View recent games with prediction accuracy

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the application**:
   ```bash
   streamlit run app.py
   ```

3. **Open your browser** and navigate to the URL shown in the terminal (usually `http://localhost:8501`)

## CSV Format

The app expects CSV files with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `date` | TEXT | Game date (YYYY-MM-DD format) |
| `home_team` | TEXT | Home team name |
| `away_team` | TEXT | Away team name |
| `home_score` | INTEGER | Home team score (NULL for future games) |
| `away_score` | INTEGER | Away team score (NULL for future games) |
| `home_odds` | REAL | Home team betting odds |
| `away_odds` | REAL | Away team betting odds |

### Sample CSV
```csv
date,home_team,away_team,home_score,away_score,home_odds,away_odds
2024-01-01,Team A,Team B,2,1,1.85,2.05
2024-01-03,Team C,Team A,0,2,2.10,1.75
2024-01-05,Team B,Team C,1,1,1.95,1.90
```

## Usage

### 1. Upload Data
- Go to the "Upload/Update" page
- Upload a CSV file with your game data
- Click "Commit to Database" to save the data

### 2. Train Model
- Navigate to the "Train" page
- Click "Train Model" to build features and train a logistic regression model
- View cross-validation results (AUC and Brier scores)
- See feature importance rankings

### 3. Make Predictions
- Go to the "Predict" page
- Select home and away teams
- Optionally include betting odds
- Click "Get Prediction" to see win probabilities

### 4. View Results
- Check the "Games" page to see recent games with predictions
- Compare predicted vs actual outcomes
- View prediction accuracy metrics

## Model Features

The prediction model uses the following features:

- **Elo Diff**: Difference in Elo ratings between teams
- **Form5 Diff**: Difference in recent form (last 5 games win percentage)
- **Rest Diff**: Difference in rest days since last game
- **Home Adv**: Home field advantage constant
- **Odds Implied Diff**: Difference in implied probabilities from betting odds

## Technical Details

- **Database**: SQLite (`sports.db`)
- **Model**: Logistic Regression with standardized features
- **Cross-validation**: Time-based 5-fold split
- **Feature Engineering**: Rolling Elo ratings, form calculations, rest days
- **Model Storage**: Joblib format with metadata JSON

## File Structure

```
sports-lite/
├── app.py              # Main Streamlit application
├── features.py         # Feature engineering functions
├── model.py            # Machine learning model functions
├── store.py            # Database helper functions
├── sample.csv          # Example data file
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Dependencies

- `streamlit`: Web application framework
- `pandas`: Data manipulation
- `scikit-learn`: Machine learning
- `joblib`: Model persistence
- `numpy`: Numerical computing
- `sqlite3`: Database operations

## Notes

- The app automatically creates a `models/` directory to store trained models
- All predictions use only historical data available at the time of the game
- The model is retrained on all available data when you click "Train Model"
- Cross-validation ensures no data leakage by using time-based splits
