import pandas as pd
import numpy as np
from typing import Dict, Tuple, List
from datetime import datetime, timedelta

def calculate_elo_ratings(games_df: pd.DataFrame, start_rating: int = 1500, k_factor: int = 20) -> Dict[str, float]:
    """
    Calculate Elo ratings for all teams based on historical games.
    Returns a dictionary mapping team names to their current Elo ratings.
    """
    elo_ratings = {}
    
    # Sort games by date
    games_sorted = games_df.sort_values('date').copy()
    
    for _, game in games_sorted.iterrows():
        home_team = game['home_team']
        away_team = game['away_team']
        home_score = game['home_score']
        away_score = game['away_score']
        
        # Skip games without scores
        if pd.isna(home_score) or pd.isna(away_score):
            continue
            
        # Initialize ratings if not present
        if home_team not in elo_ratings:
            elo_ratings[home_team] = start_rating
        if away_team not in elo_ratings:
            elo_ratings[away_team] = start_rating
            
        # Calculate expected win probability
        rating_diff = elo_ratings[home_team] - elo_ratings[away_team]
        expected_home_win = 1 / (1 + 10 ** (-rating_diff / 400))
        
        # Determine actual outcome
        if home_score > away_score:
            actual_home_win = 1
        elif home_score < away_score:
            actual_home_win = 0
        else:
            actual_home_win = 0.5  # Draw
            
        # Update ratings
        rating_change = k_factor * (actual_home_win - expected_home_win)
        elo_ratings[home_team] += rating_change
        elo_ratings[away_team] -= rating_change
    
    return elo_ratings

def calculate_form(games_df: pd.DataFrame, window: int = 5) -> Dict[str, float]:
    """
    Calculate recent form (win percentage) for each team over the last N games.
    """
    form = {}
    games_sorted = games_df.sort_values('date').copy()
    
    for team in set(games_sorted['home_team'].tolist() + games_sorted['away_team'].tolist()):
        # Get all games for this team
        team_games = []
        
        for _, game in games_sorted.iterrows():
            if pd.isna(game['home_score']) or pd.isna(game['away_score']):
                continue
                
            if game['home_team'] == team:
                team_games.append({
                    'date': game['date'],
                    'score_for': game['home_score'],
                    'score_against': game['away_score']
                })
            elif game['away_team'] == team:
                team_games.append({
                    'date': game['date'],
                    'score_for': game['away_score'],
                    'score_against': game['home_score']
                })
        
        # Calculate form over last N games
        if len(team_games) >= window:
            recent_games = team_games[-window:]
            wins = sum(1 for game in recent_games if game['score_for'] > game['score_against'])
            form[team] = wins / window
        elif len(team_games) > 0:
            wins = sum(1 for game in team_games if game['score_for'] > game['score_against'])
            form[team] = wins / len(team_games)
        else:
            form[team] = 0.5  # Default for teams with no games
    
    return form

def calculate_rest_days(games_df: pd.DataFrame) -> Dict[str, int]:
    """
    Calculate rest days for each team (days since last game).
    """
    rest_days = {}
    games_sorted = games_df.sort_values('date').copy()
    today = datetime.now().date()
    
    for team in set(games_sorted['home_team'].tolist() + games_sorted['away_team'].tolist()):
        # Get last game date for this team
        team_games = games_sorted[
            (games_sorted['home_team'] == team) | 
            (games_sorted['away_team'] == team)
        ]
        
        if len(team_games) > 0:
            last_game_date = pd.to_datetime(team_games.iloc[-1]['date']).date()
            rest_days[team] = (today - last_game_date).days
        else:
            rest_days[team] = 30  # Default for teams with no games
    
    return rest_days

def build_features(df_games: pd.DataFrame) -> pd.DataFrame:
    """
    Build features for all finished games.
    Returns DataFrame with features and target for model training.
    """
    # Filter for games with known outcomes
    finished_games = df_games.dropna(subset=['home_score', 'away_score']).copy()
    
    if len(finished_games) == 0:
        return pd.DataFrame()
    
    # Sort by date for chronological processing
    finished_games = finished_games.sort_values('date').reset_index(drop=True)
    
    features_list = []
    
    for idx, game in finished_games.iterrows():
        # Get games up to this point for feature calculation
        historical_games = finished_games.iloc[:idx]
        
        if len(historical_games) == 0:
            # Skip first game (no history)
            continue
            
        # Calculate features using only historical data
        elo_ratings = calculate_elo_ratings(historical_games)
        form_ratings = calculate_form(historical_games)
        rest_days = calculate_rest_days(historical_games)
        
        home_team = game['home_team']
        away_team = game['away_team']
        
        # Extract features
        elo_diff = elo_ratings.get(home_team, 1500) - elo_ratings.get(away_team, 1500)
        form_diff = form_ratings.get(home_team, 0.5) - form_ratings.get(away_team, 0.5)
        rest_diff = rest_days.get(home_team, 30) - rest_days.get(away_team, 30)
        home_adv = 1  # Home advantage constant
        
        # Odds implied difference (if available)
        odds_implied_diff = 0
        if not pd.isna(game['home_odds']) and not pd.isna(game['away_odds']):
            home_prob = 1 / game['home_odds']
            away_prob = 1 / game['away_odds']
            odds_implied_diff = home_prob - away_prob
        
        # Target
        target_home_win = 1 if game['home_score'] > game['away_score'] else 0
        
        features_list.append({
            'date': game['date'],
            'home_team': home_team,
            'away_team': away_team,
            'elo_diff': elo_diff,
            'form5_diff': form_diff,
            'rest_diff': rest_diff,
            'home_adv': home_adv,
            'odds_implied_diff': odds_implied_diff,
            'target_home_win': target_home_win
        })
    
    features_df = pd.DataFrame(features_list)
    
    # Ensure deterministic column order
    column_order = ['date', 'home_team', 'away_team', 'elo_diff', 'form5_diff', 
                   'rest_diff', 'home_adv', 'odds_implied_diff', 'target_home_win']
    
    return features_df[column_order]

def build_prediction_features(df_games: pd.DataFrame, home_team: str, away_team: str) -> pd.DataFrame:
    """
    Build features for a hypothetical game using all historical data.
    """
    # Calculate features using all historical games
    elo_ratings = calculate_elo_ratings(df_games)
    form_ratings = calculate_form(df_games)
    rest_days = calculate_rest_days(df_games)
    
    # Extract features
    elo_diff = elo_ratings.get(home_team, 1500) - elo_ratings.get(away_team, 1500)
    form_diff = form_ratings.get(home_team, 0.5) - form_ratings.get(away_team, 0.5)
    rest_diff = rest_days.get(home_team, 30) - rest_days.get(away_team, 30)
    home_adv = 1
    odds_implied_diff = 0  # Will be set by user input
    
    features = pd.DataFrame([{
        'elo_diff': elo_diff,
        'form5_diff': form_diff,
        'rest_diff': rest_diff,
        'home_adv': home_adv,
        'odds_implied_diff': odds_implied_diff
    }])
    
    return features
