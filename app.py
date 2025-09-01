import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, date
import os

# Import our module
from store import init_db, upsert_games, read_games, get_teams, get_recent_games
from features import build_features, build_prediction_features
from model import fit_model, cross_validate, save_model, predict_proba, model_exists, get_feature_importance

# Page configuration
st.set_page_config(
    page_title="Sports-Lite Predictor",
    page_icon="⚽",
    layout="wide"
)

# Initialize database
init_db()

# Sidebar navigation
st.sidebar.title("Sports-Lite")
page = st.sidebar.selectbox(
    "Navigation",
    ["Upload/Update", "Train", "Predict", "Games"]
)

# Page 1: Upload/Update
if page == "Upload/Update":
    st.title("📤 Upload/Update Games")
    
    st.write("Upload a CSV file with game data. Expected columns: date, home_team, away_team, home_score, away_score, home_odds, away_odds")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            # Validate required columns
            required_columns = ['date', 'home_team', 'away_team', 'home_score', 'away_score', 'home_odds', 'away_odds']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                st.error(f"Missing required columns: {missing_columns}")
            else:
                st.success(f"✅ File uploaded successfully! Found {len(df)} games.")
                
                # Show preview
                st.subheader("Preview")
                st.dataframe(df.head(10))
                
                # Commit button
                if st.button("Commit to Database"):
                    try:
                        rows_inserted = upsert_games(df)
                        st.success(f"✅ Successfully committed {rows_inserted} games to database!")
                        
                        # Show updated stats
                        all_games = read_games()
                        st.info(f"Total games in database: {len(all_games)}")
                        
                    except Exception as e:
                        st.error(f"❌ Error committing to database: {str(e)}")
                        
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")

# Page 2: Train
elif page == "Train":
    st.title("🤖 Train Model")
    
    # Check if we have data
    all_games = read_games()
    if len(all_games) == 0:
        st.warning("⚠️ No games found in database. Please upload some data first.")
    else:
        st.info(f"Found {len(all_games)} games in database")
        
        if st.button("Train Model"):
            with st.spinner("Training model..."):
                try:
                    # Build features
                    features_df = build_features(all_games)
                    
                    if len(features_df) == 0:
                        st.error("❌ No games with known outcomes found. Cannot train model.")
                    else:
                        st.success(f"✅ Built features for {len(features_df)} games")
                        
                        # Prepare training data
                        feature_columns = ['elo_diff', 'form5_diff', 'rest_diff', 'home_adv', 'odds_implied_diff']
                        X = features_df[feature_columns]
                        y = features_df['target_home_win']
                        
                        # Cross-validation
                        st.write("Performing cross-validation...")
                        cv_scores = cross_validate(X, y)
                        
                        # Display CV results
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("AUC Score", f"{cv_scores['auc_mean']:.3f} ± {cv_scores['auc_std']:.3f}")
                        with col2:
                            st.metric("Brier Score", f"{cv_scores['brier_mean']:.3f} ± {cv_scores['brier_std']:.3f}")
                        
                        # Train final model
                        st.write("Training final model...")
                        model, scaler = fit_model(X, y)
                        
                        # Save model
                        save_model(model, scaler, feature_columns, cv_scores)
                        
                        st.success("✅ Model trained and saved successfully!")
                        
                        # Show feature importance
                        st.subheader("Feature Importance")
                        importance = get_feature_importance()
                        importance_df = pd.DataFrame(list(importance.items()), columns=['Feature', 'Importance'])
                        importance_df = importance_df.sort_values('Importance', key=abs, ascending=False)
                        st.bar_chart(importance_df.set_index('Feature'))
                        
                except Exception as e:
                    st.error(f"❌ Error training model: {str(e)}")

# Page 3: Predict
elif page == "Predict":
    st.title("🔮 Make Predictions")
    
    # Check if model exists
    if not model_exists():
        st.warning("⚠️ No trained model found. Please train a model first.")
    else:
        # Get available teams
        teams = get_teams()
        
        if len(teams) == 0:
            st.warning("⚠️ No teams found in database. Please upload some data first.")
        else:
            st.write("Enter game details to get a prediction:")
            
            col1, col2 = st.columns(2)
            
            with col1:
                game_date = st.date_input("Game Date", value=date.today())
                home_team = st.selectbox("Home Team", teams)
                
            with col2:
                away_team = st.selectbox("Away Team", [t for t in teams if t != home_team])
                
                # Optional odds
                use_odds = st.checkbox("Include betting odds")
                if use_odds:
                    home_odds = st.number_input("Home Team Odds", min_value=1.01, value=2.0, step=0.01)
                    away_odds = st.number_input("Away Team Odds", min_value=1.01, value=2.0, step=0.01)
                else:
                    home_odds = away_odds = None
            
            if st.button("Get Prediction"):
                try:
                    # Get all historical games
                    all_games = read_games()
                    
                    # Build features for prediction
                    features = build_prediction_features(all_games, home_team, away_team)
                    
                    # Update odds if provided
                    if use_odds and home_odds and away_odds:
                        home_prob = 1 / home_odds
                        away_prob = 1 / away_odds
                        features['odds_implied_diff'] = home_prob - away_prob
                    
                    # Make prediction
                    prob_home_win = predict_proba(features)[0]
                    
                    # Display results
                    st.subheader("Prediction Results")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Home Win Probability", f"{prob_home_win:.1%}")
                    with col2:
                        st.metric("Away Win Probability", f"{(1-prob_home_win):.1%}")
                    with col3:
                        if prob_home_win > 0.5:
                            st.metric("Predicted Winner", home_team)
                        else:
                            st.metric("Predicted Winner", away_team)
                    
                    # Show feature values
                    st.subheader("Feature Values")
                    feature_display = features.copy()
                    feature_display['team_matchup'] = f"{home_team} vs {away_team}"
                    st.dataframe(feature_display)
                    
                    # Feature explanation
                    st.subheader("Feature Explanation")
                    st.write("""
                    - **Elo Diff**: Difference in Elo ratings (higher = home team advantage)
                    - **Form5 Diff**: Difference in recent form (last 5 games win %)
                    - **Rest Diff**: Difference in rest days since last game
                    - **Home Adv**: Home field advantage constant
                    - **Odds Implied Diff**: Difference in implied probabilities from betting odds
                    """)
                    
                except Exception as e:
                    st.error(f"❌ Error making prediction: {str(e)}")

# Page 4: Games
elif page == "Games":
    st.title("📊 Games Dashboard")
    
    # Get recent games
    recent_games = get_recent_games(50)
    
    if len(recent_games) == 0:
        st.warning("⚠️ No games found in database.")
    else:
        st.info(f"Showing {len(recent_games)} most recent games")
        
        # Check if model exists for predictions
        if model_exists():
            try:
                # Add predictions to recent games
                games_with_predictions = []
                
                for _, game in recent_games.iterrows():
                    if pd.notna(game['home_score']) and pd.notna(game['away_score']):
                        # This is a finished game, we can compare prediction vs actual
                        try:
                            # Get all games up to this game for prediction
                            all_games = read_games()
                            game_date = pd.to_datetime(game['date'])
                            historical_games = all_games[pd.to_datetime(all_games['date']) < game_date]
                            
                            if len(historical_games) > 0:
                                # Build features for this game using historical data
                                features = build_prediction_features(historical_games, game['home_team'], game['away_team'])
                                
                                # Make prediction
                                pred_prob = predict_proba(features)[0]
                                actual_win = 1 if game['home_score'] > game['away_score'] else 0
                                abs_error = abs(pred_prob - actual_win)
                                
                                games_with_predictions.append({
                                    'date': game['date'],
                                    'home_team': game['home_team'],
                                    'away_team': game['away_team'],
                                    'home_score': game['home_score'],
                                    'away_score': game['away_score'],
                                    'predicted_prob': pred_prob,
                                    'actual_win': actual_win,
                                    'abs_error': abs_error
                                })
                        except:
                            # Skip games where we can't make predictions
                            pass
                
                if games_with_predictions:
                    predictions_df = pd.DataFrame(games_with_predictions)
                    predictions_df = predictions_df.sort_values('date', ascending=False)
                    
                    st.subheader("Recent Games with Predictions")
                    st.dataframe(predictions_df)
                    
                    # Summary statistics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        avg_error = predictions_df['abs_error'].mean()
                        st.metric("Average Error", f"{avg_error:.3f}")
                    with col2:
                        correct_predictions = sum((predictions_df['predicted_prob'] > 0.5) == predictions_df['actual_win'])
                        accuracy = correct_predictions / len(predictions_df)
                        st.metric("Prediction Accuracy", f"{accuracy:.1%}")
                    with col3:
                        st.metric("Games Analyzed", len(predictions_df))
                        
                else:
                    st.info("No games with predictions available.")
                    
            except Exception as e:
                st.error(f"❌ Error loading predictions: {str(e)}")
        else:
            st.info("No trained model available. Train a model to see predictions.")
        
        # Show all recent games
        st.subheader("All Recent Games")
        st.dataframe(recent_games)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**Sports-Lite Predictor**")
st.sidebar.markdown("A simple sports outcome prediction app")
