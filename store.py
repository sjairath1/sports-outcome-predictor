import sqlite3
import pandas as pd
from typing import List, Dict, Any
import os

DB_PATH = "./sports.db"

def init_db():
    """Initialize the database with the games table."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS games (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            home_score INTEGER,
            away_score INTEGER,
            home_odds REAL,
            away_odds REAL
        )
    ''')
    
    conn.commit()
    conn.close()

def upsert_games(df: pd.DataFrame) -> int:
    """
    Insert or update games in the database.
    Returns the number of rows inserted.
    """
    conn = sqlite3.connect(DB_PATH)
    
    # Convert DataFrame to list of tuples for insertion
    data = df[['date', 'home_team', 'away_team', 'home_score', 'away_score', 'home_odds', 'away_odds']].values.tolist()
    
    cursor = conn.cursor()
    cursor.executemany('''
        INSERT OR REPLACE INTO games (date, home_team, away_team, home_score, away_score, home_odds, away_odds)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', data)
    
    rows_inserted = cursor.rowcount
    conn.commit()
    conn.close()
    
    return rows_inserted

def read_games() -> pd.DataFrame:
    """Read all games from the database."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM games ORDER BY date", conn)
    conn.close()
    return df

def get_teams() -> List[str]:
    """Get list of all unique teams."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT home_team FROM games UNION SELECT DISTINCT away_team FROM games")
    teams = [row[0] for row in cursor.fetchall()]
    conn.close()
    return sorted(teams)

def get_recent_games(limit: int = 50) -> pd.DataFrame:
    """Get the most recent games."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(f"SELECT * FROM games ORDER BY date DESC LIMIT {limit}", conn)
    conn.close()
    return df
