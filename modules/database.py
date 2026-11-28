
import sqlite3
import os

# Database location
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DB_PATH = os.path.join(
    BASE_DIR,
    "signbridge.db"
)


# --------------------------------
# CONNECT TO DATABASE
# --------------------------------

def get_connection():

    return sqlite3.connect(DB_PATH)


# --------------------------------
# CREATE DATABASE TABLES
# --------------------------------

def initialize_database():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS recognition_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recognition_type TEXT NOT NULL,
            predicted_result TEXT NOT NULL,
            confidence REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()

    connection.close()


# --------------------------------
# SAVE RECOGNITION RESULT
# --------------------------------

def save_prediction(
    recognition_type,
    predicted_result,
    confidence
):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO recognition_history
        (recognition_type, predicted_result, confidence)
        VALUES (?, ?, ?)
    """, (
        recognition_type,
        predicted_result,
        confidence
    ))

    connection.commit()

    connection.close()


# --------------------------------
# FETCH RECOGNITION HISTORY
# --------------------------------

def get_history():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT id, recognition_type,
               predicted_result, confidence, created_at
        FROM recognition_history
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return records
