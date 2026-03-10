"""
Database module for caching phishing detection results.
Uses SQLite to store URL predictions for fast lookup.
"""
import sqlite3
import json
import datetime
import pandas as pd
from config import DB_PATH, DATASET_CSV, LABEL_MAP


class PhishingDatabase:
    """SQLite database for storing and retrieving phishing detection results."""

    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _get_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Initialize database tables."""
        conn = self._get_conn()
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS url_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT UNIQUE NOT NULL,
                label INTEGER NOT NULL,
                prediction TEXT NOT NULL,
                phishing_score REAL,
                url_score REAL,
                ssl_score REAL,
                content_score REAL,
                explanation TEXT,
                source TEXT DEFAULT 'prediction',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_url ON url_cache(url)
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                prediction TEXT NOT NULL,
                phishing_score REAL,
                url_score REAL,
                ssl_score REAL,
                content_score REAL,
                explanation TEXT,
                predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def load_dataset(self, csv_path=DATASET_CSV, batch_size=5000):
        """
        Load URLs from the PhiUSIIL dataset into the database.
        Only loads URLs that are not already in the database.
        """
        print(f"Loading dataset from {csv_path}...")
        try:
            df = pd.read_csv(csv_path, usecols=['URL', 'label'])
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return 0

        conn = self._get_conn()
        cursor = conn.cursor()

        # Check how many already loaded
        cursor.execute("SELECT COUNT(*) FROM url_cache WHERE source='dataset'")
        existing_count = cursor.fetchone()[0]

        if existing_count >= len(df):
            print(f"Dataset already loaded ({existing_count} entries).")
            conn.close()
            return existing_count

        loaded = 0
        for start in range(0, len(df), batch_size):
            batch = df.iloc[start:start + batch_size]
            rows = []
            for _, row in batch.iterrows():
                url = str(row['URL']).strip()
                label = int(row['label'])
                prediction = LABEL_MAP.get(label, "unknown")
                rows.append((url, label, prediction, None, None, None, None, None, 'dataset'))

            try:
                cursor.executemany('''
                    INSERT OR IGNORE INTO url_cache 
                    (url, label, prediction, phishing_score, url_score, ssl_score, 
                     content_score, explanation, source)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', rows)
                conn.commit()
                loaded += cursor.rowcount
            except Exception as e:
                print(f"Error inserting batch: {e}")
                conn.rollback()

            if (start // batch_size) % 10 == 0:
                print(f"  Loaded {start + len(batch)} / {len(df)} rows...")

        conn.close()
        print(f"Dataset loading complete. {loaded} new entries added.")
        return loaded

    @staticmethod
    def _normalize_url(url):
        """
        Normalize a URL for consistent matching.
        Strips protocol, www prefix, trailing slashes, and lowercases.
        Returns the bare domain+path form.
        """
        u = url.strip().lower()
        # Remove protocol
        for prefix in ['https://', 'http://']:
            if u.startswith(prefix):
                u = u[len(prefix):]
                break
        # Remove leading www.
        if u.startswith('www.'):
            u = u[4:]
        # Remove trailing slash
        u = u.rstrip('/')
        return u

    def lookup_url(self, url):
        """
        Look up a URL in the database using robust normalization.
        Tries exact match first, then normalized domain matching.
        Returns dict with prediction info if found, None otherwise.
        """
        conn = self._get_conn()
        cursor = conn.cursor()
        url_clean = url.strip().rstrip('/')

        # 1) Exact match
        cursor.execute("SELECT * FROM url_cache WHERE url = ?", (url_clean,))
        row = cursor.fetchone()

        if row is None:
            # 2) Normalize the input and build all common variants
            bare = self._normalize_url(url_clean)
            # e.g. bare = 'google.com' or 'google.com/search?q=test'
            variants = [
                bare,                          # google.com
                f"https://{bare}",             # https://google.com
                f"http://{bare}",              # http://google.com
                f"https://www.{bare}",         # https://www.google.com
                f"http://www.{bare}",          # http://www.google.com
                f"www.{bare}",                 # www.google.com
                f"https://{bare}/",            # with trailing slash
                f"http://{bare}/",
                f"https://www.{bare}/",
                f"http://www.{bare}/",
            ]

            placeholders = ','.join(['?' for _ in variants])
            cursor.execute(
                f"SELECT * FROM url_cache WHERE url IN ({placeholders})",
                variants
            )
            row = cursor.fetchone()

        if row is None:
            # 3) LIKE-based fuzzy match on the bare domain
            bare = self._normalize_url(url_clean)
            # Escape any SQL LIKE wildcards in the bare URL
            bare_escaped = bare.replace('%', '\\%').replace('_', '\\_')
            cursor.execute(
                "SELECT * FROM url_cache WHERE url LIKE ? ESCAPE '\\' LIMIT 1",
                (f"%{bare_escaped}%",)
            )
            row = cursor.fetchone()

        conn.close()

        if row:
            return {
                'url': row['url'],
                'label': row['label'],
                'prediction': row['prediction'],
                'phishing_score': row['phishing_score'],
                'url_score': row['url_score'],
                'ssl_score': row['ssl_score'],
                'content_score': row['content_score'],
                'explanation': row['explanation'],
                'source': row['source']
            }
        return None

    def save_prediction(self, url, label, prediction, phishing_score=None,
                        url_score=None, ssl_score=None, content_score=None,
                        explanation=None):
        """Save a new prediction to the database."""
        conn = self._get_conn()
        cursor = conn.cursor()

        try:
            # Upsert into url_cache
            cursor.execute('''
                INSERT INTO url_cache 
                (url, label, prediction, phishing_score, url_score, ssl_score,
                 content_score, explanation, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'prediction', CURRENT_TIMESTAMP)
                ON CONFLICT(url) DO UPDATE SET
                    label = excluded.label,
                    prediction = excluded.prediction,
                    phishing_score = excluded.phishing_score,
                    url_score = excluded.url_score,
                    ssl_score = excluded.ssl_score,
                    content_score = excluded.content_score,
                    explanation = excluded.explanation,
                    source = CASE WHEN url_cache.source = 'dataset' THEN 'dataset' ELSE 'prediction' END,
                    updated_at = CURRENT_TIMESTAMP
            ''', (url, label, prediction, phishing_score, url_score, ssl_score,
                  content_score, explanation))

            # Also save to history
            cursor.execute('''
                INSERT INTO prediction_history
                (url, prediction, phishing_score, url_score, ssl_score,
                 content_score, explanation)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (url, prediction, phishing_score, url_score, ssl_score,
                  content_score, explanation))

            conn.commit()
        except Exception as e:
            print(f"Error saving prediction: {e}")
            conn.rollback()
        finally:
            conn.close()

    def get_stats(self):
        """Get database statistics."""
        conn = self._get_conn()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM url_cache")
        total = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM url_cache WHERE label = 1")
        phishing = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM url_cache WHERE label = 0")
        legitimate = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM url_cache WHERE source = 'dataset'")
        from_dataset = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM url_cache WHERE source = 'prediction'")
        from_prediction = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM prediction_history")
        total_predictions = cursor.fetchone()[0]

        conn.close()

        return {
            'total_urls': total,
            'phishing_count': phishing,
            'legitimate_count': legitimate,
            'from_dataset': from_dataset,
            'from_prediction': from_prediction,
            'total_predictions': total_predictions
        }

    def get_recent_predictions(self, limit=50):
        """Get recent predictions from history."""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT * FROM prediction_history 
            ORDER BY predicted_at DESC LIMIT ?
        ''', (limit,))
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]


if __name__ == "__main__":
    db = PhishingDatabase()
    db.load_dataset()
    stats = db.get_stats()
    print(f"Database stats: {stats}")
