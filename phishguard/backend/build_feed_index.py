from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import sqlite3

FEED_FILE = Path("data/phishing-links-ACTIVE.txt")
DB_FILE = Path("data/phishing_feed.db")

def normalize_url(url):
    url = url.strip()
    try:
        parts = urlsplit(url)
        if not parts.scheme or not parts.hostname:
            return None

        host = parts.hostname.lower()
        if parts.port:
            host += f":{parts.port}"

        return urlunsplit((
            parts.scheme.lower(),
            host,
            parts.path or "/",
            parts.query,
            ""
        ))
    except ValueError:
        return None

if not FEED_FILE.exists():
    raise FileNotFoundError(f"Feed not found: {FEED_FILE}")

if DB_FILE.exists():
    DB_FILE.unlink()

connection = sqlite3.connect(DB_FILE)

connection.execute("""
    CREATE TABLE phishing_urls (
        url TEXT PRIMARY KEY
    )
""")

batch = []
processed = 0

print("Building searchable phishing URL database...")

with FEED_FILE.open("r", encoding="utf-8", errors="ignore") as file:
    for line in file:
        normalized = normalize_url(line)

        if normalized:
            batch.append((normalized,))
            processed += 1

        if len(batch) >= 10000:
            connection.executemany(
                "INSERT OR IGNORE INTO phishing_urls (url) VALUES (?)",
                batch
            )
            connection.commit()
            batch.clear()

if batch:
    connection.executemany(
        "INSERT OR IGNORE INTO phishing_urls (url) VALUES (?)",
        batch
    )
    connection.commit()

count = connection.execute(
    "SELECT COUNT(*) FROM phishing_urls"
).fetchone()[0]

connection.close()

print(f"Lines processed: {processed}")
print(f"Unique URLs indexed: {count}")
print(f"Database created: {DB_FILE}")