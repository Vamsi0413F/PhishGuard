
import sqlite3

database = "data/phishing_feed.db"

connection = sqlite3.connect(database)

query = """
SELECT url
FROM phishing_urls
WHERE url LIKE 'http://%'
   OR url LIKE 'https://%'
LIMIT 1
"""

result = connection.execute(query).fetchone()

connection.close()

if result:
    print("Test URL:", result[0])
else:
    print("No HTTP or HTTPS URL found in the database.")
