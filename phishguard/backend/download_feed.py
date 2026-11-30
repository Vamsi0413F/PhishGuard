
from pathlib import Path
import requests

url = (
    "https://raw.githubusercontent.com/"
    "mitchellkrogza/Phishing.Database/master/"
    "phishing-links-ACTIVE.txt"
)

destination = Path("data/phishing-links-ACTIVE.txt")
destination.parent.mkdir(parents=True, exist_ok=True)

print("Downloading phishing URL feed...")

response = requests.get(url, stream=True, timeout=60)
response.raise_for_status()

total = 0

with destination.open("wb") as file:
    for chunk in response.iter_content(chunk_size=1024 * 1024):
        if chunk:
            file.write(chunk)
            total += len(chunk)

print(f"Download complete: {destination}")
print(f"File size: {total / (1024 * 1024):.2f} MB")
