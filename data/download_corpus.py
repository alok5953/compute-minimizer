"""
Download Project Gutenberg texts for CBLM training.

Downloads 10 diverse English texts (~5.4MB total) covering fiction,
philosophy, mystery, and drama.  Texts are stored in data/corpus/.

Usage
-----
    python data/download_corpus.py
"""

import os
import sys
import urllib.request

# (Gutenberg ID, filename, title)
GUTENBERG_BOOKS = [
    ("11", "alice_wonderland.txt", "Alice's Adventures in Wonderland"),
    ("1661", "sherlock_adventures.txt", "The Adventures of Sherlock Holmes"),
    ("1342", "pride_prejudice.txt", "Pride and Prejudice"),
    ("84", "frankenstein.txt", "Frankenstein"),
    ("1232", "the_prince.txt", "The Prince"),
    ("2701", "moby_dick.txt", "Moby Dick"),
    ("345", "dracula.txt", "Dracula"),
    ("43", "jekyll_hyde.txt", "Strange Case of Dr Jekyll and Mr Hyde"),
    ("1400", "great_expectations.txt", "Great Expectations"),
    ("2600", "war_and_peace.txt", "War and Peace"),
]

BASE_URL = "https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"


def download_all(output_dir: str = None) -> list[str]:
    """Download all Gutenberg texts. Returns list of file paths."""
    if output_dir is None:
        # Resolve relative to this script's location
        output_dir = os.path.join(os.path.dirname(__file__), "corpus")

    os.makedirs(output_dir, exist_ok=True)
    paths = []
    total_size = 0

    print(f"Downloading {len(GUTENBERG_BOOKS)} books to {output_dir}/")
    print()

    for book_id, filename, title in GUTENBERG_BOOKS:
        path = os.path.join(output_dir, filename)
        if os.path.exists(path):
            size = os.path.getsize(path)
            total_size += size
            print(f"  Already exists: {filename} ({size // 1024} KB)")
            paths.append(path)
            continue

        url = BASE_URL.format(book_id=book_id)
        print(f"  Downloading: {title}...", end=" ", flush=True)
        try:
            urllib.request.urlretrieve(url, path)
            size = os.path.getsize(path)
            total_size += size
            print(f"OK ({size // 1024} KB)")
            paths.append(path)
        except Exception as e:
            print(f"FAILED: {e}")

    print()
    print(f"Total: {len(paths)} files, {total_size / (1024 * 1024):.1f} MB")
    return paths


if __name__ == "__main__":
    download_all()
