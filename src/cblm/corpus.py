"""
Corpus loading and preprocessing for CBLM.

Handles loading text files, cleaning, and train/test splitting.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Corpus:
    """A text corpus split into train and test."""
    name: str
    train: str
    test: str
    full: str

    @property
    def train_size(self) -> int:
        return len(self.train)

    @property
    def test_size(self) -> int:
        return len(self.test)

    def summary(self) -> str:
        return (f"Corpus '{self.name}': "
                f"{len(self.full)} chars total, "
                f"{self.train_size} train, {self.test_size} test")


def load_corpus(
    path: str,
    name: str | None = None,
    train_ratio: float = 0.9,
    strip_gutenberg: bool = True,
    max_chars: int | None = None,
) -> Corpus:
    """
    Load a text corpus from a file.

    Parameters
    ----------
    path : str
        Path to the text file.
    name : str, optional
        Name for the corpus. Defaults to filename.
    train_ratio : float
        Fraction of text to use for training (rest = test).
    strip_gutenberg : bool
        If True, strip Project Gutenberg header/footer.
    max_chars : int, optional
        Truncate to this many characters (for faster experimentation).

    Returns
    -------
    Corpus
        The loaded and split corpus.
    """
    if name is None:
        name = os.path.splitext(os.path.basename(path))[0]

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    if strip_gutenberg:
        text = _strip_gutenberg(text)

    if max_chars is not None:
        text = text[:max_chars]

    # Split into train / test
    split_point = int(len(text) * train_ratio)
    train = text[:split_point]
    test = text[split_point:]

    return Corpus(name=name, train=train, test=test, full=text)


def _strip_gutenberg(text: str) -> str:
    """Remove Project Gutenberg header and footer."""
    # Find start marker
    start_markers = [
        "*** START OF THE PROJECT GUTENBERG",
        "*** START OF THIS PROJECT GUTENBERG",
    ]
    start = 0
    for marker in start_markers:
        idx = text.find(marker)
        if idx >= 0:
            # Skip to next line after marker
            nl = text.find("\n", idx)
            if nl >= 0:
                start = nl + 1
            break

    # Find end marker
    end_markers = [
        "*** END OF THE PROJECT GUTENBERG",
        "*** END OF THIS PROJECT GUTENBERG",
    ]
    end = len(text)
    for marker in end_markers:
        idx = text.find(marker)
        if idx >= 0:
            end = idx
            break

    return text[start:end].strip()


def text_to_bytes(text: str) -> list[int]:
    """Convert text to list of byte values (0-255)."""
    return list(text.encode("utf-8"))


def bytes_to_text(data: list[int]) -> str:
    """Convert byte values back to text."""
    return bytes(data).decode("utf-8", errors="replace")
