"""Does a typed field look like ANY real field in the data?   (used by the web app)

A trained model always answers, even for a combination of values it has never seen.  Far from every real row it can
only guess, and different models guess differently.  This class measures how far a field is from the nearest real
row and compares it with how far real rows normally are from their own nearest neighbour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .config import FEATURES


class FieldNoveltyChecker:
    """Flags a field as 'unusual' when it is further from the nearest real row than almost every real row is
    from ITS nearest other real row.  The yardstick is the `quantile` (0.95 = the furthest 5% of real rows)."""

    def __init__(self, X: pd.DataFrame, quantile: float = 0.95):
        self.scaler = StandardScaler().fit(X[FEATURES])
        scaled = self.scaler.transform(X[FEATURES])
        self.neighbours = NearestNeighbors(n_neighbors=2).fit(scaled)
        distances, _ = self.neighbours.kneighbors(scaled)       # column 0 is the row itself (distance 0)
        self.threshold = float(np.quantile(distances[:, 1], quantile))

    def distance_ratio(self, fields: pd.DataFrame | dict) -> np.ndarray:
        """Distance to the nearest real row divided by the yardstick. Above 1 = unusual."""
        frame = pd.DataFrame([fields]) if isinstance(fields, dict) else fields
        distances, _ = self.neighbours.kneighbors(self.scaler.transform(frame[FEATURES]), n_neighbors=1)
        return distances[:, 0] / self.threshold

    def is_unusual(self, fields: dict) -> bool:
        return bool(self.distance_ratio(fields)[0] > 1.0)

    def unusual_share(self, frame: pd.DataFrame) -> float:
        """The share of many fields that are flagged (used by agreement_check.py)."""
        return float((self.distance_ratio(frame) > 1.0).mean())
