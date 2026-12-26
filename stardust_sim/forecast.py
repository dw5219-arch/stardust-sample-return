"""forecasts tagged by when they existed, so each decision only sees what it could have"""

from dataclasses import dataclass

H = 3600.0  # s

# deadlines, s from entry (09:56:42 UTC)
RELEASE_S = -4 * H  # separation, ops p. 3
SEARCH_S = 0.0  # recovery team plans with what it has at entry


@dataclass(frozen=True)
class Forecast:
    name: str
    campaign: str  # folder in mc/out
    available_s: float
    measured_s: tuple[float, float] | None  # (earliest, latest), None for a model
    replaced_by: str | None = None


FORECASTS = [
    # GRAM-95 nominal winds, used for the separation go (ops p. 8). ASSUMPTION: ready by E-4.5 h
    Forecast("pre_entry", "pre_entry_table2", available_s=-4.5 * H, measured_s=None, replaced_by="revised"),
    # balloon measured ~E-4 h (ops p. 9) or launched E-2 h (BET p. 2), labelled E-2 h
    Forecast("revised", "revised_table2", available_s=-2 * H, measured_s=(-4 * H, -2 * H)),
]
BY_NAME = {f.name: f for f in FORECASTS}


def current(t: float):
    """newest forecast that existed at t"""
    out = [f for f in FORECASTS if f.available_s <= t]
    out = [f for f in out if f.replaced_by is None or BY_NAME[f.replaced_by].available_s > t]
    return max(out, key=lambda f: f.available_s) if out else None


def age_h(f: Forecast, t: float):
    """how old the forecast's data is at t (h), youngest to oldest"""
    if f.measured_s is None:
        return None
    return (t - f.measured_s[1]) / H, (t - f.measured_s[0]) / H
