"""Shared constants, cricket calculations, and safe prediction helpers for CricketIQ."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

TOTAL_INNINGS_BALLS = 120
TOTAL_WICKETS = 10

TEAM_MAPPING: dict[str, str] = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Kings XI Punjab": "Punjab Kings",
    "Delhi Daredevils": "Delhi Capitals",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}

CITY_MAPPING: dict[str, str] = {
    "Bangalore": "Bengaluru",
    "New Chandigarh": "Mohali",
    "Navi Mumbai": "Mumbai",
}

VENUE_MAPPING: dict[str, str] = {
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "M Chinnaswamy Stadium, Bengaluru": "M Chinnaswamy Stadium",
    "Wankhede Stadium, Mumbai": "Wankhede Stadium",
    "Eden Gardens, Kolkata": "Eden Gardens",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium",
    "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium",
    "Rajiv Gandhi International Stadium, Uppal, Hyderabad": "Rajiv Gandhi International Stadium",
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Arun Jaitley Stadium, Delhi": "Arun Jaitley Stadium",
    "Dr DY Patil Sports Academy, Mumbai": "Dr DY Patil Sports Academy",
    "Maharashtra Cricket Association Stadium, Pune": "Maharashtra Cricket Association Stadium",
    "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium",
    "Himachal Pradesh Cricket Association Stadium, Dharamsala": "Himachal Pradesh Cricket Association Stadium",
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam": "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
    "Punjab Cricket Association Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium",
    "Brabourne Stadium, Mumbai": "Brabourne Stadium",
    "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur": "Maharaja Yadavindra Singh International Cricket Stadium",
    "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh": "Maharaja Yadavindra Singh International Cricket Stadium",
    "Narendra Modi Stadium, Ahmedabad": "Narendra Modi Stadium",
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium",
    "Sawai Mansingh Stadium, Jaipur": "Sawai Mansingh Stadium",
    "Zayed Cricket Stadium, Abu Dhabi": "Sheikh Zayed Stadium",
    "Barsapara Cricket Stadium, Guwahati": "Barsapara Cricket Stadium",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow": "Ekana Cricket Stadium",
    "Vidarbha Cricket Association Stadium, Jamtha": "Vidarbha Cricket Association Stadium",
}

CATEGORICAL_FEATURES = ["batting_team", "bowling_team", "city"]
NUMERIC_FEATURES = [
    "current_score",
    "target",
    "runs_left",
    "balls_left",
    "crr",
    "rrr",
    "wickets_left",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def normalize_team(team: str) -> str:
    """Map legacy franchise names to their canonical IPL name."""
    if not isinstance(team, str) or not team.strip():
        raise ValueError("Team name must be a non-empty string.")
    cleaned = team.strip()
    return TEAM_MAPPING.get(cleaned, cleaned)


def normalize_city(city: str) -> str:
    """Map inconsistent city names to their canonical name."""
    if not isinstance(city, str) or not city.strip():
        raise ValueError("City name must be a non-empty string.")
    cleaned = city.strip()
    return CITY_MAPPING.get(cleaned, cleaned)


def _validate_finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric value, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (not NaN or inf), got {value!r}.")
    return fval


def calculate_chase_features(
    current_score: float,
    target: float,
    balls_bowled: float,
    wickets_fallen: float,
    total_balls: int = TOTAL_INNINGS_BALLS,
) -> dict[str, float | int]:
    """Compute validated IPL second-innings chase features from basic match state."""
    cs = _validate_finite_number("current_score", current_score)
    tgt = _validate_finite_number("target", target)
    bb = _validate_finite_number("balls_bowled", balls_bowled)
    wf = _validate_finite_number("wickets_fallen", wickets_fallen)

    if not isinstance(total_balls, int) or isinstance(total_balls, bool) or total_balls <= 0:
        raise ValueError(f"total_balls must be a positive integer, got {total_balls!r}.")
    if cs < 0:
        raise ValueError(f"current_score cannot be negative, got {cs}.")
    if tgt <= 0:
        raise ValueError(f"target must be positive, got {tgt}.")
    if bb < 0 or bb > total_balls:
        raise ValueError(f"balls_bowled must be between 0 and {total_balls}, got {bb}.")
    if wf < 0 or wf > TOTAL_WICKETS:
        raise ValueError(f"wickets_fallen must be between 0 and {TOTAL_WICKETS}, got {wf}.")

    runs_left = tgt - cs
    balls_left = total_balls - bb
    wickets_left = TOTAL_WICKETS - wf

    crr = (cs * 6.0 / bb) if bb > 0 else 0.0
    if runs_left <= 0:
        rrr: float | None = 0.0
    elif balls_left > 0:
        rrr = float(runs_left * 6.0 / balls_left)
    else:
        # Chase cannot continue with 0 balls left and runs still required.
        rrr = None

    return {
        "current_score": int(cs) if cs.is_integer() else cs,
        "target": int(tgt) if tgt.is_integer() else tgt,
        "runs_left": int(runs_left) if float(runs_left).is_integer() else runs_left,
        "balls_left": int(balls_left) if float(balls_left).is_integer() else balls_left,
        "crr": float(crr),
        "rrr": rrr,
        "wickets_left": int(wickets_left) if float(wickets_left).is_integer() else wickets_left,
    }


def predict_chase_win_probability(pipe: Any, match_state: dict[str, Any]) -> dict[str, Any]:
    """Predict chasing team win probability with validation and boundary guards."""
    required = set(FEATURE_COLUMNS)
    missing = required - set(match_state.keys())
    if missing:
        raise ValueError(f"Missing required match_state fields: {sorted(missing)}")

    batting_team = normalize_team(match_state["batting_team"])
    bowling_team = normalize_team(match_state["bowling_team"])
    city = normalize_city(match_state["city"])

    if batting_team == bowling_team:
        raise ValueError(f"batting_team and bowling_team cannot be the same: {batting_team!r}.")

    nums: dict[str, float] = {}
    for col in NUMERIC_FEATURES:
        val = match_state[col]
        if col == "rrr" and val is None:
            continue
        nums[col] = _validate_finite_number(col, val)

    if nums["current_score"] < 0:
        raise ValueError("current_score cannot be negative.")
    if nums["target"] <= 0:
        raise ValueError("target must be positive.")
    if not (0 <= nums["balls_left"] <= TOTAL_INNINGS_BALLS):
        raise ValueError(f"balls_left must be between 0 and {TOTAL_INNINGS_BALLS}.")
    if not (0 <= nums["wickets_left"] <= TOTAL_WICKETS):
        raise ValueError(f"wickets_left must be between 0 and {TOTAL_WICKETS}.")
    if nums["crr"] < 0:
        raise ValueError("crr cannot be negative.")
    if "rrr" in nums and nums["runs_left"] > 0 and nums["rrr"] < 0:
        raise ValueError("rrr cannot be negative when runs_left > 0.")
    if abs((nums["current_score"] + nums["runs_left"]) - nums["target"]) > 1e-6:
        raise ValueError("Inconsistent state: current_score + runs_left must equal target.")

    # Completed match boundary guards
    if nums["runs_left"] <= 0:
        return {
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "city": city,
            "prediction": 1,
            "win_probability": 100.0,
            "lose_probability": 0.0,
            "status": "completed_chase_won",
        }
    if nums["wickets_left"] == 0 or nums["balls_left"] == 0:
        return {
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "city": city,
            "prediction": 0,
            "win_probability": 0.0,
            "lose_probability": 100.0,
            "status": "completed_chase_lost",
        }
    if "rrr" not in nums:
        raise ValueError("rrr cannot be None for an in-progress chase.")

    input_df = pd.DataFrame(
        [
            {
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "city": city,
                **nums,
            }
        ]
    )[FEATURE_COLUMNS]

    probs = pipe.predict_proba(input_df)[0]
    win_prob = float(probs[1]) * 100.0
    lose_prob = float(probs[0]) * 100.0
    pred = int(win_prob >= 50.0)

    return {
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "city": city,
        "prediction": pred,
        "win_probability": win_prob,
        "lose_probability": lose_prob,
        "status": "in_progress",
    }
