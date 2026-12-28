"""Automated tests for CricketIQ data integrity, cricket math, team normalization, and model predictions."""

from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cricketiq_utils import (  # noqa: E402
    CITY_MAPPING,
    FEATURE_COLUMNS,
    TEAM_MAPPING,
    calculate_chase_features,
    normalize_city,
    normalize_team,
    predict_chase_win_probability,
)


@pytest.fixture(scope="session")
def pipe():
    with open(REPO_ROOT / "models" / "pipe.pkl", "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="session")
def final_df():
    return pd.read_csv(REPO_ROOT / "data" / "processed" / "final_dataset.csv")


@pytest.fixture(scope="session")
def matches_clean():
    return pd.read_csv(REPO_ROOT / "data" / "processed" / "matches_clean.csv")


@pytest.fixture(scope="session")
def deliveries_clean():
    return pd.read_csv(REPO_ROOT / "data" / "processed" / "deliveries_clean.csv")


# ---------------------------------------------------------------------------
# 1. Cricket calculations
# ---------------------------------------------------------------------------
class TestCricketCalculations:
    def test_standard_mid_chase(self):
        feats = calculate_chase_features(
            current_score=150, target=180, balls_bowled=96, wickets_fallen=4
        )
        assert feats["runs_left"] == 30
        assert feats["balls_left"] == 24
        assert feats["wickets_left"] == 6
        assert math.isclose(feats["crr"], 9.375, rel_tol=1e-9)
        assert math.isclose(feats["rrr"], 7.5, rel_tol=1e-9)

    def test_start_of_chase_zero_balls_bowled(self):
        feats = calculate_chase_features(
            current_score=0, target=180, balls_bowled=0, wickets_fallen=0
        )
        assert feats["runs_left"] == 180
        assert feats["balls_left"] == 120
        assert feats["wickets_left"] == 10
        assert feats["crr"] == 0.0
        assert math.isclose(feats["rrr"], 9.0, rel_tol=1e-9)

    def test_first_ball_extra_runs_before_legal_ball(self):
        # e.g. wide/no-ball conceding 5 runs before any legal delivery
        feats = calculate_chase_features(
            current_score=5, target=180, balls_bowled=0, wickets_fallen=0
        )
        assert feats["crr"] == 0.0
        assert math.isclose(feats["rrr"], 175 * 6 / 120, rel_tol=1e-9)

    def test_chase_completed_win_rrr_zero(self):
        feats = calculate_chase_features(
            current_score=180, target=180, balls_bowled=114, wickets_fallen=3
        )
        assert feats["runs_left"] == 0
        assert feats["rrr"] == 0.0

    def test_chase_over_target_rrr_zero(self):
        feats = calculate_chase_features(
            current_score=184, target=180, balls_bowled=114, wickets_fallen=3
        )
        assert feats["runs_left"] == -4
        assert feats["rrr"] == 0.0

    def test_zero_balls_left_runs_required_rrr_none(self):
        feats = calculate_chase_features(
            current_score=175, target=180, balls_bowled=120, wickets_fallen=5
        )
        assert feats["balls_left"] == 0
        assert feats["runs_left"] == 5
        assert feats["rrr"] is None

    def test_last_ball_chase_math(self):
        feats = calculate_chase_features(
            current_score=174, target=180, balls_bowled=119, wickets_fallen=6
        )
        assert feats["balls_left"] == 1
        assert feats["runs_left"] == 6
        assert feats["wickets_left"] == 4
        assert math.isclose(feats["rrr"], 36.0, rel_tol=1e-9)

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(current_score=-1, target=180, balls_bowled=10, wickets_fallen=1),
            dict(current_score=10, target=0, balls_bowled=10, wickets_fallen=1),
            dict(current_score=10, target=180, balls_bowled=-1, wickets_fallen=1),
            dict(current_score=10, target=180, balls_bowled=121, wickets_fallen=1),
            dict(current_score=10, target=180, balls_bowled=10, wickets_fallen=-1),
            dict(current_score=10, target=180, balls_bowled=10, wickets_fallen=11),
            dict(current_score=float("nan"), target=180, balls_bowled=10, wickets_fallen=1),
            dict(current_score=10, target=float("inf"), balls_bowled=10, wickets_fallen=1),
        ],
    )
    def test_invalid_calculation_inputs_raise(self, kwargs):
        with pytest.raises(ValueError):
            calculate_chase_features(**kwargs)


# ---------------------------------------------------------------------------
# 2. Team & city normalization
# ---------------------------------------------------------------------------
class TestNormalization:
    @pytest.mark.parametrize("old_name,new_name", list(TEAM_MAPPING.items()))
    def test_renamed_teams_normalized(self, old_name, new_name):
        assert normalize_team(old_name) == new_name
        assert normalize_team(new_name) == new_name

    def test_deccan_chargers_kept_separate(self):
        assert normalize_team("Deccan Chargers") == "Deccan Chargers"
        assert normalize_team("Sunrisers Hyderabad") == "Sunrisers Hyderabad"

    @pytest.mark.parametrize("old_city,new_city", list(CITY_MAPPING.items()))
    def test_city_normalization(self, old_city, new_city):
        assert normalize_city(old_city) == new_city
        assert normalize_city(new_city) == new_city

    @pytest.mark.parametrize("bad_name", ["", "   ", None, 123])
    def test_invalid_team_or_city_raises(self, bad_name):
        with pytest.raises(ValueError):
            normalize_team(bad_name)
        with pytest.raises(ValueError):
            normalize_city(bad_name)

    def test_old_and_new_team_names_give_identical_predictions(self, pipe):
        for old_name, new_name in TEAM_MAPPING.items():
            base = dict(
                bowling_team="Mumbai Indians",
                city="Mumbai",
                current_score=150,
                target=180,
                runs_left=30,
                balls_left=24,
                crr=9.375,
                rrr=7.5,
                wickets_left=6,
            )
            r_old = predict_chase_win_probability(pipe, {"batting_team": old_name, **base})
            r_new = predict_chase_win_probability(pipe, {"batting_team": new_name, **base})
            assert r_old["batting_team"] == new_name
            assert math.isclose(r_old["win_probability"], r_new["win_probability"], abs_tol=1e-9)
            assert r_old["prediction"] == r_new["prediction"]

    def test_bangalore_and_bengaluru_give_identical_predictions(self, pipe):
        state = dict(
            batting_team="Royal Challengers Bengaluru",
            bowling_team="Mumbai Indians",
            current_score=150,
            target=180,
            runs_left=30,
            balls_left=24,
            crr=9.375,
            rrr=7.5,
            wickets_left=6,
        )
        r1 = predict_chase_win_probability(pipe, {"city": "Bangalore", **state})
        r2 = predict_chase_win_probability(pipe, {"city": "Bengaluru", **state})
        assert r1["city"] == "Bengaluru"
        assert math.isclose(r1["win_probability"], r2["win_probability"], abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 3. Completed matches, invalid inputs & prediction boundaries
# ---------------------------------------------------------------------------
class TestPredictionBoundariesAndValidation:
    def _base_state(self, **overrides):
        state = {
            "batting_team": "Chennai Super Kings",
            "bowling_team": "Mumbai Indians",
            "city": "Mumbai",
            "current_score": 150,
            "target": 180,
            "runs_left": 30,
            "balls_left": 24,
            "crr": 9.375,
            "rrr": 7.5,
            "wickets_left": 6,
        }
        state.update(overrides)
        return state

    def test_completed_chase_won_exact_target(self, pipe):
        res = predict_chase_win_probability(
            pipe, self._base_state(current_score=180, runs_left=0, rrr=0.0)
        )
        assert res["status"] == "completed_chase_won"
        assert res["win_probability"] == 100.0
        assert res["lose_probability"] == 0.0
        assert res["prediction"] == 1

    def test_completed_chase_won_over_target(self, pipe):
        res = predict_chase_win_probability(
            pipe, self._base_state(current_score=184, runs_left=-4, rrr=0.0)
        )
        assert res["status"] == "completed_chase_won"
        assert res["win_probability"] == 100.0
        assert res["prediction"] == 1

    def test_completed_chase_lost_all_out(self, pipe):
        res = predict_chase_win_probability(
            pipe, self._base_state(wickets_left=0, current_score=175, runs_left=5, rrr=2.5)
        )
        assert res["status"] == "completed_chase_lost"
        assert res["win_probability"] == 0.0
        assert res["lose_probability"] == 100.0
        assert res["prediction"] == 0

    def test_completed_chase_lost_no_balls_left(self, pipe):
        res = predict_chase_win_probability(
            pipe, self._base_state(balls_left=0, current_score=175, runs_left=5, rrr=None)
        )
        assert res["status"] == "completed_chase_lost"
        assert res["win_probability"] == 0.0
        assert res["prediction"] == 0

    def test_start_of_chase_boundary(self, pipe):
        res = predict_chase_win_probability(
            pipe,
            self._base_state(
                current_score=0, target=180, runs_left=180, balls_left=120, crr=0.0, rrr=9.0, wickets_left=10
            ),
        )
        assert res["status"] == "in_progress"
        assert 0.0 <= res["win_probability"] <= 100.0
        assert math.isclose(res["win_probability"] + res["lose_probability"], 100.0, abs_tol=1e-6)

    def test_unknown_team_and_city_does_not_crash(self, pipe):
        res = predict_chase_win_probability(
            pipe,
            self._base_state(batting_team="Unknown XI", bowling_team="Mystery Club", city="Unknown City"),
        )
        assert 0.0 <= res["win_probability"] <= 100.0

    def test_monotonicity_harder_chase_lower_prob(self, pipe):
        easy = predict_chase_win_probability(
            pipe, self._base_state(current_score=160, runs_left=20, balls_left=24, crr=10.0, rrr=5.0, wickets_left=8)
        )
        hard = predict_chase_win_probability(
            pipe, self._base_state(current_score=110, runs_left=70, balls_left=24, crr=6.875, rrr=17.5, wickets_left=3)
        )
        assert easy["win_probability"] > hard["win_probability"]

    @pytest.mark.parametrize(
        "overrides",
        [
            {"rrr": float("inf")},
            {"rrr": float("nan")},
            {"crr": float("nan")},
            {"rrr": None},  # None only allowed for completed matches
            {"wickets_left": 11},
            {"wickets_left": -1},
            {"balls_left": 121},
            {"balls_left": -1},
            {"current_score": -5, "runs_left": 185},
            {"runs_left": 50},  # inconsistent with target - current_score
            {"bowling_team": "Chennai Super Kings"},  # same as batting team
        ],
    )
    def test_invalid_prediction_inputs_raise(self, pipe, overrides):
        with pytest.raises(ValueError):
            predict_chase_win_probability(pipe, self._base_state(**overrides))

    def test_missing_feature_raises(self, pipe):
        state = self._base_state()
        del state["wickets_left"]
        with pytest.raises(ValueError, match="Missing required"):
            predict_chase_win_probability(pipe, state)


# ---------------------------------------------------------------------------
# 4. Processed dataset integrity & leakage-free schema checks
# ---------------------------------------------------------------------------
class TestDatasetIntegrity:
    def test_clean_matches_no_dl_or_nulls(self, matches_clean):
        assert matches_clean.isna().sum().sum() == 0
        assert "reserve_umpire" not in matches_clean.columns
        assert "tv_umpire" not in matches_clean.columns
        assert len(matches_clean) == 1127  # 1169 - 15 ties - 8 no-result - 19 D/L

    def test_clean_deliveries_has_is_wicket_and_no_dupes(self, deliveries_clean):
        assert "is_wicket" in deliveries_clean.columns
        assert deliveries_clean.isna().sum().sum() == 0
        assert deliveries_clean.duplicated().sum() == 0
        # Team names must be normalized and match matches_clean
        legacy = set(TEAM_MAPPING.keys())
        assert not (set(deliveries_clean["batting_team"]) & legacy)
        assert not (set(deliveries_clean["bowling_team"]) & legacy)

    def test_final_dataset_invariants(self, final_df):
        for col in ["matchId", "season", "result", *FEATURE_COLUMNS]:
            assert col in final_df.columns
        assert final_df.isna().sum().sum() == 0
        assert final_df.duplicated().sum() == 0
        assert np.isfinite(final_df.select_dtypes(include=[np.number]).to_numpy()).all()
        assert (final_df["current_score"] + final_df["runs_left"] == final_df["target"]).all()
        assert (final_df["runs_left"] > 0).all()
        assert (final_df["balls_left"].between(1, 119)).all()
        assert (final_df["wickets_left"].between(1, 10)).all()
        assert (final_df["crr"] >= 0).all()
        assert (final_df["rrr"] > 0).all()
        assert set(final_df["result"].unique()) == {0, 1}
        assert (final_df["batting_team"] != final_df["bowling_team"]).all()
        assert not (set(final_df["batting_team"]) & set(TEAM_MAPPING.keys()))
        assert not (set(final_df["bowling_team"]) & set(TEAM_MAPPING.keys()))
        # Deccan Chargers kept separate from SRH
        assert "Deccan Chargers" in set(final_df["batting_team"])
        assert "Sunrisers Hyderabad" in set(final_df["batting_team"])
        # Realistic chase win rate (~50-54%, not corrupted 39%)
        assert 0.48 <= final_df["result"].mean() <= 0.56

    def test_no_match_level_leakage_in_grouped_and_chronological_splits(self, final_df):
        from sklearn.model_selection import GroupKFold, GroupShuffleSplit

        groups = final_df["matchId"]
        y = final_df["result"]
        X = final_df[FEATURE_COLUMNS]

        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr_idx, te_idx = next(gss.split(X, y, groups=groups))
        assert len(set(groups.iloc[tr_idx]) & set(groups.iloc[te_idx])) == 0

        gkf = GroupKFold(n_splits=5)
        for tr_i, va_i in gkf.split(X, y, groups=groups):
            assert len(set(groups.iloc[tr_i]) & set(groups.iloc[va_i])) == 0

        is_recent = final_df["season"].isin(["2024", "2025"])
        assert len(set(groups.loc[~is_recent]) & set(groups.loc[is_recent])) == 0
        assert "matchId" not in FEATURE_COLUMNS
        assert "season" not in FEATURE_COLUMNS

    def test_saved_model_excludes_legacy_team_names(self, pipe):
        ohe = pipe.named_steps["preprocessor"].named_transformers_["cat"]
        legacy = set(TEAM_MAPPING.keys())
        assert not (set(ohe.categories_[0]) & legacy)
        assert not (set(ohe.categories_[1]) & legacy)
        assert ohe.handle_unknown == "ignore"
        assert "Deccan Chargers" in set(ohe.categories_[0])
        assert "Sunrisers Hyderabad" in set(ohe.categories_[0])

