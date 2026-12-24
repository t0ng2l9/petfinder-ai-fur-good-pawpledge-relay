"""Adapter for the real Kaggle starter data, once joined.

We have NOT joined/downloaded yet in this build, so nothing here has
touched real competition data. When the team accepts the rules and
downloads the starter files, point ``load_kaggle_csv`` at the CSV.
Expected historical PetFinder columns (from the public 2019 dataset
schema; verify against the actual starter files) are mapped onto our
campaign schema. ``AdoptionSpeed >= 3`` (waiting 31+ days) is exposed
only as a clearly-labelled PROXY label for slow adoption -- it is not
funding success, and a model trained on it must be described that way.
Never scrape the live PetFinder.my website (explicitly prohibited).
"""
from __future__ import annotations

import csv

EXPECTED = ["PetID", "Type", "Age", "Breed1", "Gender", "MaturitySize",
            "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
            "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
            "Description", "AdoptionSpeed"]


def _int(v, default=0):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def map_row(r: dict) -> dict:
    """One historical-listing row -> campaign-like dict (proxy semantics)."""
    fee = _int(r.get("Fee"), 0)
    return {
        "id": str(r.get("PetID", "")),
        "synthetic": False,
        "species": {1: "dog", 2: "cat"}.get(_int(r.get("Type")), "other"),
        "care_type": "food",
        # Fee is an adoption fee, NOT a funding need; kept only as a
        # scale placeholder until real need amounts are supplied by
        # rescuers in the product. Flagged so nobody mistakes it.
        "amount_rm": max(50, fee) if fee else 200,
        "amount_is_placeholder": True,
        "days_left": 21,
        "photo_amt": _int(r.get("PhotoAmt")),
        "video_amt": _int(r.get("VideoAmt")),
        "updates_per_week": 1.0,
        "verified": False,
        "rescuer_tenure_months": 0,
        "prior_success_rate": 0.5,
        "quantity": max(1, _int(r.get("Quantity"), 1)),
        "age_months": _int(r.get("Age")),
        "health_issue": _int(r.get("Health"), 1) != 1,
        "sterilized": _int(r.get("Sterilized")) == 1,
        "vaccinated": _int(r.get("Vaccinated")) == 1,
        "description_chars": len(str(r.get("Description") or "")),
        "region": str(r.get("State", "Other")),
        # PROXY label only: slow adoption, not funding success.
        "slow_adoption_proxy": 1 if _int(r.get("AdoptionSpeed"), -1) >= 3 else 0,
    }


def load_kaggle_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        present = reader.fieldnames or []
        rows = [map_row(r) for r in reader]
    report = {
        "rows": len(rows),
        "columns_present": present,
        "expected_missing": [c for c in EXPECTED if c not in present],
        "warning": ("slow_adoption_proxy is a proxy label; amount_rm is a "
                    "placeholder. Do not report proxy metrics as funding impact."),
    }
    return rows, report
