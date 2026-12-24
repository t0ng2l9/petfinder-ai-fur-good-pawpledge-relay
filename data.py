"""Synthetic demo data generation and feature transforms.

IMPORTANT: every record produced here is SYNTHETIC, generated from the
documented data-generating process below with a fixed seed. It is not
PetFinder.my data, not donor data, and must never be described as real.
Its purpose is to (a) let judges run the full pipeline today and
(b) provide a drop-in target for the real Kaggle starter data through
``adapter.py`` once the team has joined the competition and accepted
the rules. We never scrape the live PetFinder.my site.
"""
from __future__ import annotations

import math
import random

# Feature order is part of the exported model artifact; the browser app
# (app/app.js) implements exactly these transforms in exactly this order.
FEATURES = [
    "is_cat", "is_other_species", "log_amount", "days_left",
    "log_photo_amt", "has_video", "updates_per_week", "verified",
    "log_tenure_months", "prior_success_rate", "log_quantity",
    "log_age_months", "health_issue", "sterilized", "vaccinated",
    "log_description_chars", "urgency", "log_amount_per_day",
]

MATCH_FEATURES = [
    "species_match", "region_match", "care_match", "budget_fit",
    "recurring", "urgency_alignment", "verified", "prior_success_rate",
]

REGIONS = ["Kuala Lumpur", "Selangor", "Penang", "Johor", "Perak", "Sabah", "Sarawak", "Other"]
CARE_TYPES = ["food", "vet", "boarding", "neutering", "rescue_transport"]


def campaign_features(c: dict) -> list[float]:
    """Raw campaign/need dict -> model feature vector (FEATURES order)."""
    amount = max(1.0, float(c.get("amount_rm", 100)))
    days = min(60.0, max(0.0, float(c.get("days_left", 14))))
    species = str(c.get("species", "dog")).lower()
    return [
        1.0 if species == "cat" else 0.0,
        1.0 if species not in ("cat", "dog") else 0.0,
        math.log(amount),
        days,
        math.log1p(max(0.0, float(c.get("photo_amt", 0)))),
        1.0 if float(c.get("video_amt", 0)) > 0 else 0.0,
        min(7.0, max(0.0, float(c.get("updates_per_week", 0)))),
        1.0 if c.get("verified") else 0.0,
        math.log1p(max(0.0, float(c.get("rescuer_tenure_months", 0)))),
        min(1.0, max(0.0, float(c.get("prior_success_rate", 0.5)))),
        math.log(max(1.0, float(c.get("quantity", 1)))),
        math.log1p(max(0.0, float(c.get("age_months", 12)))),
        1.0 if c.get("health_issue") else 0.0,
        1.0 if c.get("sterilized") else 0.0,
        1.0 if c.get("vaccinated") else 0.0,
        math.log1p(max(0.0, float(c.get("description_chars", 0)))),
        1.0 / (1.0 + days),
        math.log(amount / max(1.0, days)),
    ]


def match_features(donor: dict, c: dict) -> list[float]:
    """Donor profile + campaign -> match feature vector."""
    amount = max(1.0, float(c.get("amount_rm", 100)))
    budget = max(0.0, float(donor.get("budget_rm", 50)))
    days = max(0.0, float(c.get("days_left", 14)))
    urgency = 1.0 / (1.0 + days)
    pref = float(donor.get("urgency_preference", 0.5))  # 0=patient,1=urgent-first
    return [
        1.0 if donor.get("species_pref", "any") in ("any", c.get("species")) else 0.0,
        1.0 if donor.get("region", "any") in ("any", c.get("region")) else 0.0,
        1.0 if donor.get("care_pref", "any") in ("any", c.get("care_type")) else 0.0,
        min(1.0, budget / amount),
        1.0 if donor.get("recurring") else 0.0,
        1.0 - abs(pref - min(1.0, urgency * 4)),
        1.0 if c.get("verified") else 0.0,
        min(1.0, max(0.0, float(c.get("prior_success_rate", 0.5)))),
    ]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))


def generate_campaigns(n: int = 6000, seed: int = 42) -> list[dict]:
    """Synthetic funding campaigns with a known, documented DGP.

    Latent logit for `funded_on_time` rewards verification, photos,
    update cadence and rescuer track record, and penalises large
    amounts compressed into few days. `median_donation_rm` is drawn
    log-normally around a mean shifted by trust signals. These are
    modelling assumptions for a demo, NOT empirical findings.
    """
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        species = rng.choices(["dog", "cat", "other"], weights=[0.52, 0.44, 0.04])[0]
        care = rng.choice(CARE_TYPES)
        base = {"food": 180, "vet": 650, "boarding": 420, "neutering": 300,
                "rescue_transport": 260}[care]
        amount = round(base * math.exp(rng.gauss(0, 0.55)), 2)
        days = rng.randint(2, 45)
        photo = max(0, int(rng.gauss(4, 2.6)))
        verified = rng.random() < 0.62
        prior = min(0.98, max(0.02, rng.betavariate(3.2, 2.4)))
        c = {
            "id": f"SYN-{i:05d}", "synthetic": True, "species": species,
            "care_type": care, "amount_rm": amount, "days_left": days,
            "photo_amt": photo, "video_amt": 1 if rng.random() < 0.35 else 0,
            "updates_per_week": round(min(7, max(0, rng.gauss(2.2, 1.5))), 1),
            "verified": verified,
            "rescuer_tenure_months": round(math.exp(rng.gauss(2.6, 0.9)), 1),
            "prior_success_rate": round(prior, 3),
            "quantity": rng.choices([1, 2, 3, 5], weights=[0.72, 0.15, 0.08, 0.05])[0],
            "age_months": round(math.exp(rng.gauss(2.7, 1.0)), 1),
            "health_issue": rng.random() < 0.3,
            "sterilized": rng.random() < 0.55,
            "vaccinated": rng.random() < 0.68,
            "description_chars": int(math.exp(rng.gauss(5.6, 0.8))),
            "region": rng.choice(REGIONS),
        }
        logit = (
            -2.35 - 0.42 * (math.log(amount) - 5.7)
            + 0.045 * days + 0.16 * min(photo, 8)
            + 0.38 * c["video_amt"] + 0.22 * c["updates_per_week"]
            + 0.85 * verified + 1.55 * (prior - 0.55)
            + 0.10 * math.log1p(c["rescuer_tenure_months"])
            - 0.35 * c["health_issue"] + 0.18 * c["vaccinated"]
            + 0.12 * c["sterilized"] - 0.30 * math.log(c["quantity"])
            + rng.gauss(0, 0.55)
        )
        c["funded_on_time"] = 1 if rng.random() < _sigmoid(logit) else 0
        log_med = (3.55 + 0.28 * verified + 0.35 * (prior - 0.5)
                   + 0.10 * c["video_amt"] + 0.06 * min(photo, 8)
                   + 0.18 * (math.log(amount) - 5.7) + rng.gauss(0, 0.42))
        c["median_donation_rm"] = round(math.exp(log_med), 2)
        rows.append(c)
    return rows


def generate_match_pairs(campaigns: list[dict], n: int = 8000, seed: int = 7) -> list[dict]:
    """Synthetic donor-campaign pairs; label = donor pledges (simulated)."""
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        c = rng.choice(campaigns)
        donor = {
            "budget_rm": round(math.exp(rng.gauss(4.0, 0.8)), 2),
            "species_pref": rng.choices(["any", "dog", "cat"], weights=[0.45, 0.3, 0.25])[0],
            "region": rng.choice(REGIONS + ["any", "any"]),
            "care_pref": rng.choice(CARE_TYPES + ["any", "any"]),
            "recurring": rng.random() < 0.4,
            "urgency_preference": round(rng.random(), 2),
        }
        f = match_features(donor, c)
        logit = (-2.75 + 0.95 * f[0] + 0.55 * f[1] + 0.45 * f[2] + 0.9 * f[3]
                 + 0.35 * f[4] + 0.6 * f[5] + 0.7 * f[6] + 0.8 * (f[7] - 0.5)
                 + rng.gauss(0, 0.5))
        pairs.append({"donor": donor, "campaign_id": c["id"], "features": f,
                      "pledged": 1 if rng.random() < _sigmoid(logit) else 0,
                      "synthetic": True})
    return pairs
