import csv
import json
import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from pawpledge.adapter import load_kaggle_csv, map_row
from pawpledge.allocate import abuse_risk, allocate
from pawpledge.cost import breakeven_conversion, scenario, scenario_table
from pawpledge.data import (FEATURES, campaign_features, generate_campaigns,
                            generate_match_pairs, match_features)
from pawpledge.model import (LogisticModel, RidgeModel, auc_score,
                             calibration, log_loss, stratified_split)


class TestDataAndModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.campaigns = generate_campaigns(1500, seed=42)

    def test_synthetic_is_labelled_and_deterministic(self):
        again = generate_campaigns(1500, seed=42)
        self.assertEqual(self.campaigns[0], again[0])
        self.assertTrue(all(c["synthetic"] for c in self.campaigns))

    def test_feature_vector_length_and_finite(self):
        for c in self.campaigns[:50]:
            x = campaign_features(c)
            self.assertEqual(len(x), len(FEATURES))
            self.assertTrue(all(math.isfinite(v) for v in x))

    def test_feature_edge_cases_do_not_crash(self):
        x = campaign_features({"species": "snake", "amount_rm": 0, "days_left": -3})
        self.assertTrue(all(math.isfinite(v) for v in x))
        self.assertEqual(x[1], 1.0)  # other species

    def test_logistic_beats_prevalence_baseline(self):
        train, _, test = stratified_split(self.campaigns, "funded_on_time", seed=1)
        Xtr = [campaign_features(r) for r in train]; ytr = [r["funded_on_time"] for r in train]
        Xte = [campaign_features(r) for r in test]; yte = [r["funded_on_time"] for r in test]
        model = LogisticModel(FEATURES).fit(Xtr, ytr, epochs=160)
        p = model.predict(Xte)
        self.assertGreater(auc_score(yte, p), 0.65)
        prev = sum(yte) / len(yte)
        self.assertLess(log_loss(yte, p), log_loss(yte, [prev] * len(yte)))
        self.assertLess(calibration(yte, p)["ece"], 0.12)

    def test_ridge_beats_median_baseline(self):
        train, _, test = stratified_split(self.campaigns, "funded_on_time", seed=2)
        Xtr = [campaign_features(r) for r in train]
        ytr = [math.log(r["median_donation_rm"]) for r in train]
        Xte = [campaign_features(r) for r in test]
        yte = [math.log(r["median_donation_rm"]) for r in test]
        pred = RidgeModel(FEATURES).fit(Xtr, ytr).predict(Xte)
        med = sorted(ytr)[len(ytr) // 2]
        mae = sum(abs(a - b) for a, b in zip(pred, yte)) / len(yte)
        mae_base = sum(abs(med - b) for b in yte) / len(yte)
        self.assertLess(mae, mae_base)

    def test_match_pairs(self):
        pairs = generate_match_pairs(self.campaigns, 300, seed=7)
        self.assertEqual(len(pairs[0]["features"]), 8)
        self.assertTrue(all(p["synthetic"] for p in pairs))
        donor = {"budget_rm": 100, "species_pref": "dog", "region": "any",
                 "care_pref": "any", "recurring": True, "urgency_preference": 0.5}
        self.assertEqual(match_features(donor, {"species": "dog"})[0], 1.0)
        self.assertEqual(match_features(donor, {"species": "cat"})[0], 0.0)


class TestAllocate(unittest.TestCase):
    def needs(self):
        return [
            {"id": "a", "rescuer_id": "r1", "amount_rm": 500, "pledged_rm": 0, "days_left": 3, "cost_per_day_rm": 10},
            {"id": "b", "rescuer_id": "r1", "amount_rm": 500, "pledged_rm": 0, "days_left": 3, "cost_per_day_rm": 10},
            {"id": "c", "rescuer_id": "r2", "amount_rm": 200, "pledged_rm": 190, "days_left": 20, "cost_per_day_rm": 10},
            {"id": "d", "rescuer_id": "r3", "amount_rm": 100, "pledged_rm": 100, "days_left": 5, "cost_per_day_rm": 10},
        ]

    def test_budget_cap_and_minimum_respected(self):
        out = allocate(200, self.needs(), {"a": .9, "b": .9, "c": .9, "d": .9},
                       {"a": .8, "b": .8, "c": .8, "d": .8})
        self.assertLessEqual(out["donor_total_rm"], 200)
        per = {}
        for a in out["allocations"]:
            per[a["rescuer_id"]] = per.get(a["rescuer_id"], 0) + a["donor_rm"]
            self.assertGreaterEqual(a["donor_rm"], 5)
            self.assertNotEqual(a["need_id"], "d")  # fully funded excluded
        self.assertLessEqual(per["r1"], 90.01)  # 45% cap of 200

    def test_match_multiplier_closes_gap_at_half_donor_cost(self):
        out = allocate(100, self.needs()[:1], {"a": .9}, {"a": .8}, match_multiplier=2.0)
        self.assertEqual(out["allocations"][0]["received_rm"],
                         out["allocations"][0]["donor_rm"] * 2)

    def test_zero_and_tiny_budget(self):
        self.assertEqual(allocate(0, self.needs(), {}, {})["allocations"], [])
        self.assertEqual(allocate(3, self.needs(), {}, {})["allocations"], [])


class TestAbuseRisk(unittest.TestCase):
    def test_clean_need_low_risk(self):
        need = {"id": "x", "verified": True, "amount_rm": 850, "photo_amt": 6,
                "updates_per_week": 3,
                "description": "A detailed description of the animal, the vet quote, "
                               "the recovery plan and the weekly update promise."}
        self.assertEqual(abuse_risk(need)["band"], "low")

    def test_suspicious_need_held_with_reasons(self):
        need = {"id": "y", "verified": False, "amount_rm": 5000, "photo_amt": 0,
                "updates_per_week": 0, "description": "help pls"}
        r = abuse_risk(need)
        self.assertEqual(r["band"], "hold-for-review")
        self.assertGreaterEqual(len(r["reasons"]), 4)

    def test_duplicate_description_flagged(self):
        desc = "rescued senior cat needs dental surgery and soft food for two weeks please help"
        a = {"id": "a", "verified": True, "amount_rm": 500, "photo_amt": 3,
             "updates_per_week": 2, "description": desc}
        b = dict(a, id="b")
        self.assertTrue(any("near-duplicate" in r for r in abuse_risk(b, [a])["reasons"]))


class TestCostAndAdapter(unittest.TestCase):
    def test_cost_scenarios_sane(self):
        rows = scenario_table()
        self.assertEqual(len(rows), 9)
        base = [r for r in rows if r["case"] == "base" and r["mau"] == 1000][0]
        self.assertAlmostEqual(base["operating_cost_per_1000_mau_usd"], 6.70, places=2)
        self.assertGreater(base["net_to_rescuers_usd"], 0)
        self.assertLess(scenario(1000, 0.0, 45)["net_to_rescuers_usd"], 0)
        self.assertTrue(0 < breakeven_conversion(1000, 45) < 0.01)

    def test_adapter_maps_and_warns(self):
        row = {"PetID": "abc", "Type": "2", "Age": "14", "Vaccinated": "1",
               "Sterilized": "1", "Health": "1", "Quantity": "1", "Fee": "0",
               "PhotoAmt": "4", "VideoAmt": "0", "Description": "sweet cat",
               "AdoptionSpeed": "4", "State": "41326"}
        mapped = map_row(row)
        self.assertEqual(mapped["species"], "cat")
        self.assertEqual(mapped["slow_adoption_proxy"], 1)
        self.assertTrue(mapped["amount_is_placeholder"])
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            writer.writeheader(); writer.writerow(row)
            path = fh.name
        rows, report = load_kaggle_csv(path)
        self.assertEqual(len(rows), 1)
        self.assertIn("proxy", report["warning"])


class TestArtifacts(unittest.TestCase):
    def test_exported_model_matches_feature_order(self):
        with open(os.path.join(ROOT, "artifacts", "model.json")) as fh:
            artifact = json.load(fh)
        self.assertEqual(artifact["success_model"]["features"], FEATURES)
        self.assertEqual(artifact["trained_on"], "synthetic-demo-seed-42")
        with open(os.path.join(ROOT, "app", "model-data.js")) as fh:
            self.assertIn("PAW_MODEL", fh.read())

    def test_writeup_word_limit(self):
        with open(os.path.join(ROOT, "WRITEUP.md")) as fh:
            words = len(fh.read().split())
        self.assertLessEqual(words, 1500, f"writeup is {words} words")


if __name__ == "__main__":
    unittest.main()
