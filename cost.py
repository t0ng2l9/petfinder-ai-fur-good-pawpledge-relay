"""Cost-per-1,000-users vs funds-raised model.

Every number here is an explicit, labelled ASSUMPTION for planning,
not a vendor quote and not observed revenue. Re-price hosting and
payment fees against current vendor pages before submitting, and
replace conversion/ask assumptions with pilot data if any exists.
The architecture is what makes the cost low: static hosting +
in-browser dot-product inference + no paid APIs.
"""
from __future__ import annotations

ASSUMPTIONS = {
    "static_hosting_usd_per_1000_mau": 0.40,   # CDN/static tier amortised; free tiers exist at low volume
    "inference_usd_per_1000_mau": 0.0,          # coefficients run in the donor's browser
    "email_receipts_usd_per_1000_mau": 0.30,    # transactional email allowance
    "moderation_usd_per_1000_mau": 6.00,        # human review time, the real cost driver
    "payment_fee_rate": 0.029,                  # typical card gateway % (verify locally, e.g. FPX/e-wallet may differ)
    "payment_fixed_usd_per_txn": 0.10,
    "fx_rm_per_usd": 4.40,                      # planning rate only; verify at submission
}


def scenario(mau, conversion_rate, avg_pledge_rm, pledges_per_donor=1.0, a=None):
    a = {**ASSUMPTIONS, **(a or {})}
    donors = mau * conversion_rate
    txns = donors * pledges_per_donor
    gross_rm = txns * avg_pledge_rm
    gross_usd = gross_rm / a["fx_rm_per_usd"]
    fixed_per_1000 = (a["static_hosting_usd_per_1000_mau"]
                      + a["inference_usd_per_1000_mau"]
                      + a["email_receipts_usd_per_1000_mau"]
                      + a["moderation_usd_per_1000_mau"])
    operating_usd = fixed_per_1000 * mau / 1000.0
    payment_usd = gross_usd * a["payment_fee_rate"] + txns * a["payment_fixed_usd_per_txn"]
    net_usd = gross_usd - operating_usd - payment_usd
    return {
        "mau": mau, "conversion_rate": conversion_rate,
        "avg_pledge_rm": avg_pledge_rm, "donors": round(donors, 1),
        "gross_rm": round(gross_rm, 2), "gross_usd": round(gross_usd, 2),
        "operating_cost_usd": round(operating_usd, 2),
        "operating_cost_per_1000_mau_usd": round(fixed_per_1000, 2),
        "payment_fees_usd": round(payment_usd, 2),
        "net_to_rescuers_usd": round(net_usd, 2),
        "net_margin_of_gross": round(net_usd / gross_usd, 4) if gross_usd else None,
        "cost_per_rm_raised_usd": round((operating_usd + payment_usd) / gross_rm, 4) if gross_rm else None,
    }


def scenario_table():
    """Pessimistic / base / optimistic at three scales. Assumptions, not forecasts."""
    rows = []
    for mau in (1000, 10000, 100000):
        rows.append({"case": "pessimistic", **scenario(mau, 0.01, 25)})
        rows.append({"case": "base", **scenario(mau, 0.03, 45)})
        rows.append({"case": "optimistic", **scenario(mau, 0.06, 70, pledges_per_donor=1.4)})
    return rows


def breakeven_conversion(mau=1000, avg_pledge_rm=45):
    """Conversion at which net-to-rescuers crosses zero (bisection)."""
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        if scenario(mau, mid, avg_pledge_rm)["net_to_rescuers_usd"] < 0:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 5)
