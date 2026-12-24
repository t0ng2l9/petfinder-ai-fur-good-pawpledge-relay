# Strict builder self-score — PawPledge Relay

**62 / 100 — builder self-score** (the person/system that built it, scoring
against the official rubric at winning standard; NOT an independent review
score and NOT an official score). Scored 2026-12-25 against: Data Science &
Modeling 30, Impact & Viability 30, Functionality & UX 20, Operating Cost &
Margin 10, Writeup & Demo Video 10.

| Category | Score | Deductions (why points were lost) |
|---|---:|---|
| Data Science & Modeling | 17/30 | −8 synthetic-only training data: pipeline validated (AUC 0.763, ECE 0.035, baselines, slices, permutation importance) but zero evidence on real listings/donors; a winner will show real-data results. −3 simple logistic/ridge vs gradient boosting/text/photo features competitors will bring. −2 no temporal validation or pilot A/B. |
| Impact & Viability | 18/30 | −5 no real payment/escrow integration (simulated, by design at this stage) and no Malaysian compliance review. −4 no rescuer/donor pilot, conversion is assumed. −3 match-pool sponsor is hypothetical. Credit: clear who-pays/money-flow, caps, abuse triage, recurring mechanic. |
| Functionality & UX | 14/20 | −3 not yet hosted at a public URL judges can open (local static files only). −2 no real photos/media, plain visual design. −1 no account system / real notifications. Credit: fresh-input creation scored live, allocation edge cases, persistence, ledger export, explainability, accessibility basics. |
| Operating Cost & Margin | 8/10 | −2 assumptions unpriced against live vendor pages; salaries/legal excluded. Credit: zero inference cost, US$6.70/1,000 MAU operating model with scenarios + break-even. |
| Writeup & Demo Video | 5/10 | −5 no demo video recorded yet (script exists); top-100 shortlist is screened on video, so this is currently the single biggest risk. Writeup draft itself is complete and within 1,500 words. |
| **Total** | **62/100** | |

## Highest-leverage fixes, in order

1. Record the ≤3-minute demo video (script ready) — without it, shortlisting is at risk regardless of everything else. (+~4)
2. Join competition, download starter data, retrain via `adapter.py`, report proxy-labelled real-data metrics + slices. (+~5)
3. Host the static app at a stable public URL and verify it stays up through judging. (+~3)
4. Re-price cost assumptions from live vendor pages; add a named payment-rail option. (+~1)
5. One rescuer letter-of-interest / pilot quote to ground viability. (+~2)

Realistic ceiling after fixes 1–3: ~74/100 builder self-score. Prize chance
cannot be estimated responsibly without field size/quality at deadline;
treat any number as unknown until the video + real-data retrain exist.
