# Cost model — per 1,000 users vs funds raised

All figures are **planning assumptions, not vendor quotes and not observed
revenue**. Re-price hosting/payment fees against current vendor pages and
replace conversion/ask assumptions with pilot data before submitting.
Reproduce with `src/pawpledge/cost.py` (`scenario_table()`).

## Assumptions

| Item | Assumption | Why |
|---|---|---|
| Static hosting + CDN | US$0.40 / 1,000 MAU | Static files only; free tiers exist at low volume |
| ML inference | US$0 | Coefficients run in the donor's browser (dot product) |
| Transactional email | US$0.30 / 1,000 MAU | Receipts/updates allowance |
| Human moderation | US$6.00 / 1,000 MAU | The real cost driver: abuse-review queue |
| **Operating total** | **US$6.70 / 1,000 MAU** | |
| Payment fees | 2.9% + US$0.10 / transaction | Typical card gateway; local FPX/e-wallet may be cheaper — verify |
| FX | RM4.40 / US$ | Planning rate only — verify at submission |
| Excluded | Salaries, legal/compliance, marketing, charity registration | Must be budgeted separately for production |

## Scenarios (assumptions, not forecasts)

| MAU | Case | Conversion | Avg pledge | Gross raised | Operating | Payment fees | Net to rescuers | Net % of gross |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | pessimistic | 1% | RM25 | RM250 | US$6.70 | US$2.65 | US$47.47 | 84% |
| 1,000 | base | 3% | RM45 | RM1,350 | US$6.70 | US$11.90 | US$288.22 | 94% |
| 1,000 | optimistic | 6% | RM70 ×1.4 | RM5,880 | US$6.70 | US$47.15 | US$1,282.51 | 96% |
| 10,000 | pessimistic | 1% | RM25 | RM2,500 | US$67 | US$26.48 | US$474.70 | 84% |
| 10,000 | base | 3% | RM45 | RM13,500 | US$67 | US$118.98 | US$2,882.20 | 94% |
| 10,000 | optimistic | 6% | RM70 ×1.4 | RM58,800 | US$67 | US$471.55 | US$12,825.09 | 96% |
| 100,000 | pessimistic | 1% | RM25 | RM25,000 | US$670 | US$264.77 | US$4,747.05 | 84% |
| 100,000 | base | 3% | RM45 | RM135,000 | US$670 | US$1,189.77 | US$28,822.05 | 94% |
| 100,000 | optimistic | 6% | RM70 ×1.4 | RM588,000 | US$670 | US$4,715.45 | US$128,250.91 | 96% |

Break-even conversion at 1,000 MAU and RM45 average pledge: ≈0.07% — fixed
costs are so low that viability hinges on trust, moderation and compliance,
not servers. That is the Budget Deployment argument; it is also why the
moderation line, not hosting, dominates operating cost and must not be cut.

Sensitivity notes: halving moderation quality to save US$3/1,000 MAU would
raise fraud losses far more than it saves. Switching card payments to local
rails (FPX/e-wallet) is the largest fee lever. A sponsor match pool multiplies
funds received without changing donor cost or operating cost.
