# PawPledge Relay — one budget, ML-split across the care needs most likely to close

## The problem

Rescuers rarely need a lump sum for "the shelter." They need RM540 of kidney diet
before Friday, RM750 of kitten vaccinations this week, RM2,400 of leg surgery in
four days. Donors, meanwhile, face a wall of individual appeals and either pick
one animal emotionally or give up. PawPledge Relay turns everyday pet-lover
moments into steady funding: a donor sets one (optionally monthly) budget, and
machine learning splits it across itemised care needs — food, vet, boarding,
neutering, rescue transport — that are urgent, well-matched, and likely to close.

## Who pays, and how money reaches rescuers

Donors pay. In production, payment goes through a licensed gateway into escrow;
funds release to identity-verified rescuers against itemised receipts (vet quote,
food invoice) and photo updates. Unspent funds roll to the next matched need or
refund, per donor choice. A sponsor match pool can multiply pledges (simulated
in the demo). The demo itself moves no money and says so on the page.

## What the ML actually does

Three small models plus an optimizer, all pure-stdlib Python, exported as JSON
coefficients that run as a dot product in the donor's browser — zero inference
cost, no paid APIs:

1. **Funding-success model** (L2 logistic regression): P(need funded by deadline)
   from amount, days left, photos/video, update cadence, verification, rescuer
   track record and animal attributes — only fields known at posting time.
2. **Donor-match model** (logistic): P(donor pledges) from species/region/care
   preference, budget fit, recurring status and urgency alignment.
3. **Fair-ask model** (ridge on log amount): a sensible suggested pledge with
   half/double tiers, instead of arbitrary preset buttons.
4. **Allocation optimizer**: greedy marginal utility (match × urgency × gap
   pressure × success) under a 45% per-rescuer cap, a RM5 minimum pledge, and a
   never-overfund rule. The cap is the anti-concentration mechanism: one viral
   campaign cannot absorb everyone's budget.
5. **Abuse triage**: transparent rules (near-duplicate descriptions, round
   amounts, no photos/evidence, unverified rescuer) produce a 0–100 risk score
   with reasons, routing to human review — never auto-rejection, so new
   rescuers are not locked out.

Every score in the demo has a "Why this score?" panel listing per-feature
log-odds contributions. Judges can create a brand-new need and watch all models
score it live, then allocate budgets of RM30 vs RM500 and see caps change the split.

## Validation — and its limits, stated plainly

This build has **not yet joined the competition or downloaded starter data**, and
never scraped the live PetFinder.my site (prohibited). All reported metrics are
on **clearly-labelled synthetic data** from a documented generating process
(seed 42; 6,000 campaigns, stratified train/val/test). They validate the
pipeline, not real-world impact:

- Success model, held-out test (n=1,199): AUC 0.763, log loss 0.552 vs 0.660
  prevalence baseline, accuracy 0.702 vs 0.629 majority, calibration ECE 0.035.
  Slice AUCs: dogs 0.751, cats 0.783; verified 0.749, unverified 0.753.
- Match model test AUC 0.682. Fair-ask MAE (log) 0.346 vs 0.404 median baseline.
- Permutation importance: days left, verification, prior success and photos
  dominate — which becomes rescuer coaching ("add photos, promise updates"),
  not just ranking.

The notebook ships an adapter for the real starter CSV. There,
`AdoptionSpeed ≥ 3` is used only as a labelled proxy for slow adoption, never
reported as funding success, and adoption fee is flagged as a placeholder
amount. Next validation step after joining: retrain on real data, re-check
slices by species/region/verification, then pilot with a few rescuers to
measure true conversion before claiming impact.

## Cost per 1,000 users vs funds raised

Architecture is the cost strategy: static hosting, in-browser inference, no
paid APIs. Under stated assumptions (hosting US$0.40, inference US$0, email
US$0.30, human moderation US$6.00 per 1,000 monthly users; payment fees 2.9% +
US$0.10/transaction; planning FX RM4.40/US$ — all to be re-priced before
submission), operating cost is **US$6.70 per 1,000 MAU**. Scenarios per 1,000 MAU:
pessimistic (1% conversion, RM25 average) raises RM250 gross, ≈US$47 net to
rescuers; base (3%, RM45) raises RM1,350, ≈US$288 net (94% of gross); optimistic
(6%, RM70, 1.4 pledges/donor) raises RM5,880, ≈US$1,283 net. Break-even
conversion at 1,000 MAU is under 0.1% because fixed costs are tiny — the real
risks are trust, moderation quality and payment compliance, not servers. These
are planning assumptions, not forecasts or vendor quotes.

## Safeguards and viability

Identity verification before payout, escrow with receipt-based release, duplicate
and bot-pattern triage, per-rescuer caps, public ledger with CSV export, and a
RM5 floor so payment fees never eat a micro-pledge. Recurring budgets plus a
match pool give shelters predictable income; the relay framing (your budget
keeps moving to the next need) is the retention mechanic. Malaysian fundraising
and charity compliance review is required before real money moves.

## Community engagement

The relay is designed to be shared: donors copy a share card showing care-days
funded (not just ringgit), rescuers post weekly photo updates that the model
rewards with better success scores, and a monthly "relay report" shows each
donor exactly which needs their budget closed. Because allocation is capped
per rescuer, small and new rescuers visibly benefit alongside established
shelters — the community story is fairness, not just totals. A sponsor match
pool turns individual pledges into a collective event ("this weekend, every
ringgit doubles") without changing donor cost.

## Disclosure

Built with AI assistance. Demo animals, rescuers and pledges are simulated;
models were trained on synthetic data as described. Code is MIT-licensed.
