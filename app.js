"use strict";
/* PawPledge Relay demo. All inference runs locally from coefficients
 * exported by scripts/train.py (trained on SYNTHETIC data). Feature
 * transforms mirror src/pawpledge/data.py exactly; tests check parity
 * of feature order against artifacts/model.json. */
const M = window.PAW_MODEL, MET = window.PAW_METRICS;
const $ = (id) => document.getElementById(id);
const RM = (v) => "RM" + Number(v).toFixed(2);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

function campaignFeatures(c) {
  const amount = Math.max(1, +c.amount_rm || 100);
  const days = Math.min(60, Math.max(0, +c.days_left || 0));
  const sp = String(c.species || "dog").toLowerCase();
  return [
    sp === "cat" ? 1 : 0,
    (sp !== "cat" && sp !== "dog") ? 1 : 0,
    Math.log(amount), days,
    Math.log1p(Math.max(0, +c.photo_amt || 0)),
    (+c.video_amt > 0) ? 1 : 0,
    Math.min(7, Math.max(0, +c.updates_per_week || 0)),
    c.verified ? 1 : 0,
    Math.log1p(Math.max(0, +c.rescuer_tenure_months || 0)),
    Math.min(1, Math.max(0, +c.prior_success_rate ?? 0.5)),
    Math.log(Math.max(1, +c.quantity || 1)),
    Math.log1p(Math.max(0, +c.age_months || 0)),
    c.health_issue ? 1 : 0, c.sterilized ? 1 : 0, c.vaccinated ? 1 : 0,
    Math.log1p(Math.max(0, +c.description_chars || 0)),
    1 / (1 + days),
    Math.log(amount / Math.max(1, days)),
  ];
}
function matchFeatures(d, c) {
  const amount = Math.max(1, +c.amount_rm || 100);
  const urgency = 1 / (1 + Math.max(0, +c.days_left || 0));
  return [
    (d.species_pref === "any" || d.species_pref === c.species) ? 1 : 0,
    (d.region === "any" || d.region === c.region) ? 1 : 0,
    (d.care_pref === "any" || d.care_pref === c.care_type) ? 1 : 0,
    Math.min(1, Math.max(0, +d.budget_rm || 0) / amount),
    d.recurring ? 1 : 0,
    1 - Math.abs((+d.urgency_preference ?? 0.5) - Math.min(1, urgency * 4)),
    c.verified ? 1 : 0,
    Math.min(1, Math.max(0, +c.prior_success_rate ?? 0.5)),
  ];
}
const sigmoid = (z) => 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, z))));
function linear(model, x) {
  return model.intercept + model.coef.reduce(
    (s, w, j) => s + w * (x[j] - model.mean[j]) / model.std[j], 0);
}
const successProb = (c) => sigmoid(linear(M.success_model, campaignFeatures(c)));
const matchScore = (d, c) => sigmoid(linear(M.match_model, matchFeatures(d, c)));
const fairAsk = (c) => Math.min(500, Math.max(5, Math.exp(linear(M.ask_model, campaignFeatures(c)))));
function contributions(c) {
  const x = campaignFeatures(c), m = M.success_model;
  return m.features.map((name, j) => [name, m.coef[j] * (x[j] - m.mean[j]) / m.std[j]])
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 5);
}

/* Mirror of allocate.py */
function allocate(budget, needs, donor, multiplier) {
  const cap = budget * 0.45, minPledge = 5;
  let remaining = budget;
  const perRescuer = {};
  const scored = needs.map((need) => {
    const gap = Math.max(0, need.amount_rm - (need.pledged_rm || 0));
    if (gap <= 0) return null;
    const urgencyW = 1 + 1.6 / (1 + Math.max(0, need.days_left));
    const gapP = 1 + 0.5 * Math.min(1, gap / Math.max(1, need.amount_rm));
    const ms = matchScore(donor, need), sp = successProb(need);
    return { need, gap, ms, sp, utility: ms * urgencyW * gapP * (0.35 + 0.65 * sp) };
  }).filter(Boolean).sort((a, b) => b.utility - a.utility);
  const out = [];
  for (const s of scored) {
    if (remaining < minPledge) break;
    const room = cap - (perRescuer[s.need.rescuer_id] || 0);
    const give = Math.round(Math.min(remaining, s.gap / multiplier, room) * 100) / 100;
    if (give < minPledge) continue;
    perRescuer[s.need.rescuer_id] = (perRescuer[s.need.rescuer_id] || 0) + give;
    remaining = Math.round((remaining - give) * 100) / 100;
    out.push({ need: s.need, donor_rm: give, received_rm: Math.round(give * multiplier * 100) / 100,
      match: s.ms, success: s.sp, utility: s.utility,
      care_days: (give * multiplier) / Math.max(1, s.need.cost_per_day_rm || 12),
      closes: give * multiplier >= s.gap - 0.01 });
  }
  return { allocations: out, unallocated: remaining,
    donor_total: Math.round((budget - remaining) * 100) / 100 };
}

/* Mirror of abuse_risk() in allocate.py */
function abuseRisk(need, existing) {
  let score = 0; const reasons = [];
  if (!need.verified) { score += 22; reasons.push("rescuer identity not yet verified (+22)"); }
  if (need.amount_rm > 3000) { score += 16; reasons.push("amount above RM3,000 needs itemised quote (+16)"); }
  if (need.amount_rm > 0 && need.amount_rm % 1000 === 0) { score += 6; reasons.push("suspiciously round amount (+6)"); }
  if ((need.description || "").length < 80) { score += 14; reasons.push("description under 80 characters (+14)"); }
  if (!need.photo_amt) { score += 14; reasons.push("no photos attached (+14)"); }
  if (!need.updates_per_week) { score += 8; reasons.push("no update cadence promised (+8)"); }
  const words = new Set((need.description || "").toLowerCase().match(/[a-z0-9]+/g) || []);
  for (const o of existing) {
    if (o.id === need.id) continue;
    const ow = new Set((o.description || "").toLowerCase().match(/[a-z0-9]+/g) || []);
    if (words.size && ow.size) {
      const inter = [...words].filter((w) => ow.has(w)).length;
      if (inter / (words.size + ow.size - inter) > 0.75) {
        score += 20; reasons.push("description near-duplicate of " + o.id + " (+20)"); break;
      }
    }
  }
  score = Math.min(100, score);
  return { score, band: score < 30 ? "low" : score < 55 ? "review" : "hold-for-review",
           reasons: reasons.length ? reasons : ["no rule triggered"] };
}

/* Simulated demo needs — invented for this demo, not real animals. */
const SEED_NEEDS = [
  ["DEMO-01","Demo: Kopi, senior dog — kidney diet for 30 days","dog","food",540,12,"Selangor","rescuer-a",true,8,1,3,36,0.82,132,0,14],
  ["DEMO-02","Demo: Bulan, kitten litter — vaccinations ×5","cat","vet",750,6,"Kuala Lumpur","rescuer-b",true,10,1,4,14,0.9,60,5,18],
  ["DEMO-03","Demo: Teh, injured stray — leg surgery","dog","vet",2400,4,"Penang","rescuer-c",true,5,1,2,8,0.64,1800,1,45],
  ["DEMO-04","Demo: Susu, nursing mother cat — boarding 21 days","cat","boarding",630,15,"Johor","rescuer-a",true,7,0,3,28,0.82,210,6,30],
  ["DEMO-05","Demo: Milo, puppy — neutering + deworming","dog","neutering",320,20,"Perak","rescuer-d",false,3,0,1,2,0.5,40,1,12],
  ["DEMO-06","Demo: Awan, rescued rabbit — dental care","other","vet",480,9,"Selangor","rescuer-e",true,6,1,2,18,0.77,90,1,16],
  ["DEMO-07","Demo: Ginger, community cats — food bank month","cat","food",900,25,"Kuala Lumpur","rescuer-b",true,12,1,5,48,0.9,300,12,30],
  ["DEMO-08","Demo: Rocky, flood rescue dog — transport + boarding","dog","rescue_transport",1100,3,"Sabah","rescuer-f",true,4,1,6,6,0.58,700,1,38],
  ["DEMO-09","Demo: Mei, shy cat — spay + recovery boarding","cat","neutering",450,18,"Sarawak","rescuer-g",false,2,0,1,1,0.5,120,1,15],
  ["DEMO-10","Demo: Bruno, old guard dog — arthritis vet plan","dog","vet",980,14,"Johor","rescuer-c",true,9,1,3,22,0.64,450,1,33],
  ["DEMO-11","Demo: Puding, orphan kittens — milk replacer","cat","food",390,7,"Penang","rescuer-h",true,6,0,4,10,0.71,85,4,14],
  ["DEMO-12","Demo: Lala, stray dog — TVT treatment course","dog","vet",1650,11,"Selangor","rescuer-a",true,7,1,3,36,0.82,900,1,40],
].map(([id,title,species,care,amount,days,region,rescuer,verified,photos,video,updates,tenure,prior,pledged,qty,cpd]) => ({
  id, title, species, care_type: care, amount_rm: amount, days_left: days, region,
  rescuer_id: rescuer, verified, photo_amt: photos, video_amt: video,
  updates_per_week: updates, rescuer_tenure_months: tenure, prior_success_rate: prior,
  pledged_rm: pledged, quantity: qty, cost_per_day_rm: cpd, age_months: 24,
  health_issue: care === "vet", sterilized: false, vaccinated: true,
  description: title + ". Simulated demo need with itemised costs, weekly photo updates and receipt-based release in production.",
  description_chars: 180,
}));

const KEY = "pawpledge-demo-v1";
let state = load() || { needs: SEED_NEEDS, ledger: [] };
let lastAllocation = null;
function load() { try { return JSON.parse(localStorage.getItem(KEY)); } catch { return null; } }
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch {} }

function donorProfile() {
  return { budget_rm: Math.max(0, +$("budget").value || 0),
    species_pref: $("speciesPref").value, care_pref: $("carePref").value,
    region: $("regionPref").value, recurring: $("recurring").checked,
    urgency_preference: +$("urgencyPref").value };
}

function renderStats() {
  $("modelStats").innerHTML =
    `<span>Success model AUC <b>${MET.success_auc_test}</b> (synthetic test)</span>` +
    `<span>Match model AUC <b>${MET.match_auc_test}</b></span>` +
    `<span>Calibration ECE <b>${MET.ece_test}</b></span>` +
    `<span>Inference cost <b>RM0</b> — runs in your browser</span>`;
}

function renderNeeds() {
  const donor = donorProfile();
  const q = $("search").value.toLowerCase(), f = $("filterSpecies").value, sort = $("sortBy").value;
  let rows = state.needs.filter((n) =>
    (f === "any" || n.species === f) &&
    (n.title + n.rescuer_id + n.region).toLowerCase().includes(q));
  const key = { urgent: (n) => n.days_left, gap: (n) => n.amount_rm - n.pledged_rm,
    success: (n) => -successProb(n),
    utility: (n) => -(matchScore(donor, n) * (1 + 1.6 / (1 + n.days_left))) }[sort];
  rows.sort((a, b) => key(a) - key(b));
  $("needs").innerHTML = rows.map((n) => {
    const pct = Math.min(100, 100 * n.pledged_rm / n.amount_rm);
    const risk = abuseRisk(n, state.needs);
    const ask = fairAsk(n);
    const why = contributions(n).map(([name, v]) =>
      `<li>${esc(name)}: ${v >= 0 ? "+" : ""}${v.toFixed(2)} log-odds</li>`).join("");
    return `<article class="need">
      <h3>${esc(n.title)}</h3>
      <div class="tags"><span class="tag">${esc(n.species)}</span><span class="tag">${esc(n.care_type)}</span>
      <span class="tag">${esc(n.region)}</span><span class="tag">${n.days_left} days left</span>
      <span class="tag ${n.verified ? "ok" : "warn"}">${n.verified ? "rescuer verified" : "unverified"}</span>
      <span class="tag ${risk.band === "low" ? "ok" : risk.band === "review" ? "warn" : "bad"}">abuse risk ${risk.score} · ${risk.band}</span></div>
      <div class="bar" role="progressbar" aria-valuenow="${pct.toFixed(0)}" aria-valuemin="0" aria-valuemax="100"><i style="width:${pct}%"></i></div>
      <p class="muted" style="margin:0">${RM(n.pledged_rm)} of ${RM(n.amount_rm)} pledged (simulated) · gap ${RM(Math.max(0, n.amount_rm - n.pledged_rm))}</p>
      <div class="scores">
        <div><b>${Math.round(successProb(n) * 100)}%</b><small>funded on time</small></div>
        <div><b>${Math.round(matchScore(donor, n) * 100)}%</b><small>match to you</small></div>
        <div><b>${RM(ask)}</b><small>fair ask · tiers ${RM(ask/2)}/${RM(ask)}/${RM(ask*2)}</small></div>
      </div>
      <details><summary>Why this score?</summary><ul>${why}</ul>
      <p class="muted">Abuse check: ${esc(risk.reasons.join("; "))}</p></details>
    </article>`;
  }).join("") || `<p class="muted">No needs match that filter.</p>`;
}

function renderLedger() {
  const tb = document.querySelector("#ledgerTable tbody");
  tb.innerHTML = state.ledger.map((e) =>
    `<tr><td>${esc(e.time)}</td><td>${esc(e.title)}</td><td>${RM(e.donor_rm)}</td><td>${RM(e.received_rm)}</td><td>${e.care_days.toFixed(1)}</td></tr>`).join("");
  const total = state.ledger.reduce((s, e) => s + e.received_rm, 0);
  const days = state.ledger.reduce((s, e) => s + e.care_days, 0);
  $("ledgerSummary").textContent = state.ledger.length
    ? `${state.ledger.length} simulated pledge(s) · ${RM(total)} received by needs · ${days.toFixed(1)} care-days funded.`
    : "No simulated pledges yet.";
}

$("donorForm").addEventListener("submit", (ev) => {
  ev.preventDefault();
  const donor = donorProfile();
  const mult = $("matchPool").checked ? 2 : 1;
  if (donor.budget_rm < 5) {
    $("allocation").innerHTML = `<p><strong>Budget below the RM5 minimum pledge.</strong>
      Micro-pledges under RM5 cost more in payment fees than they deliver — that floor is deliberate.</p>`;
    $("confirmPledge").disabled = true; return;
  }
  lastAllocation = allocate(donor.budget_rm, state.needs, donor, mult);
  const a = lastAllocation;
  $("allocation").innerHTML = a.allocations.length ? `
    <h3>Proposed split of ${RM(donor.budget_rm)}${mult > 1 ? " (×2 match pool)" : ""}</h3>
    <div class="tablewrap"><table><thead><tr><th>Need</th><th>You give</th><th>Need receives</th>
    <th>Match</th><th>Success</th><th>Care-days</th><th></th></tr></thead><tbody>
    ${a.allocations.map((x) => `<tr><td>${esc(x.need.title)}</td><td>${RM(x.donor_rm)}</td>
      <td>${RM(x.received_rm)}</td><td>${Math.round(x.match*100)}%</td>
      <td>${Math.round(x.success*100)}%</td><td>${x.care_days.toFixed(1)}</td>
      <td>${x.closes ? "closes the gap" : ""}</td></tr>`).join("")}
    </tbody></table></div>
    <p class="muted">Donor total ${RM(a.donor_total)} · unallocated ${RM(a.unallocated)}
    (caps/minimums) · per-rescuer cap ${RM(donor.budget_rm * 0.45)} enforced.</p>`
    : `<p>No open gaps to fund right now — every demo need is fully pledged. Reset the demo to replay.</p>`;
  $("confirmPledge").disabled = !a.allocations.length;
});

$("confirmPledge").addEventListener("click", () => {
  if (!lastAllocation) return;
  for (const x of lastAllocation.allocations) {
    const need = state.needs.find((n) => n.id === x.need.id);
    need.pledged_rm = Math.min(need.amount_rm, need.pledged_rm + x.received_rm);
    state.ledger.push({ time: new Date().toLocaleString(), title: need.title,
      donor_rm: x.donor_rm, received_rm: x.received_rm, care_days: x.care_days });
  }
  lastAllocation = null; $("confirmPledge").disabled = true;
  $("allocation").innerHTML = `<p><strong>Simulated pledge recorded.</strong> Progress bars and the ledger below updated; reload the page — it persists.</p>`;
  save(); renderNeeds(); renderLedger();
});

$("needForm").addEventListener("submit", (ev) => {
  ev.preventDefault();
  const desc = $("nDesc").value.trim();
  const need = {
    id: "JUDGE-" + Date.now().toString(36).toUpperCase(),
    title: $("nTitle").value.trim() || "Untitled demo need",
    species: $("nSpecies").value, care_type: $("nCare").value,
    amount_rm: Math.max(10, +$("nAmount").value || 10),
    days_left: Math.min(60, Math.max(1, +$("nDays").value || 7)),
    photo_amt: Math.max(0, +$("nPhotos").value || 0),
    video_amt: $("nVideo").checked ? 1 : 0,
    updates_per_week: Math.min(7, Math.max(0, +$("nUpdates").value || 0)),
    region: $("nRegion").value, rescuer_id: "judge-demo",
    verified: $("nVerified").checked, rescuer_tenure_months: 6,
    prior_success_rate: 0.6, pledged_rm: 0, quantity: 1, cost_per_day_rm: 20,
    age_months: 24, health_issue: $("nCare").value === "vet",
    sterilized: false, vaccinated: true,
    description: desc, description_chars: desc.length,
  };
  const risk = abuseRisk(need, state.needs);
  state.needs.unshift(need); save(); renderNeeds();
  $("needPreview").innerHTML = `<p><strong>Scored live:</strong>
    funding-success ${Math.round(successProb(need) * 100)}% ·
    fair ask ${RM(fairAsk(need))} (tiers ${RM(fairAsk(need)/2)} / ${RM(fairAsk(need))} / ${RM(fairAsk(need)*2)}) ·
    abuse risk ${risk.score}/100 (${risk.band}) — ${esc(risk.reasons.join("; "))}.
    Added to the top of the board; now allocate a budget and see if the optimizer picks it.</p>`;
});

for (const id of ["search", "filterSpecies", "sortBy"]) $(id).addEventListener("input", renderNeeds);
$("urgencyPref").addEventListener("input", () => {
  const v = +$("urgencyPref").value;
  $("urgencyVal").textContent = v < 0.34 ? "patient" : v > 0.66 ? "urgent-first" : "balanced";
  renderNeeds();
});
$("exportCsv").addEventListener("click", () => {
  const csv = "time,need,donor_rm,received_rm,care_days\n" + state.ledger.map((e) =>
    [e.time, '"' + e.title.replace(/"/g, '""') + '"', e.donor_rm, e.received_rm, e.care_days.toFixed(1)].join(",")).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "pawpledge-ledger-simulated.csv"; a.click();
  URL.revokeObjectURL(a.href);
});
$("shareText").addEventListener("click", async () => {
  const total = state.ledger.reduce((s, e) => s + e.received_rm, 0);
  const text = `I relayed ${RM(total)} (simulated demo) across animal-care needs with PawPledge Relay — ML splits one budget across the needs most likely to close.`;
  try { await navigator.clipboard.writeText(text); $("shareOut").textContent = "Copied: " + text; }
  catch { $("shareOut").textContent = text; }
});
$("resetDemo").addEventListener("click", () => {
  state = { needs: JSON.parse(JSON.stringify(SEED_NEEDS)), ledger: [] };
  lastAllocation = null; save(); renderNeeds(); renderLedger();
  $("allocation").innerHTML = `<p class="muted">Demo reset.</p>`;
});

renderStats(); renderNeeds(); renderLedger();
