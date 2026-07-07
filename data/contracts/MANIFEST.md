# Synthetic Contract Corpus — Ground Truth Manifest

Internal reference only — NOT ingested into the vector store. Documents the deliberate
clause quality of each synthetic contract so later phases (CRAG grader testing, Phase 8
demo script) can pick queries that exercise each retrieval-correction branch on purpose.

All contracts are fictional; "Continental Basin Energy Corp." / "Continental Offshore
Energy Corp." / "Continental Midstream Partners LP" are the fictional buyer entities.

| # | File | Supplier | Type | Liability Cap | Force Majeure / Pandemic | Indemnification |
|---|------|----------|------|----------------|---------------------------|------------------|
| 01 | apex_drilling_msa | Apex Drilling Solutions | Drilling Services MSA | Clean — $5M / 12mo fees | Clean — explicitly EXCLUDES pandemic unless WHO PHEIC + direct prevention | Clean |
| 02 | meridian_equipment_supply | Meridian Oilfield Services | Equipment Supply & Maintenance | Clean — 100% of $3.25M Contract Value | Clean — explicitly INCLUDES pandemic/quarantine | Clean |
| 03 | petrotech_equipment_supply | Petrotech Equipment Co | Equipment Supply | **AMBIGUOUS** — cross-references unattached Schedule C, "under negotiation" | Silent on pandemic | Clean |
| 04 | vantage_transport_logistics_msa | Vantage Energy Logistics | Transport & Logistics MSA | **MISSING** — Section 6 "[RESERVED — see Amendment No. 1]", amendment not executed | Silent on pandemic | Clean |
| 05 | falcon_well_intervention | Falcon Well Services | Well Intervention Services | Clean — $2M w/ carve-outs | Clean — explicitly INCLUDES pandemic/quarantine | Clean (knock-for-knock) |
| 06 | bluewater_marine_charter | Bluewater Marine Support | Marine Vessel Charter | Clean — $1.5M | **AMBIGUOUS** — generic list, silent on pandemic either way | Clean |
| 07 | ironclad_epc | Ironclad EPC Group | EPC Contract | Clean — 150% of $42M Contract Price | Clean — EXCLUDES pandemic unless govt-mandated site shutdown | Clean |
| 08 | summit_catering_camp | Summit Catering & Camp Services | Camp & Catering Services | Clean — $500K | Clean — explicitly INCLUDES pandemic | Clean |
| 09 | northstar_pipeline_maintenance | Northstar Pipeline Maintenance | Pipeline Integrity & Maintenance MSA | **AMBIGUOUS** — blank "$_______" amount, TBD per Work Order | Silent on pandemic | Clean |
| 10 | delta_rig_transport | Delta Rig Transport | Heavy Haul Rig Transport | Clean — $4M | Clean — explicitly EXCLUDES pandemic (reasoned rationale given) | Clean |
| 11 | continental_tubular_tender | Continental Tubular Products | Tubular Goods Supply (Tender Award) | Clean — full $8.75M Contract Value | Clean — explicitly INCLUDES pandemic (mill/logistics disruption) | Clean |
| 12 | highland_mud_chemicals | Highland Mud & Chemicals | Drilling Fluids Supply | Clean — $1.2M | **MISSING** — Section 9 explicitly omitted, deferred to an unattached Master Framework Agreement | Clean |
| 13 | pinnacle_safety_inspection | Pinnacle Safety & Inspection | Safety & Inspection Services MSA | Clean — $750K | Clean — EXCLUDES pandemic unless facility-wide access restriction | Clean |
| 14 | redrock_drilling_fluids_msa | Redrock Drilling Fluids | Drilling Fluids MSA | Clean — $2.5M | Silent on pandemic | **AMBIGUOUS/CONTRADICTORY** — Sec 7.1 mutual indemnity vs Sec 7.3 one-sided (Company has none) for well control incidents |
| 15 | cascade_wireline_services | Cascade Wireline Services | Wireline Services | Clean — $1.8M | Clean — explicitly INCLUDES pandemic | Clean |
| 16 | titan_offshore_support_vessel | Titan Offshore Support | Offshore Support Vessel | Clean — $6M | Clean — EXCLUDES pandemic unless >30-day flag/port quarantine order | Clean |
| 17 | sterling_valve_flow_control_tender | Sterling Valve & Flow Control | Equipment Supply (Tender Response) | **AMBIGUOUS/CONFLICTING** — Sec 5.2 says $2M, Schedule A says $10M (renegotiated at clarification meeting) | Silent on pandemic | Clean |
| 18 | anchor_geotech_surveys | Anchor Geotech Surveys | Geotechnical & Site Survey Services | Clean — $900K | Clean — explicitly INCLUDES pandemic | Clean |

## Summary by failure mode (for CRAG branch testing)

- **Direct/Correct hits available** (clear, unambiguous clause on the topic): 11 of 18
  contracts have a clean liability cap; most also give a definitive pandemic-in-FM
  answer either way.
- **Incorrect/re-query cases** — clause present but topic not addressed, forcing query
  rewrite: contracts silent on pandemic within Force Majeure (03, 04, 06, 09, 14, 17).
- **Ambiguous cases** — clause present but the answer is genuinely unclear or
  self-contradictory: 03 (unattached cross-reference), 09 (blank amount), 14
  (contradictory indemnification), 17 (two conflicting numbers in the same document).
- **Missing clause cases** — clause section is absent or explicitly deferred elsewhere:
  04 (liability reserved for an unexecuted amendment), 12 (Force Majeure section
  intentionally omitted, deferred to an unattached master agreement).

## Suggested Phase 8 demo queries (one per CRAG branch)

Verified live against the Phase 3 grader (Groq `llama-3.1-8b-instant`) in
`crag/demo_phase3.py` — these three reliably hit their intended branch:

1. **Correct (direct hit):** "What is the liability cap in the Falcon Well Services
   well intervention agreement?" (supplier filter: Falcon Well Services) → clean $2M
   answer, majority of retrieved chunks graded Correct.
2. **Incorrect (forces query rewrite / re-retrieval):** "Does the Vantage Energy
   Logistics transport agreement cover pandemics under force majeure?" (supplier
   filter: Vantage Energy Logistics LLC) → Section 6 is reserved for an unexecuted
   amendment and never mentions pandemics at all, so every retrieved chunk grades
   Incorrect; the rewritten query re-retrieves a wider set including the reserved
   clause itself.
3. **Ambiguous:** "What is the liability cap in this agreement?" (supplier filter:
   Petrotech Equipment Co., `n_results=2`) → the liability clause names the topic but
   defers the amount to an unattached Schedule C, grading Ambiguous, while a second
   retrieved chunk (insurance limits) grades Correct — neither reaches a majority, so
   the branch combines refined + corrective retrieval.

**Caveat learned during Phase 3 testing:** `decide_route` is a majority vote over
*whatever comes back* from the initial retrieval, so top-k choice directly shapes
which branch fires — e.g. the Sterling Valve & Flow Control contract genuinely has
two conflicting liability figures ($2M in Section 5.2 vs $10M in Schedule A), but at
the default `n_results=3` the vote gets diluted by irrelevant preamble/other-section
chunks and lands on Incorrect rather than Ambiguous, even though the corrective
re-retrieval still recovers both conflicting numbers into the final answer set
either way. A smaller `n_results` (or a smarter first-pass retrieval that filters to
on-topic chunks before voting) surfaces the Ambiguous label more reliably — a real
design tradeoff, not a bug, worth mentioning in the interview.
