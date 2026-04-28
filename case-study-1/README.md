---
title: "NER Model Validation & Retraining Pipeline"
subtitle: "Think360 Internship Case Study 1 — Design Document"
author: "Lakshay"
date: "April 2026"
---

## 1. Problem Framing

Think360 runs roughly ten Named Entity Recognition (NER) models in production across BFSI document families — bank statements, KYC documents, loan applications, ITRs, GST returns, contracts, payslips. Two interlocking pain points are growing as the model count grows:

**Problem 1 — No Performance Benchmarking.** No standardised metrics on production models. There is no objective basis for asking *"is this model degrading?"* or *"is this retrained candidate actually better than the model it replaces?"*.

**Problem 2 — Annotation Bottleneck.** Retraining requires manual labelling from scratch. With 5–10 in-house reviewers and ten production models, this scales poorly and creates long retraining cycles.

**The dependency between them.** Solving benchmarking first establishes the foundation that *directly informs and reduces* annotation effort: a slice-aware benchmark surfaces *which slices fail*, and the annotation pipeline focuses scarce human time on exactly those slices. The rest of this document walks through that closed loop end-to-end.

---

## 2. Assumptions

The design rests on the following assumptions about the production environment. Each is listed up front so a reviewer can adjust the design's mapping to their actual environment by editing a single section.

| # | Assumption | Used by |
|---|------------|---------|
| A1 | Domain: BFSI / Indian fintech. | Whole design |
| A2 | Approximately 10 production NER models, one per document family or extraction use case. | Architecture; rollout |
| A3 | Mostly fine-tuned BERT-family models (DistilBERT / RoBERTa for English-dominant text; IndicBERT / MuRIL for Indic-heavy slices); 1–2 legacy spaCy / BiLSTM-CRF models still in service. | Tool choices |
| A4 | 8–15 entity types per model, mixing *structured* entities (PAN, GST, IFSC, AMOUNT, DATE, Aadhaar) and *fuzzy* entities (MERCHANT_NAME, EMPLOYER, ADDRESS, PERSON). | Weak supervision design; scheduling principle |
| A5 | Volume approximately 1 M docs/day aggregate. Mostly batch (seconds-OK SLA); KYC subset is near-real-time. | Latency; sampling design |
| A6 | Language: English-dominant, code-mixed Hinglish in transaction strings, occasional regional Indic in scanned KYC documents. | Slicing axes |
| A7 | Labelled training data per model: 5K–50K annotated documents (varies by model maturity). | Eval-set sizing |
| A8 | Annotation team: 5–10 in-house reviewers — the bottleneck. | Optimisation target |
| A9 | Existing tooling: HuggingFace Transformers + spaCy + custom Python; annotation in Label Studio / Prodigy. No formal MLOps platform yet (consistent with the prompt's *"no benchmarking framework"* pain point). | Lightweight architecture |
| A10 | PII handling required (Aadhaar / PAN / account numbers must respect retention and masking policies). | Masking; tiered access |

---

## 3. Approach Selected

Three approaches were considered:

| Approach | Description | Annotation reduction | Complexity |
|----------|-------------|----------------------|------------|
| A | Hold-out benchmark + pre-annotation | ~30–50 % | Low |
| B | Slice-aware benchmark + active learning | ~60 % | Medium |
| **C (selected)** | **Slice-aware benchmark + weak supervision + active learning** | **5–10x effective lift per slice-improvement** | High, but layered |

**Approach C** exploits a domain-specific advantage of BFSI NER: roughly half the entity types (PAN, GST, IFSC, Aadhaar, AMOUNT, DATE) have *deterministic* ground truth from regex / checksum rules. This makes weak supervision essentially free for those entities, *and* turns the same rules into a continuous-evaluation signal against unlabelled production traffic.

To respect the *"implementable incrementally"* constraint, Approach C is rolled out in three phases (full schedule in Section 4.6):

- **Phase 1 — Foundation.** Hold-out benchmark, pre-annotation, input-drift detection.
- **Phase 2 — Slice-Aware + Active Learning.** Slice-stratified metrics + active-learning sampler closes the first true feedback loop.
- **Phase 3 — Weak Supervision + Continuous Evaluation.** Weak-supervision label functions + LF-agreement drift signal complete the system.

Each phase ships independent value; the team can stop after any phase and still have improved on the status quo.

---

## 4. Pipeline Architecture and Flow

This section satisfies the deliverable's first required item — *"Architecture and flow of the pipeline from benchmarking through to retraining"*.

### 4.1 Data Foundation: Eval Set and Anti-Leakage

The labelled training data is the *only* labelled data available, so carving an evaluation set out of it has two failure modes:

1. **Leakage** — the same documents (or near-duplicates) end up in both train and eval, inflating measured performance.
2. **Staleness** — the eval set is a frozen snapshot, so it stops reflecting production reality as inputs drift.

**Design.**

- **Per-model 3-way split.** `train` (~70 %) / `dev` (~10 %) / `gold-eval` (~20 %). `gold-eval` is *frozen* and never seen by training code; it is the sole source of truth for benchmark metrics.
- **Document-level (not span-level) splitting.** Splits operate on whole documents to prevent context leakage.
- **Hash-based bucketing for reproducibility.** `sha256(document_id) mod 100` assigns each document to a split bucket, so the same document always lands in the same split even as the data store grows; new ingest never re-shuffles existing buckets.
- **Near-duplicate detection across splits.** Run MinHash / SimHash before locking splits; documents with > 0.85 Jaccard overlap go to the *same* bucket. Catches the BFSI-common case of customers re-uploading the same KYC document in slightly different formats.
- **Stratification axes.** Within each model, stratify the split across entity type, document subtype (HDFC / SBI / ICICI / ...), language (English / Hinglish / Indic), time period, and entity-type density.
- **Challenge eval set.** A small (~200–500 docs) hand-curated set per model, covering known hard cases (rare entity types, Hinglish strings, scanned-PDF artefacts). Distinct from `gold-eval`: `gold-eval` is the statistical baseline, `challenge` is the moving target for hard-case coverage. Updated whenever a new failure mode emerges in production.
- **Temporal-holdout control on the most-mature model.** Hold the most-recent N months as a separate eval set. When `temporal-eval F1` diverges from `gold-eval F1`, real time-shifted drift is detected, distinct from static benchmark bias. Cheap insurance: only one model carries the cost.

### 4.2 Benchmarking Framework

**Metrics.**

| Metric | What it tells us | Why we picked it |
|--------|------------------|-------------------|
| **Entity-level F1 (exact match)**, per type, macro-averaged | Of the entities the model returned, how many exactly match a gold span — type *and* offsets? | **Primary metric.** Token-level F1 would mask BFSI-critical errors — a PAN with one wrong character has token-F1 ~ 0.93 but is downstream-useless. |
| Token-level F1 (BIO/BIOES) | Per-token agreement | Sanity check, comparable to legacy / papers. Reported but never used as the gate. |
| Entity-level F1 (partial overlap, IoU >= 0.5, type matches) | Counts as match if predicted span overlaps gold span sufficiently | Diagnostic only — for fuzzy entities (MERCHANT_NAME, ADDRESS) where boundary disagreement is a different error mode than total miss. |
| Per-type Precision / Recall | Where each entity type is bleeding | Crucial — single macro-F1 hides the asymmetry that causes most production complaints (e.g., AMOUNT recall dropping silently). |
| Expected Calibration Error (ECE) on confidence scores | Whether the model's confidences are trustworthy | Required for active learning — uncertainty-based sampling needs calibrated probabilities. |
| Inference latency p50 / p95 / p99 per model | Production SLA tracking | The KYC subset is near-real-time; latency regressions on retrains must be caught before promotion. |

**Slicing.** A slice grid built from:

- *Always reported:* `entity-type x document-subtype x language`.
- *Cross-cuts on demand:* text-length bucket, time period, source channel (mobile upload / branch scan), prediction-confidence band.

The discovery query that drives the entire system is:

> *"Show me slices where F1 < threshold AND support > N."*

This single query is the interface from Section 4.2 (benchmarking) into Section 4.4 (annotation reduction).

**Schedule.**

- **CI gate per model commit.** A PR updating a model is blocked unless the candidate beats production on `gold-eval` macro-F1 by at least delta (default 0.0 — non-regression). Implemented as a pytest-style harness on a CPU runner; runs in under 10 minutes per model.
- **Weekly scheduled run** of all production models against the current `gold-eval` snapshot. Output to dashboard plus a Slack summary.
- **Champion / challenger A/B** before promoting any retrained candidate. Shadow-mode 5 % traffic mirror; log both predictions; compare via silver-label estimates over a 1-week window with bootstrap confidence intervals on the delta.
- **Continuous on live traffic** (Phase 3). Weak-supervision LFs generate silver labels on unlabelled production traffic; agreement metrics provide the continuous benchmark.

**Reporting.**

- *Per-model dashboard:* latest macro-F1, 30-day trend versus production baseline, per-slice heat map, top-N degraded slices, calibration plot.
- *Cross-model overview:* one page listing each production model with current F1, days-since-last-retrain, slices in red.
- *Alerting:* F1 drop > X % on any slice with sufficient support routes to Slack + email to the model owner.

### 4.3 Drift Detection — Catching Degradation Without Humans

Three independent signals; multi-signal aggregation provides precision. Any single signal has false positives; the combination is reliable.

| Signal | What it catches | Available in | Cost |
|--------|-----------------|--------------|------|
| **1. Input drift** | Covariate shift — inputs no longer look like training data | Phase 1 | CPU + embeddings |
| **2. Prediction-side drift** | Model behaviour changing (concept drift, schema shifts) | Phase 1 | ~free |
| **3. LF-model agreement** | Direct proxy for P/R on structured entities — no labels needed | Phase 3 | LF execution |

**Signal 1 — Input drift.** Encode each incoming document with a frozen Sentence-Transformer (`all-MiniLM-L6-v2` for English-dominant text; IndicBERT for Indic-heavy slices). Maintain a reference embedding distribution from a *stable window* — the 30 days immediately following the current model's deployment. Daily Population Stability Index (PSI) and KS distance per model. Alert when PSI > 0.25 for three consecutive days. **Cost control:** sample 10 % of traffic for embedding rather than encoding all 1 M docs/day. **Limitation flagged in design:** input drift is not the same as performance degradation — it is a *leading* indicator, not conclusive on its own.

**Signal 2 — Prediction-side drift.** Track day-over-day distributions of:

- average prediction confidence (drop implies likely concept drift),
- per-entity-type frequency (PAN appearing in 78 % of docs suddenly becoming 91 % is suspicious),
- mean entities per doc and variance,
- empty-prediction rate.

Daily PSI on each; threshold and alert. Why this works without labels: large shifts in *what the model is producing* signal change regardless of whether you can verify which prediction is correct.

**Signal 3 — LF-model agreement** *(Phase 3 — the strongest signal)*. For each model, run the weak-supervision LFs (PAN regex, GST regex, IFSC checksum, AMOUNT regex, DATE parser) over live production text *and* over the model's own predictions. Compute per-entity-type agreement: the fraction of entities where LF and model exactly match.

A healthy model has LF-model agreement on PAN above 0.99 (LFs are deterministic for valid PANs). A drop from 0.99 to 0.94 over a week means the model is missing or fabricating PANs at roughly five times the previous rate — a *hard* degradation signal. **This is a labelled-quality signal computed over unlabelled traffic** — the closest available substitute for a free continuous benchmark, available because BFSI entities are mostly structured. **Limitation flagged in design:** LFs only cover structured entities; fuzzy-entity drift (MERCHANT_NAME, ADDRESS, PERSON) still needs a small periodic human spot-check.

**Drift state machine.**

| State | Trigger | Action |
|-------|---------|--------|
| Green | All signals within thresholds | Benchmark on schedule, no action |
| Yellow | One signal exceeds threshold | Log + alert model owner; no automated action |
| Red — soft | Two or more yellow signals | Auto-prepare retraining batch; notify owner for approval to start |
| Red — hard | LF-agreement drops > X % on any entity OR sustained Red-soft for > 7 days | Auto-prepare retraining batch + auto-target annotation toward the affected slice; owner approval still required to *promote* a new model |

**Residual periodic human check.** Once a month, sample 50 docs uniformly at random plus 50 from yellow slices per model, route to annotators, compute F1 against the gold-eval baseline, and treat the gap as a calibration check on the cheaper signals. This **calibrates the drift detector** — without it, thresholds are guesses; with it, they are tuned. Total cost: roughly one annotator-day per month across all ten models.

### 4.4 Annotation Reduction Loop — Closing the Cycle

This is the heart of the pipeline. It is where benchmark insights from Section 4.2 actively reduce human annotation effort, layered across the three phases.

**The loop, end-to-end.**

```
   [Benchmark dashboard]              [Drift detector]
            |                                  |
            +---------------+------------------+
                            |
                            v
                Identify failing slice
       (e.g. MERCHANT_NAME x Hinglish, F1 = 0.62)
                            |
                            v
       Sample candidate docs from production
   (stratified to over-represent the failing slice)
                            |
       +--------------------+--------------------+
       |                                         |
       v                                         v
 [Weak-supervision LFs]              [Current production model]
  silver labels for                   predictions for
  STRUCTURED entities                 FUZZY entities
  (Phase 3)                           (all phases)
       |                                         |
       +--------------------+--------------------+
                            |
                            v
            Active-learning scorer ranks docs
       (uncertainty + LF/model disagreement +
        slice-fit + diversity guard)
                            |
                            v
             Top-K docs --> annotation UI
       (pre-filled, colour-coded by source)
                            |
                            v
       Annotator VERIFIES (does not label from scratch)
                            |
                            v
       Verified annotations --> versioned training corpus
                            |
                            v
   Retrain candidate --> benchmark --> champion/challenger A/B
                            |
                            v
             Promotion gate --> production
                            |
                            v
                       (loop back)
```

**Components.**

**(1) Slice-targeted sampler.** Triggered by benchmark "failing slice" events or drift-detector firings. Pulls candidate docs from production traffic, stratified to over-represent the target slice. Time-decayed (recent docs preferred — matches the drift hypothesis). PII masking applied before docs leave production.

**(2) Weak-supervision LFs (Phase 3).**

| Entity | LF strategy | Target precision |
|--------|-------------|------------------|
| PAN | Regex `[A-Z]{5}[0-9]{4}[A-Z]` + checksum | > 0.99 |
| GST | Regex + state-code lookup + checksum | > 0.99 |
| Aadhaar | 12 digits + Verhoeff checksum | > 0.99 |
| IFSC | Regex + RBI-published bank-code table | > 0.99 |
| AMOUNT | Currency prefix/suffix regex + numeric parse | > 0.95 |
| DATE | dateparser with `en-IN` locale + format whitelist | > 0.95 |
| MERCHANT_NAME | Dictionary lookup of known merchants | low recall, high precision (~0.85) — seed only |

LF outputs are aggregated via **simple majority vote with abstention** to start; upgrade to a **Snorkel-style label model** (which learns per-LF accuracy and pairwise correlations) once LF count per entity exceeds approximately ten — at that scale the correlation modelling earns its complexity.

**(3) Pre-annotation merger (all phases).** Run the current production model on each candidate doc, then merge with LF outputs into a unified pre-fill, colour-coded:

- **Green** — LF and model agree --> silver, annotator glances only.
- **Blue** — LF only (model missed) --> annotator verifies the LF-recovered span.
- **Yellow** — model only, no LF coverage (fuzzy entities) --> annotator verifies / corrects.
- **Red** — LF and model disagree --> highest priority for annotator attention.

The colour-coded UI reduces cognitive load from *label* to *verify*.

**(4) Active-learning scorer (Phase 2 onwards).** Composite acquisition score per candidate doc:

```
score(d) = w1 * uncertainty(d)
         + w2 * LF_model_disagreement(d)         (Phase 3 only)
         + w3 * slice_fit_indicator(d)
```

- *uncertainty(d):* entropy over the label distribution, or `1 - max_prob` averaged over predicted spans.
- *disagreement(d):* count of LF / model disagreements in this doc.
- *slice-fit:* hard boost for failing-slice membership.
- *Diversity guard:* cluster docs in embedding space, rotate across clusters to avoid redundant batches.
- Library: **modAL** for the scorer scaffolding, custom acquisition function on top.

**(5) Annotation interface.** **Label Studio** — open source, self-hosted (fits the *"no MLOps platform yet"* assumption and keeps PII on-prem). Pre-filled spans with the colour coding above. Annotator actions: confirm / drag-edit / re-type / delete / skip-with-reason. Skip-with-reason ("OCR garbled", "ambiguous boundary", "missing context") feeds back upstream — garbled docs become OCR-pipeline tickets, not NER training data.

**(6) Quality control.**

- 10 % double-annotation overlap --> inter-annotator agreement (Cohen's kappa per entity type). Below threshold --> senior reviewer adjudicates.
- Per-annotator bias monitoring: if Annotator A consistently disagrees with the rest on a slice, retrain or reassign.
- Weekly senior-reviewer audit on a 5 % random sample.

**(7) Training-data integration.**

- Verified annotations --> versioned training corpus (DVC).
- Provenance metadata stored with each label: source (LF / model / human), slice, trigger event, annotator ID, timestamp.
- **Hard rule:** silver-only labels (LF without human verification) are **never** used for training fuzzy-entity models. They are used only for benchmarking drift on structured entities and as pre-fills.

**(8) Retraining and promotion gate.**

- *Trigger:* enough new annotations accumulate for the failing slice — default at least 500 newly-verified examples for that slice OR at least 30 days elapsed since last retrain.
- Train candidate --> run full benchmark (Section 4.2) --> champion/challenger A/B (Section 4.2).
- *Promotion gate:* candidate must
    - (a) improve macro-F1 on the targeted failing slice by at least 2 points,
    - (b) not regress on any other slice by more than 1 point,
    - (c) match or beat baseline p95 latency.

**Effort saved (per annotator-hour, approximate).**

| Setup | Throughput | Effect |
|-------|-----------|--------|
| Baseline (label from scratch) | ~30 docs/hour | All manual |
| + Pre-annotation (Phase 1) | ~50 docs/hour | Typing eliminated; verification only |
| + WS silver pre-fill (Phase 3) | ~80 docs/hour | Structured spans verified at a glance |
| + AL slice targeting (Phase 2+) | Same per-doc speed | Each annotated doc moves slice-F1 ~3-5x more |

**Net effective annotation throughput per slice-improvement: 5–10x the current process.** This is the headline benefit of the pipeline.

**Scheduling principle.** The pipeline routes annotation work according to the *structured-vs-fuzzy split of the entity types*: structured entities are handled by deterministic LFs and audited via LF-model agreement (essentially zero human cost). Fuzzy entities consume essentially all human annotator-minutes, but only on actively-uncertain examples within failing slices. Every annotator-minute is spent where it has the highest marginal F1 impact.

### 4.5 End-to-End System Architecture

The pipeline is deliberately **lightweight** to fit the *"no MLOps platform yet"* assumption. Each new component is a small service that can run on existing infrastructure (Docker on a VM or an existing K8s cluster) with Postgres plus an object store as the operational backbone.

```
                    +-------------------------+
                    |   PRODUCTION TRAFFIC    |
                    |   ~1M docs/day          |
                    +------------+------------+
                                 |
       +-------------------------+-------------------------+
       |                         v                         |
       |      +---------------------------------+          |
       |      |  Production NER service         |          |
       |      |  (HF Transformers +             |          |
       |      |   FastAPI / Triton)             |          |
       |      |  10 models -- UNCHANGED         |          |
       |      +----------------+----------------+          |
       |                       |                           |
       |   prediction logger   v                           |
       |   (sidecar tap) --> Parquet on S3 / MinIO         |
       |                                                   |
       v                                                   v
+----------------+                          +----------------------+
| GOLD-EVAL +    |                          |  DRIFT DETECTOR      |
| CHALLENGE SET  |                          |  - input drift       |
| (DVC)          |                          |  - prediction drift  |
+--------+-------+                          |  - LF<->model agree  |
         |                                  +-----------+----------+
         v                                              |
+-----------------------+                               |
| BENCHMARK SERVICE     |                               |
| - entity-level F1     |                               |
| - slice grid          |                               |
| - CI gate per PR      |                               |
| - weekly schedule     |                               |
+---------+-------------+                               |
          |                                             v
          v
   +-----------------------------------------------------+
   |          METRICS STORE (Postgres)                   |
   |  benchmark runs / slice metrics / drift state       |
   |  annotation tracking / model registry metadata      |
   +--------------------+--------------------------------+
                        |
       +----------------+------------------+
       v                v                  v
+-------------+  +------------------+  +------------------+
| DASHBOARD   |  | ANNOTATION       |  | RETRAINING       |
| Streamlit / |  | ORCHESTRATOR     |  | PIPELINE         |
| Grafana     |  | - sampler        |  | - DVC + Python   |
|             |  | - WS LFs (P3)    |  | - candidate      |
|             |  | - AL scorer      |  |   training       |
|             |  | - pre-fill merger|  | - A/B harness    |
|             |  | - PII masking    |  | - promotion gate |
+-------------+  +--------+---------+  +--------+---------+
                          |                     |
                          v                     |
              +----------------------+          |
              | LABEL STUDIO         |          |
              | (annotators verify)  |          |
              +-----------+----------+          |
                          |                     |
                          v                     |
              +----------------------+          |
              | TRAINING CORPUS      |<---------+
              | (versioned in DVC)   |
              +----------------------+
```

**Storage layers.**

| Layer | Technology | Holds |
|-------|------------|-------|
| Object store | S3 / MinIO (on-prem option for PII) | Prediction logs (Parquet), trained models, large data |
| Metrics store | Postgres | Benchmark runs, slice metrics, drift states, annotation tracking, model registry metadata |
| Data versioning | DVC | Gold-eval, challenge set, training corpus snapshots |

**Key architectural choices and why:**

- Every new component is **off-the-shelf or a thin custom wrapper** — no proprietary platform lock-in. Fits the no-MLOps-platform-yet starting point.
- Postgres is the operational backbone (most engineering teams already run one); S3 / MinIO matches Indian-fintech infra norms (often on-prem or VPC-private for PII compliance).
- **The production NER service is untouched.** The prediction logger is an async sidecar tap, so adoption is non-invasive to production.
- Each new service is independently deployable and incrementally adoptable.

### 4.6 3-Phase Rollout

```
                       Sprint (illustrative — 2-week chunks)
        1     2     3     4     5     6     7     8     9 ...
Ph 1   ########
Ph 2               ################
Ph 3                                 ############ ...
```

**Phase 1 — Foundation** *(Sprints 1–2, ~4 weeks)*

| Build | Why |
|-------|-----|
| Hash-based train/dev/gold-eval splits per model + MinHash dedup | Section 4.1 — anti-leakage data foundation |
| Benchmark service: entity-level F1, per-type breakdown, scheduled run | Section 4.2 — headline metric |
| Prediction logger sidecar | Foundation for Phases 2 & 3 |
| Pre-annotation in Label Studio | Section 4.4 — first annotation-reduction lever |
| CI gate: PRs blocked on `gold-eval` regression | Stops further regressions on day one |
| Input-drift detector (Signal 1) | Section 4.3 — first drift signal |
| Basic dashboard (per-model F1, 30-day trend) | Visibility |

**Outcome.** Every model has an objective F1 number. PRs cannot regress unnoticed. Annotators stop labelling from scratch. **Approximately 30–50 % annotation throughput improvement** — stops the bleeding immediately.

**Phase 2 — Slice-Aware + Active Learning** *(Sprints 3–5, ~6 weeks)*

| Build | Why |
|-------|-----|
| Slice-stratified metrics (entity x subtype x language x confidence) | Section 4.2 — turns benchmark into a *diagnostic* tool |
| Slice drill-down dashboard + per-slice alerting | Surfaces failing slices to model owners |
| Prediction-side drift (Signal 2) | Section 4.3 — second drift signal |
| Active-learning sampler (modAL + custom acquisition) | Section 4.4 — targets annotation at high-ROI examples |
| Annotation orchestrator: auto-trigger batches when slices fail | Closes the loop end-to-end |
| Champion/challenger A/B harness for retrained models | Section 4.2 — promotion safety |
| Calibration-from-monthly-spot-check loop | Section 4.3 — tunes drift thresholds against ground truth |

**Outcome.** Annotation work is *targeted* at failing slices. The first true closed loop is operating. Annotation reduction reaches **approximately 60 %** on targeted slices; per-annotated-doc F1 lift is 3–5x higher than Phase 1.

**Phase 3 — Weak Supervision + Continuous Evaluation** *(Sprints 6+, ongoing — model-by-model)*

| Build | Why |
|-------|-----|
| LF library: PAN, GST, IFSC, Aadhaar, AMOUNT, DATE — start with 1–2 pilot models | Section 4.4 — BFSI free lunch |
| Majority-vote label aggregator (upgrade to Snorkel later if LFs proliferate) | Section 4.4 |
| LF-recovered spans + LF/model disagreement merged into pre-annotation | Section 4.4 — colour-coded UI |
| LF-agreement drift signal (Signal 3) | Section 4.3 — continuous evaluation without humans |
| Auto-trigger retraining on hard-red drift state | Section 4.3 — full automation of reactive retraining |
| Roll LFs out to remaining models (~1 model/sprint) | Incremental adoption |

**Outcome.** Continuous evaluation on production traffic without humans on every batch. Annotators see only *hard* cases. **5–10x effective annotation throughput per slice-improvement.** Full closed loop is live.

**Why phasing matters:**

1. **Risk staging.** Phase 1 ships value with low risk; Phases 2 and 3 each layer capability without invalidating prior work.
2. **Validation gates.** Phase 1's benchmark numbers calibrate Phase 3's LF expectations — *"we expect LF-model agreement on PAN above 0.99; Phase 1 told us PAN F1 was already 0.99"*. Each phase validates the next.
3. **Optional stop points.** If the team only ever ships Phase 1, they still got real value. The design is not all-or-nothing — which is what makes it credible to engineering leadership.

---

## 5. Tools and Frameworks per Stage

This section satisfies the deliverable's second required item — *"Tools or frameworks you would use at each stage"*.

| Stage | Tool / Framework | Why this choice |
|-------|------------------|------------------|
| Model serving | HuggingFace Transformers + FastAPI / Triton | Existing stack, untouched |
| Prediction logging | Custom sidecar --> Parquet on S3 / MinIO | Lightweight, async, non-invasive |
| Eval-set construction | DVC + Python (MinHash via `datasketch`) | Data versioning + dedup |
| Benchmark metrics | `seqeval` (entity-level F1) + custom slice grid | Standard NER lib + flexible slicing |
| Confidence calibration | scikit-learn + temperature scaling | Required for AL acquisition |
| Drift detection | scipy (KS, PSI) + Sentence-Transformers | Lightweight, no extra infra |
| Weak supervision | Custom regex/checksum LFs --> Snorkel later | Free lunch; Snorkel only when LFs proliferate |
| Active learning | modAL + custom acquisition function | Open source, easy to extend |
| Annotation interface | Label Studio (self-hosted, on-prem) | PII-safe, free, supports pre-fill |
| Orchestration | Cron + systemd (Phase 1) --> Airflow / Prefect (Phase 2+) | Start simple, upgrade when needed |
| Metrics store | Postgres | Operational backbone, common at BFSI teams |
| Object store | S3 / MinIO | On-prem option for PII compliance |
| Data + model versioning | DVC | Gold-eval, training corpus, model snapshots |
| Model registry | MLflow OR DVC tags | Lightweight start; full MLflow later |
| Dashboard | Streamlit (slice diagnostics) + Grafana (ops) | Streamlit for ad-hoc Postgres queries; Grafana for time-series |
| CI integration | GitHub Actions / GitLab CI | Existing |
| Alerting | Slack + email; PagerDuty for hard-red drift | Standard fintech ops |

**Two opinionated choices worth defending:**

- **Cron + systemd before Airflow.** Most BFSI teams reach for Airflow too early. Cron handles a weekly benchmark + daily drift job perfectly well; upgrade only when the inter-job dependency graph becomes painful.
- **Streamlit before a heavyweight observability stack.** Streamlit lets you write the slice drill-down in Python directly against Postgres in a day. Grafana coexists for ops health metrics.

---

## 6. Pipeline-Level Success Metrics

This section satisfies the deliverable's third required item — *"How you would measure the success of the pipeline itself"*.

These metrics measure whether the pipeline itself is doing its job — **distinct from per-model metrics** in Section 4.2. They are the OKRs for the system that maintains the models, not the models themselves.

| Metric | Target | Why it matters |
|--------|--------|----------------|
| **Mean Time To Detect degradation** (drift signal --> red state) | < 7 days | Closes the gap between "model is degrading" and "we know about it" |
| **Mean Time To Retrain after detection** (red state --> promoted candidate) | < 14 days | End-to-end loop latency |
| **Slice F1 lift per annotated example** | 3-5x the random-sampling baseline | Proves AL is actually targeting well |
| **Annotation throughput per FTE-hour** (verified entities/hour) | +200-500 % over Phase-0 baseline | The headline benefit, quantified |
| **% of detected slice failures resolved within 30 days** | > 80 % | Loop closes operationally, not just architecturally |
| **Pipeline coverage** (production models with active drift monitoring) | 100 % by end of Phase 1 | No blind spots |
| **Pre-fill adoption rate** (annotation jobs using model + LF pre-fill) | 100 % from Phase 1 | If annotators bypass pre-fill, the loop isn't real |
| **Post-promotion regression rate** (models rolled back within 7 days) | < 5 % | Promotion gates are working |
| **LF coverage on structured entities** (Phase 3) | > 95 % | Drift detection has real teeth on structured slices |
| **Cost per verified entity** (annotator-minutes / entity) | Trending down monthly | Forcing function for further automation |

---

## 7. Tradeoffs and Risks

This section satisfies the deliverable's fourth required item — *"Trade-offs or risks in your approach, particularly around data separation between training and evaluation"*. The data-separation risks are addressed first, in detail, given the prompt's explicit emphasis.

### 7.1 Data Separation Between Training and Evaluation

| Risk | Why it matters | Mitigation |
|------|----------------|------------|
| **Document-level leakage** — same doc in train and eval | Inflates measured F1; production performance is worse than the benchmark suggests | Hash-based bucketing on `document_id` (Section 4.1); same doc always lands in the same split |
| **Span-level leakage** — train and eval split inside the same document | Context within a document is shared; splitting at span level leaks signal | Splits operate on whole documents only |
| **Near-duplicate leakage** — customer re-uploads same KYC doc in two formats | Common in BFSI; duplicates appear in both train and eval | MinHash / SimHash before locking splits; > 0.85 Jaccard --> same bucket |
| **Eval-set staleness** — frozen `gold-eval` stops reflecting production reality | Benchmark numbers no longer track real-world degradation | Updateable `challenge` set + temporal-holdout control on the most-mature model |
| **Stratification gaps** — rare entities concentrated in one split by chance | Eval has near-zero support for some entity types; metric is noisy | Stratify on entity-type x subtype x language x time x entity-density |
| **AL-induced training-distribution skew** — uncertain examples over-represented in training | Training distribution diverges from production distribution | Mix 80 % AL + 20 % random in every annotation batch |
| **Silver-label contamination** — using LF-only labels as training data | LF errors propagate into the model and amplify | **Hard rule:** LF-only labels are *never* training data; only pre-fills + drift sensors |

### 7.2 Other Tradeoffs and Risks

| Risk | Why it matters | Mitigation |
|------|----------------|------------|
| Catastrophic forgetting during slice-targeted retraining | Improving MERCHANT_NAME on Hinglish may regress AMOUNT on bank statements | Promotion gate requires non-regression on all slices (Section 4.4); balanced sampler mixes targeted + general data |
| PII masking degrades NER context | Masking PAN strips the signal the model learns from | Tiered access — cleared annotators see raw PII; masked annotators see same-shape placeholders (`AAAAA0000A` for PAN) preserving structure |
| Annotator fatigue + blind-spot drift | Same annotators on hard cases for months develop systematic biases | Rotation across slices/models; periodic recalibration on a gold sample |
| LF brittleness on schema changes | New GST format from a regulatory update breaks the GST regex overnight | LF version control + per-LF audit; the LF-model agreement signal is itself the canary for regex breakage |
| Cold-start on new models | A newly-launched NER model has no production history --> no drift signals | Bootstrap with benchmark + manual review for first 30 days, then onboard to drift |
| Confidence-calibration drift | Transformer models trend over-confident; AL acquisition becomes unreliable when calibration breaks | Temperature scaling refit monthly on dev set; ECE tracked as part of benchmark dashboard |
| Versioning combinatorial blowup | Models x data x LFs x benchmarks --> many version combos | Strict versioning discipline (DVC + Postgres metadata); every prediction provenance-tagged |
| Org adoption friction | Annotation team needs to learn new tool; eng team needs to build/maintain orchestrator | Phased rollout reduces shock; document early wins (annotation throughput) to maintain stakeholder buy-in |
| Regulatory / audit-trail requirements | RBI / SEBI compliance may require explainability + audit on automated decisions | Full provenance on every label and prediction; LF outputs are inherently explainable; metadata schema supports this from Phase 1 |
| Auto-retrain triggering on legitimate input shifts | False-positive retrain wastes compute and annotator cycles | Multi-signal aggregation requires 2+ signals before red state |

### 7.3 Per-Phase Risks

| Phase | Risk | Mitigation |
|-------|------|------------|
| Phase 1 | Hold-out leakage from near-duplicate KYC re-uploads | MinHash dedup + hash-based bucketing |
| Phase 1 | CI gate blocks legitimate improvements with noisy F1 | Bootstrap CI on F1 delta + override with documented reason |
| Phase 2 | AL sampler concentrates on one slice --> others silently degrade | Diversity guard + minimum sampling rate per slice |
| Phase 2 | Annotators bias the loop (over-correcting in a direction) | Inter-annotator kappa monitoring + 5 % senior audit |
| Phase 3 | LF noise propagates into training data | **Hard rule:** LF-only labels are never training data |
| Phase 3 | Auto-retrain triggers on legitimate input shifts | 2+ signals required for red state |

---

## 8. Worked Example — Closing the Loop on a Failing Slice

A concrete walk-through of one cycle, to ground the abstractions above:

```
Benchmark:  MERCHANT_NAME x Hinglish -- F1 = 0.62, support = 8 000
                                |
                                v
Sampler:    Pull 2 000 Hinglish-rich production docs
                                |
                                v
WS + model: Pre-fill PAN/GST/AMOUNT (auto, GREEN),
            MERCHANT_NAME (YELLOW draft from model)
                                |
                                v
AL scorer:  Top 500 ranked by MERCHANT_NAME uncertainty
                                |
                                v
Annotator:  Verifies -- primarily editing MERCHANT_NAME spans
            ~6 hours of human time at 80 docs/h x 500 docs
                                |
                                v
Training:   Add 500 weighted-Hinglish examples to corpus
                                |
                                v
Retrain:    Candidate trained --> full benchmark + A/B
                                |
                                v
Result:     MERCHANT_NAME x Hinglish F1 --> 0.78  (target met)
                                |
                                v
Promotion:  Gates pass --> new model deployed to production
                                |
                                v
Next loop:  Drift detector resumes monitoring; benchmark
            picks the next failing slice
```

**Interpretation.** Six hours of annotator time, focused exclusively on the slice that needed help, moved the slice F1 by 16 points and resolved the failing slice. The same six hours under the baseline process (random sampling, label-from-scratch) would have produced roughly 180 generic annotations with no slice targeting — likely no measurable F1 movement on this specific slice. The slice-and-pre-fill mechanism is the multiplier.

---

## Appendix — Glossary

| Term | Meaning |
|------|---------|
| LF | Label function — a deterministic rule (e.g. regex + checksum) producing weak labels on text |
| WS | Weak supervision — using multiple LFs together to produce silver labels at scale |
| AL | Active learning — sampling strategy that prioritises informative examples for human labelling |
| PSI | Population Stability Index — distributional-shift metric |
| ECE | Expected Calibration Error — measure of how well-calibrated model confidence is |
| MTTD / MTTR | Mean Time To Detect / Mean Time To Retrain |
| `gold-eval` | Frozen evaluation set, never seen by training |
| `challenge` set | Hand-curated hard-case eval set, updated as new failure modes emerge |
| Slice | A subset of evaluation data defined by feature dimensions (entity-type x subtype x language x ...) |
| Champion / challenger | A/B testing pattern where a candidate model competes against the current production model |
| BIO / BIOES | Token tagging schemes for NER (Begin / Inside / Outside / End / Single) |
| KYC | Know Your Customer (identity verification documents) |
| BFSI | Banking, Financial Services, and Insurance |
