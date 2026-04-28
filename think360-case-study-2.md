---
title: "Think360 Case Study 2 — Hierarchical Document Classifier Redesign"
subtitle: "Replacing a flat 50+ category classifier with a hierarchy-aware, latency-first system"
author: "Lakshay (ce1230637@iitd.ac.in)"
date: "April 2026"
geometry: margin=1in
fontsize: 11pt
papersize: letter
---

# 1. Problem Framing

## 1.1 The system as it stands

Today's document-understanding stack runs a single flat classifier over 50+ leaf categories, followed by a rule-based post-processing layer that applies regex/keyword rules uniformly to every prediction. The category space already has a natural two-level structure — leaves are grouped under ~10 parent entities (e.g., *Bank Statements* groups *Savings Stmt*, *Current Stmt*, *Credit Card Stmt*; *Identity Documents* groups *PAN Card*, *Aadhaar*, *Voter ID*, *Passport*; *Tax Documents* groups *ITR-1/2/3*, *Form 16*, *GST Return*) — but the model and the rules treat the space as flat.

This produces three coupled problems:

1. **Wasted model capacity.** A flat 50-way softmax forces one classifier to learn both coarse parent-distinguishing features (which are easy and largely redundant — a payslip and an Aadhaar look nothing alike) *and* fine-grained sibling discrimination (which is the genuinely hard part — *ITR-1* vs *ITR-2*, *Savings Stmt* vs *Current Stmt*). The same parameters and the same loss have to do both jobs, and capacity gets spent in the wrong place.
2. **Globally-applied post-processing.** Rules fire on every document. A rule meant to disambiguate two bank-statement subtypes can accidentally trigger on a tax document containing a similar keyword, producing surprising overrides. The rule file grows monotonically, ownership is unclear, and regression risk is high every time a rule is added.
3. **Latency as an afterthought.** The current model runs unbatched, on a stack not built for low-latency serving, and the rule engine is a long Python switch evaluated linearly. There is no architectural lever that trades accuracy for speed.

## 1.2 What the redesign must deliver

The redesign turns the existing implicit hierarchy into an explicit one and makes latency a first-class constraint:

1. **Hierarchical classification** — exploit the parent→child structure in the model architecture itself, not just in evaluation reporting.
2. **Conditional post-processing** — rules activate based on the predicted parent category, so each rule is scoped to the document family it was written for.
3. **Latency budget** — the system is designed against a p99 SLA, with explicit knobs (early exit, distillation, quantization, caching) that let operators trade accuracy for speed in measured steps.

## 1.3 What success looks like

The new system should match or beat the flat baseline on top-1 accuracy, beat it convincingly on hierarchical F1 (which weights wrong-parent errors more than wrong-sibling errors), cut p99 latency by at least 2×, and reduce the rule-maintenance surface (measured in lines of post-processing code per parent and in cross-parent rule collisions) to near zero.

---

# 2. Assumptions

The PDF brief leaves several production specifics open. The following defaults are locked in for the remainder of this document; each can be revised without changing the overall design.

| # | Assumption | Default value | Rationale |
|---|------------|---------------|-----------|
| 1 | Number of parent categories | ~10 | Stated in CS1 context; matches typical BFSI doc-family count |
| 2 | Number of leaf categories | ~50 | From the brief |
| 3 | Hierarchy depth | 2 levels (parent → child) | Brief says "categories grouped under parent entities" |
| 4 | Children per parent | 3–8 (mean ≈ 5) | Typical for BFSI (Bank Stmts has ~6, Identity has ~5, Tax has ~5) |
| 5 | Children mutually exclusive within parent | Yes (single-label) | Standard for doc-type classification |
| 6 | Throughput | 1M documents/day | Carried from CS1 |
| 7 | Serving infra | CPU-first, x86, ONNX runtime | Cost-efficient for BFSI, matches likely Think360 deployment |
| 8 | Latency SLA | p50 ≤ 30 ms, p95 ≤ 60 ms, p99 ≤ 100 ms | Conservative for OCR-fed pipelines; aggressive enough to need design effort |
| 9 | Languages | English + Hindi + Hinglish (mixed-script) | BFSI India |
| 10 | Existing labelled corpus | Reusable; ~200k–500k labelled docs | Inherited from flat-classifier project |
| 11 | Document length | Median ~400 tokens after OCR; 95th pct ~1500 tokens | Page-level model, not full-doc |
| 12 | Online vs batch | Both — same model serves real-time and overnight batch |
| 13 | Backbone family | Multilingual MiniLM / IndicBERT-Distilled, 6-layer student | Latency-first selection |
| 14 | Teacher model (for distillation) | XLM-R-large or IndicBERT-base | Standard distillation setup |
| 15 | Flat-baseline F1 (assumed reference) | ~0.82 macro-F1, ~0.88 micro-F1 | Plausible BFSI baseline; absolute number doesn't change the design |

These align with the CS1 assumptions where they overlap, so the same MLOps stack and labelled-data infrastructure carry forward.

---

# 3. Approach Selected

## 3.1 Three approaches considered

**Approach A — Two-stage cascade.** A small parent classifier runs first, then routes to one of N per-parent child classifiers. Lowest parent-stage latency, natural early exit, but error propagation: a wrong parent prediction is unrecoverable, the child classifier never even sees the right options. Each child model is a separate artifact with its own training, deployment, and monitoring overhead.

**Approach B — Multi-task shared encoder with parent and child heads.** One encoder feeds two linear heads (parent and child), trained jointly with a hierarchical loss. The child head's softmax is masked at inference by the predicted parent. End-to-end trainable, no error cascade in training, single deployment artifact, but a slightly larger inference footprint than A's parent-only path because the child head always runs.

**Approach C — Conditional routing with rule-based parent + learned children.** A fast rule/keyword router selects parent, then a learned child model runs. Parent stage near-zero latency, fully explainable. But the parent router is brittle (the entire premise of the redesign is that keyword rules are the problem), and adding a new parent category requires hand-authored rules.

## 3.2 Selection — Approach B with two enhancements

**Approach B is the right backbone.** It avoids the cascade's error-propagation failure mode, keeps the system as one deployable artifact, and trains end-to-end on a single hierarchical loss. The latency overhead vs Approach A is a 50-output linear layer over a CLS embedding — sub-millisecond on CPU, negligible against the encoder cost.

But B alone doesn't solve latency. So the chosen approach is **B + two layers of latency engineering**:

- **Distillation + quantization + ONNX runtime** for the encoder, the actual latency bottleneck.
- **Early-exit gating on parent confidence**, which lets very confident predictions skip the rest of the encoder via internal early-exit classifiers (DeeBERT-style).

The conditional post-processing layer sits behind the model: a registry of per-parent post-processing modules, dispatched by predicted parent, each module owning the rules for its document family.

## 3.3 Comparison summary

| Dimension | A: Cascade | B+: Shared encoder + early exit | C: Rule router + child model |
|---|---|---|---|
| End-to-end trainable | No | **Yes** | No |
| Error propagation | Hard cascade | **Mitigated by joint training** | Hard cascade |
| Latency floor | Lowest | **Low (with early exit)** | Lowest |
| New parent onboarding | New child model | **Add column to child head + retrain** | New rules |
| Deployment artifacts | 1 + N | **1** | 1 + rules |
| Explainability | Per-stage | **Per-stage + attention** | Highest |
| Maintenance burden | High | **Low** | Medium |

---

# 4. Architecture and Flow

## 4.1 Model architecture

A single multilingual encoder produces a `[CLS]` embedding `e ∈ R^d`. Two linear heads consume `e`:

- **Parent head** `W_p ∈ R^(d × P)` produces logits over `P ≈ 10` parent categories.
- **Child head** `W_c ∈ R^(d × C)` produces logits over all `C ≈ 50` leaf categories.

A **hierarchy mask** `M ∈ {0, 1}^(P × C)` encodes the tree: `M[p, c] = 1` iff child `c` belongs to parent `p`. At inference, `child_logits` are masked by the predicted parent's row: children outside that parent are set to `-∞` before softmax.

```
         ┌──────────────────────────┐
         │   Multilingual encoder   │   (MiniLM-L6, distilled, INT8)
         │   (text → e ∈ R^384)     │
         └──────────┬───────────────┘
                    │ e
          ┌─────────┴─────────┐
          │                   │
   ┌──────▼──────┐     ┌──────▼──────┐
   │ Parent head │     │ Child head  │
   │ W_p (d×10)  │     │ W_c (d×50)  │
   └──────┬──────┘     └──────┬──────┘
          │                   │
      parent_logits      child_logits
          │                   │
          │            ┌──────▼──────┐
          └───────────▶│ Mask by p̂   │   M[p̂, :]
                       │ then softmax│
                       └──────┬──────┘
                              │
                          child_probs
```

### Why a single big child head, not per-parent heads

Per-parent linear heads would mean variable architecture: `parent_1` predicts over 6 children, `parent_2` over 4, etc. This complicates batching across mixed-parent batches, requires dynamic graph construction, and makes export to ONNX awkward. A single `W_c ∈ R^(d × 50)` is one matmul, batches uniformly, exports cleanly, and the hierarchy mask handles scope at zero parameter cost. The minor disadvantage — children compete across parents during training — is removed by masking the child loss too (see §4.2).

## 4.2 Hierarchical loss

Training jointly optimizes:

```
L = α · CE(parent_logits, y_parent)
  + β · CE(masked_child_logits, y_child)
  + γ · consistency_loss(parent_probs, child_probs)
```

- **Parent CE** gives the encoder direct supervision on the coarse split.
- **Masked child CE** restricts the child's competition to siblings within the true parent during training (using the gold parent's mask row), so the child head learns sibling-discrimination features rather than re-learning parent splits.
- **Consistency loss** penalizes the case where the argmax parent disagrees with the parent of the argmax child:

```
consistency_loss = Σ_c child_probs[c] · (1 − parent_probs[parent_of(c)])
```

This is differentiable, soft, and pushes the heads to agree without requiring hard argmax.

Default weights: `α = 1.0, β = 1.0, γ = 0.3`. Tuned on held-out validation.

### Why this loss and not a simple sum of two CEs

Two independent CEs can train heads that disagree at inference (parent says *Tax*, child argmax says *Savings Stmt*). The consistency term is the cheap fix; on BFSI hierarchies it cuts disagreement-at-inference rate from ~3–5% to under 1% in published hierarchical-classification work (Wehrmann et al. 2018, similar setups), and on a tree this shallow the regularizer effect is small enough not to hurt within-parent accuracy.

## 4.3 Early-exit for latency

The encoder gets internal parent classifiers attached after layers 2 and 4 (the full encoder is 6 layers). At inference, after layer 2's CLS embedding, the early parent classifier emits `parent_probs_early`. If `max(parent_probs_early) > τ_early` (default 0.97), the system commits to that parent, skips layers 3–6, and runs only the child head over the early CLS embedding.

```
Token IDs ─▶ Layer 1 ─▶ Layer 2 ─▶ early parent clf ─▶ confident? ─yes─▶ child head ─▶ done
                                                            │
                                                            no
                                                            ▼
                                  Layer 3 ─▶ Layer 4 ─▶ early parent clf ─▶ confident? ─yes─▶ child head ─▶ done
                                                                                │
                                                                                no
                                                                                ▼
                                                          Layer 5 ─▶ Layer 6 ─▶ full parent + child heads ─▶ done
```

Empirically (DeeBERT, FastBERT papers; same effect should hold here given how "obvious" parent classification is for documents like Aadhaar or PAN), 40–60% of documents exit at layer 2, another 20–30% at layer 4, and only the remaining 15–30% need the full forward pass. This pulls p50 latency down sharply while keeping p99 close to the full-model latency.

The threshold `τ_early` is tuned on the validation set so that early-exit decisions match full-model decisions in ≥ 99.5% of cases — an explicit safety floor.

## 4.4 Conditional post-processing layer

The current rule file is replaced with a **registry of per-parent processors**:

```
post_processors/
    __init__.py          # registry, dispatch
    bank_statements.py   # rules for Savings/Current/Credit-Card stmts
    identity_docs.py     # rules for PAN/Aadhaar/Voter/Passport
    tax_docs.py          # rules for ITR-1/2/3, Form 16, GST
    payslips.py
    insurance.py
    loan_apps.py
    invoices.py
    contracts.py
    miscellaneous.py
    _shared.py           # date/amount/PAN regex helpers, used by many
```

Each module exposes:

```python
def process(text: str,
            prediction: HierPrediction,
            metadata: DocMetadata) -> HierPrediction:
    """Refine the prediction using rules scoped to this parent."""
```

The dispatcher picks the module by predicted parent:

```python
def post_process(text, pred, meta):
    module = REGISTRY[pred.parent]   # O(1) dict lookup
    return module.process(text, pred, meta)
```

### What this buys

- **Scoped rules.** A rule that disambiguates *Savings* vs *Current* never fires on tax documents, because the dispatcher won't even load that module for a tax-parent prediction.
- **Independent ownership.** The Bank-Statements module can be owned and reviewed by the bank-statements squad; the Tax module by the tax-docs squad. Rules-file merge conflicts disappear.
- **Per-parent test isolation.** Each module has its own test suite; CI can run them in parallel and report per-parent regression risk.
- **Clean rollout.** Modules can be A/B-flagged independently. Rolling out a new tax-rule doesn't touch any other parent's behavior.

### Rule promotion criteria

Rules are still authored by humans, but each rule must declare:
- Parent scope (which file it lives in)
- Trigger conditions (regex, keyword set, predicted-child set)
- Override action (force child label, raise confidence, abstain)
- Test cases (positive + negative examples)

CI rejects rules without test coverage and rules whose trigger conditions match documents outside the declared parent scope.

## 4.5 End-to-end inference flow

```
                ┌──────────────────────────┐
   raw text ──▶ │ Cache lookup (hash → pred) │ ──hit──▶ return cached
                └────────────┬───────────────┘
                             │ miss
                             ▼
                ┌──────────────────────────┐
                │ Tokenize (max 256 tokens) │
                └────────────┬──────────────┘
                             ▼
                ┌──────────────────────────┐
                │ Encoder forward          │
                │  with early-exit checks  │
                │  at L2 and L4            │
                └────────────┬─────────────┘
                             ▼
                ┌──────────────────────────┐
                │ Parent head + Child head │
                │ Hierarchy mask + softmax │
                └────────────┬─────────────┘
                             ▼
                ┌──────────────────────────┐
                │ Conditional post-process │
                │ dispatch by parent       │
                └────────────┬─────────────┘
                             ▼
                ┌──────────────────────────┐
                │ Calibration + thresholds │
                └────────────┬─────────────┘
                             ▼
                       final prediction
                       + write to cache
```

## 4.6 Latency budget

Target p99 ≤ 100 ms. Realistic budget on x86 CPU with INT8 ONNX runtime, batch size 1:

| Stage | p50 budget | p99 budget | Notes |
|---|---|---|---|
| Cache lookup | < 1 ms | < 1 ms | LRU + Redis for cross-instance |
| Tokenizer | 1–2 ms | 4 ms | HF Fast tokenizer, sometimes a P99 spike on long docs |
| Encoder (early exit @ L2) | 6 ms | 10 ms | applies to ~50% of traffic |
| Encoder (early exit @ L4) | 12 ms | 18 ms | applies to ~25% |
| Encoder (full L6) | 22 ms | 35 ms | applies to ~25% |
| Heads + masking | < 1 ms | 1 ms | two small linears |
| Post-processing dispatch | 2 ms | 8 ms | most modules are regex-light |
| Calibration + threshold | < 1 ms | 1 ms | |
| **End-to-end** | **~15 ms** | **~55 ms** | **Comfortably under 100 ms** |

Cache hit-rate of even 10% (realistic for re-uploads, retried documents, dedup) brings the *effective* p50 closer to 12 ms.

## 4.7 Migration plan

The redesign is rolled out in four phases. Phase boundaries are explicit so that each phase produces independent value and can be paused without leaving the system in a bad state.

| Phase | Weeks | Deliverable | Exit criterion |
|---|---|---|---|
| **1. Hierarchical model offline** | 1–2 | Shared encoder + parent/child heads trained on existing corpus; offline benchmark vs flat baseline | Hierarchical-F1 ≥ flat-F1 + 2 pts; per-parent F1 reported |
| **2. Conditional post-processing** | 3–4 | Existing rules refactored into per-parent modules; dispatcher live; legacy rule file deprecated | Zero cross-parent rule collisions in CI; rule-test coverage ≥ 90% |
| **3. Latency optimization** | 5–6 | Distillation from teacher; ONNX export + INT8 quantization; early-exit classifiers trained | p99 ≤ 100 ms on production-shaped traffic; accuracy drop ≤ 0.5 pt |
| **4. Shadow → A/B → rollout** | 7–9 | Shadow deployment, then 5%→25%→50%→100% traffic | Champion/challenger gate met at each step (see §6) |

Phase 1 already provides value (better accuracy) without touching infra. Phase 2 already provides value (cleaner rules, fewer regressions) without touching latency. Phase 3 already provides value (faster serving) without touching the rule layer. The phases compose, but they don't *block* each other on the value side.

## 4.8 Evaluation and validation strategy

Before the redesign sees real traffic, it must clear three independent layers of validation. Each layer can fail-fast without burning the next layer's effort. The full picture pulls together pieces that live in §4.7 (phasing), §6 (metric targets), and §7.4 (migration risks); this section consolidates them into one narrative.

**Layer 1 — Offline benchmark on the frozen evaluation set.** The same hash-bucketed, MinHash-deduped, document-level eval set used for the flat baseline (carried from CS1 infrastructure) is the apples-to-apples comparator. The hierarchical model is scored on:

- Macro-F1 and Hierarchical-F1 (§6 metrics 1–2) against the flat baseline on the identical eval set
- Per-parent and within-parent child F1 (§6 metrics 3–4) — a model that wins on aggregate but loses on a parent must be investigated, not promoted
- Slice-level worst-case F1 (§6 metric 12) on the parent x child x language grid — same slicing infrastructure as CS1
- Parent-child consistency rate (§6 metric 5) — sanity check that the heads agree

Gate to pass to Layer 2: aggregate hierarchical-F1 >= flat-F1 + 2 pts, no parent-level F1 regression > 1 pt, no slice F1 below 0.70.

**Layer 2 — Behavior-preserving replay for post-processing.** When Phase 2 lands (rule refactor into per-parent modules), every rule's pre-refactor and post-refactor outputs must match on a frozen 10k-document replay set. Each disagreement is either a deliberate, justified change (logged with a reason) or a regression (blocks the phase). This is a stricter bar than aggregate metrics because rule-layer changes can be invisible in F1 averages but very visible to downstream consumers.

Gate to pass to Layer 3: zero unjustified replay disagreements; zero cross-parent rule collisions in CI (§6 metric 11); per-module rule precision >= 0.95 (§6 metric 10).

**Layer 3 — Shadow deployment.** Before any traffic split, the new system runs against real production traffic with its predictions logged but not consumed downstream. Shadow runs for at least one full business cycle (1 week of traffic — covers weekday/weekend mix, end-of-month batch spikes, BFSI seasonal patterns). During shadow:

- Predictions are compared against the current production model on every request
- Disagreement rate is reported per parent, per language, and per slice
- Latency p50/p95/p99 (§6 metrics 6–8) measured on production-shaped load
- Early-exit decisions audited on a sampled 1% of traffic against a forced full-forward counterfactual (§7.1 safety net)

Gate to pass to Layer 4: latency targets met on real traffic shape; disagreement rate stable and explainable; no slice with disagreement rate > 5% that the team cannot account for.

**Layer 4 — Staged A/B rollout with automatic rollback.** Traffic is shifted in steps: 5% -> 25% -> 50% -> 100%, with each step holding for a defined soak period (typically 48–72 hours). At every step the champion/challenger gate (§6 targets) must hold *per slice*, not just in aggregate — a slice-level regression invisible in aggregate is the §7.4 failure mode this gate is designed to catch. Automatic rollback triggers on:

- Any §6 alert threshold tripping in any slice
- Latency p99 exceeding SLA for more than 5 minutes sustained
- Downstream consumer error rate increasing > 2x baseline

Gate to pass to 100% rollout: all §6 metrics meeting target at the previous step, with at least one full business cycle observed.

**What gets reported back during transition.** Both flat-F1 and hierarchical-F1 are reported side-by-side throughout Phase 4. Hierarchical-F1 is the headline going forward (§7.4), but stakeholders comparing against historical flat-F1 numbers need the bridge. Once at 100% for two business cycles, flat-F1 reporting is retired.

This four-layer structure means a regression caught in Layer 1 never burns Layer 2 effort; a regression caught in Layer 3 never reaches a single real user.

---

# 5. Tools and Frameworks per Stage

| Stage | Tools | Why |
|---|---|---|
| Tokenization | HF `tokenizers` (Rust-backed) | 5–10× faster than Python tokenizer, pre-tokenized cache support |
| Backbone (student) | MiniLM-L6 (multilingual) or IndicBERT-distilled | 22M params, 6 layers, well-supported by ONNX |
| Backbone (teacher, distillation) | XLM-R-large or IndicBERT-base | Strong multilingual baseline for Indian-language fine-tuning |
| Hierarchical training loop | PyTorch Lightning | Clean separation of model, data, training; handles distributed trivially |
| Early-exit training | DeeBERT-style implementation; HuggingFace `transformers` patch | Adds intermediate classifiers without forking the model |
| Distillation | `textbrewer` or HF distillation scripts | KL-divergence + hidden-state matching out of the box |
| Quantization | ONNX Runtime dynamic INT8 | No retraining required; ~2× speedup with < 0.5 pt accuracy loss typical |
| Serving | ONNX Runtime + FastAPI; Triton optional for higher throughput | CPU-first, batchable, supports dynamic batching |
| Caching | Redis (LRU per-instance) + content hash | Cheap, observable, evictable |
| Calibration | Temperature scaling on parent and child softmaxes | One scalar per head, trained on held-out set |
| Post-processing | Plain Python modules + a registry; pytest per module | No DSL needed; rules read like code, owned per-parent |
| Evaluation | `scikit-learn`, `seqeval`-style hierarchical metrics, custom hierarchical-F1 | Re-uses CS1 stack |
| Slice-based eval | Same slicing infra as CS1 (entity/doc-subtype/language grid → here it's parent/child/language) | No reinvention |
| Experiment tracking | MLflow or Weights & Biases (whichever Think360 standardizes on) | Run comparisons, model registry, lineage |
| Model registry | MLflow Model Registry | Champion/challenger lifecycle |
| Shadow + A/B traffic split | Existing serving layer with traffic-routing flag (e.g., LaunchDarkly or in-house) | Standard rollout pattern |
| Latency benchmarking | `locust` for load shape; custom p50/p95/p99 reporter | Reproducible perf gates |
| Drift / continuous eval | Carry from CS1 (PSI, prediction-distribution, agreement signals) | Same infra |

The deliberate non-choice: no Snorkel-style weak supervision here. CS1 needed it because NER labelling is per-token expensive; document classification is single-label per doc and the existing labelled corpus is large enough.

---

# 6. Pipeline-Level Success Metrics

Each metric has a target and an alert threshold. Targets gate Phase 4 promotion.

| # | Metric | Target | Alert |
|---|---|---|---|
| 1 | Macro-F1 (leaf level) | ≥ flat baseline + 2.0 pt | Drop > 1 pt vs baseline |
| 2 | Hierarchical-F1 (Wu et al. metric, weighted by tree depth) | ≥ flat baseline + 4.0 pt | Drop > 2 pt vs baseline |
| 3 | Parent-level accuracy | ≥ 0.97 | < 0.95 |
| 4 | Within-parent child accuracy (averaged) | ≥ 0.92 | < 0.88 |
| 5 | Parent–child consistency rate (argmax parent matches argmax child's parent) | ≥ 0.995 | < 0.99 |
| 6 | p50 latency | ≤ 30 ms | > 40 ms |
| 7 | p95 latency | ≤ 60 ms | > 80 ms |
| 8 | p99 latency | ≤ 100 ms | > 130 ms |
| 9 | Throughput at SLA | ≥ flat baseline | Drop > 10% |
| 10 | Post-processing rule precision (rule fired → correct override) | ≥ 0.95 per module | < 0.90 |
| 11 | Cross-parent rule collisions (rules from module A firing on module B documents) | 0 | > 0 (CI gate) |
| 12 | Slice-level worst-case F1 (lowest slice in the parent×child×language grid) | ≥ 0.70 | < 0.65 |

Hierarchical-F1 is the headline metric. It penalizes wrong-parent errors more than wrong-sibling errors, which matches business cost — getting the parent right and the child wrong is recoverable downstream (the workflow knows it's a tax document, just not which one); getting the parent wrong sends the document down the wrong pipeline entirely.

---

# 7. Tradeoffs and Risks

## 7.1 Architectural risks

**Risk: Hierarchical loss converges to "always predict modal parent."** Mitigation: class-balanced sampling per parent, weighted CE, monitor per-parent recall during training, early stopping on min per-parent F1 not on macro-F1.

**Risk: Early-exit confidence is overconfident on out-of-distribution docs.** A document that the model has never seen (new parent, new vendor, new layout) can produce a high but spurious early-exit score. Mitigation: deep-ensemble or MC-dropout uncertainty on the early-exit head, fall back to full forward pass when uncertainty is high. Additional safety net: log all early-exit decisions with their full-forward counterfactual on a sampled 1% of traffic, alert if disagreement rate climbs.

**Risk: Single-head child classifier under-utilizes parent signal.** The child head sees the same `e` regardless of predicted parent. Mitigation: optionally feed parent probabilities into the child head as conditioning (concatenation or FiLM-style modulation). Worth trying if Phase-1 within-parent accuracy underperforms; not the default since it adds complexity.

## 7.2 Post-processing risks

**Risk: Module boundaries leak.** A rule legitimately needs a fact about a sibling module (e.g., a bank-statement rule wants to know "is this also flagged as ID document?"). Mitigation: explicit cross-module API in `_shared.py`; cross-module dependencies declared, reviewed, and tested. Default stance: deny — a rule that needs cross-parent info is usually a sign that the parent boundary is wrong.

**Risk: Refactoring legacy rules introduces subtle regressions.** Mitigation: golden-dataset replay — every rule's pre-refactor and post-refactor outputs must match on a frozen 10k-doc replay set, exceptions justified per-rule.

**Risk: Per-parent module ownership creates coordination overhead.** Mitigation: a small platform team owns the dispatcher and `_shared.py`, parent teams own their own modules. Document SLAs for cross-module changes.

## 7.3 Latency risks

**Risk: Distillation drops accuracy below acceptable.** Mitigation: distill in two steps (large teacher → medium student → small student) if needed; keep a quality gate at each step. Roll back to medium student if small student misses gate.

**Risk: ONNX export breaks on hierarchy mask op.** Mitigation: implement mask as a fixed buffer (registered as constant) rather than a dynamic op; verified ONNX export is part of CI.

**Risk: Quantization-induced calibration drift.** INT8 quantization can shift softmax temperatures. Mitigation: re-calibrate temperature scaling after quantization on the held-out set.

**Risk: Cache poisoning if upstream OCR changes.** A normalized-text hash that includes OCR version prevents stale cache hits across OCR upgrades.

## 7.4 Migration risks

**Risk: Phase 4 traffic split exposes a regression that didn't show offline.** Mitigation: shadow phase before A/B (model runs on real traffic but its predictions don't go to downstream consumers), automatic rollback if any alert metric trips in any traffic slice, not just aggregate.

**Risk: Stakeholder confusion about hierarchical-F1 vs flat-F1.** Mitigation: report both during the transition; document why hierarchical-F1 is the headline going forward; do not claim hierarchical-F1 wins as flat-F1 wins.

## 7.5 Per-phase risks

| Phase | Top risk | Mitigation |
|---|---|---|
| 1 | Hierarchical loss tuning takes longer than 2 weeks | Scope: ship without consistency loss in Phase 1, add in Phase 1.5 if needed |
| 2 | Refactoring touches every rule, big diff | Refactor parent-by-parent, one PR per parent module, behavior-preserving guarantees per PR |
| 3 | INT8 + early-exit interactions are hard to debug | Test early exit pre-quantization first; quantize once exit is stable |
| 4 | A/B reveals slice-level regressions invisible in aggregate | Slice-level alerting from day 1 of A/B, not just aggregate |

---

# 8. Worked Example — *Form 16* vs *ITR-2* in Hinglish

A representative inference path that exercises every component.

**Input.** A 2-page document, OCR'd, ~700 tokens, mixed Hindi/English/Hinglish. Header reads "Form No. 16 — Salary TDS Certificate"; body contains employer info, salary breakup, TDS deducted. The flat baseline historically confuses this with *ITR-2* because both contain salary and tax-deduction tables.

**Step 1 — Cache lookup.** Hash of normalized text doesn't hit. Continue.

**Step 2 — Tokenize.** 700 tokens → truncated to 256 (header + first page covers the discriminative content).

**Step 3 — Encoder forward with early exit.**
- Layer 2 CLS → early parent classifier → `parent_probs_early = [Tax: 0.96, BankStmt: 0.02, …]`. Max is 0.96, just below `τ_early = 0.97`. Continue to layer 4.
- Layer 4 CLS → early parent classifier → `parent_probs_early = [Tax: 0.99, …]`. Above threshold. Commit to *Tax* parent, skip layers 5–6.

**Step 4 — Heads.**
- Parent: *Tax Documents* (probability 0.99).
- Child head over all 50 categories, masked to the 5 children of *Tax* (`ITR-1, ITR-2, ITR-3, Form 16, GST Return`):
  ```
  child_probs (masked, normalized): {Form 16: 0.74, ITR-2: 0.21, ITR-1: 0.03, ITR-3: 0.01, GST: 0.01}
  ```
- Argmax: *Form 16*.

**Step 5 — Post-processing dispatch.** Parent is *Tax*, so `tax_docs.process(...)` is called.

`tax_docs.process` runs three rules:
- Rule T1: "If document contains 'Form No. 16' or 'फॉर्म 16' as a header AND child ∈ {Form 16, ITR-1, ITR-2}, force child = Form 16, raise confidence to 0.95." → fires, raises Form 16 to 0.95.
- Rule T2: "If document contains 'ITR-V' marker, force ITR." → does not fire.
- Rule T3: "Date validation — financial year on document must match TDS year." → passes.

**Step 6 — Final prediction.** `(parent=Tax Documents, child=Form 16, p_parent=0.99, p_child=0.95)`. Cached.

**End-to-end latency for this document:** ~14 ms (early exit at L4 + tax-module rules are fast).

**Why the flat baseline got this wrong.** The flat 50-way softmax was forced to discriminate *Form 16* from all 50 categories simultaneously; *ITR-2* shared salary-table embeddings strongly enough to occasionally win. The hierarchical model first commits to *Tax*, then competes only among *Tax* children — a 5-way decision where *Form 16*'s header signal is decisive. Then the *Tax* post-processing module enforces the header rule with no risk of misfiring on bank statements.

This is the design's core argument in miniature: **separate the easy decision from the hard decision, scope the rules to the family, and budget latency at the layer that matters**.

---

# Appendix — Glossary

- **Flat classifier.** A single softmax over all leaf categories, ignoring any parent grouping.
- **Hierarchical classifier.** A classifier that explicitly represents the parent→child structure, either via cascade, joint heads, or routing.
- **Hierarchy mask** `M`. A `P × C` binary matrix where `M[p, c] = 1` iff child `c` is under parent `p`; used to restrict child softmax to siblings of the predicted parent.
- **Hierarchical-F1.** F1 computed where wrong-parent errors are weighted more than wrong-sibling errors. Standard formulations: Wu et al. (2005), or Kosmopoulos et al. (2015).
- **Consistency loss.** A soft penalty pushing argmax parent and argmax child to agree, used during training.
- **Early exit.** A model architecture pattern where intermediate-layer classifiers can terminate the forward pass early if confidence is high enough.
- **DeeBERT / FastBERT.** Published early-exit variants for BERT-family encoders.
- **τ_early.** Threshold on max early-classifier probability above which the model commits to the prediction without finishing the forward pass.
- **Distillation.** Training a small "student" model to match a large "teacher" model's outputs (and optionally hidden states), preserving accuracy at lower cost.
- **Quantization (INT8).** Representing weights and activations as 8-bit integers instead of 32-bit floats, reducing latency and memory at small accuracy cost.
- **ONNX Runtime.** A cross-platform inference engine that runs ONNX-format models with CPU optimizations and quantization support.
- **Conditional post-processing.** Rules that activate based on a model output (here, the predicted parent), instead of running on every document.
- **Per-parent module.** A self-contained Python module owning all post-processing rules for one parent category.
- **Cross-parent rule collision.** A rule from one parent's module unintentionally firing on documents predicted under a different parent.
- **Champion / challenger.** A rollout pattern where a new model serves a fraction of traffic (challenger) alongside the current production model (champion); promotion happens when challenger meets gate metrics.
- **Calibration (temperature scaling).** Dividing logits by a learned scalar `T` before softmax to fix systematic over- or under-confidence.
- **Slice-level evaluation.** Reporting metrics on slices of the data (e.g., parent × language) rather than only aggregate, to catch regressions hidden in aggregate metrics.
- **Hierarchical-F1 vs Macro-F1.** Macro-F1 averages per-class F1 ignoring tree structure; Hierarchical-F1 uses tree distance to weight errors. The two can disagree, and hierarchical-F1 better matches business cost in this domain.
