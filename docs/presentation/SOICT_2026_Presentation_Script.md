# English Presentation Script for SOICT 2026

**Speaker copy | 14 slides | Research presentation**

> Pronunciation hints are included in parentheses where useful. Parenthetical number readings are rehearsal aids and do not need to be spoken if they interrupt delivery.

## Slide 1: Title & Introduction

**Slide Title:** Campus Log Anomaly Detection under Proxy Labels: Validity Limits of Archive Splits and Masked TCN–Transformers

**Spoken Script:**
"Good morning, members of the committee and fellow researchers. Today, I am presenting our work titled: Campus Log Anomaly Detection under Proxy Labels: Validity Limits of Archive Splits and Masked TCN–Transformers. This research was conducted by Hoang Tu Trinh, Thanh Tien Cao, and Associate Professor Ha Manh Tran from the Faculty of Information Technology at HUFLIT (H-U-F-L-I-T) in Ho Chi Minh City, Vietnam.

In modern AIOps (A-I-Ops) systems, deep learning models are widely used to detect abnormal log patterns automatically. However, our main thesis today is that evaluation validity must come before any architectural claims. We will demonstrate how standard evaluation protocols can create deceptive performance metrics."

---

## Slide 2: Three Failure Modes in Log Evaluation

**Slide Title:** When a Strong Score Tells the Wrong Story

**Spoken Script:**
"To understand why current evaluation metrics can be misleading, we identify 3 (three) critical failure modes:

First, archive packaging order does not equal wall-clock event time. Splitting log data by raw archive order or ZIP (zip) file sequence creates artificial, pseudo-temporal sequences that never occurred in real system operation.

Second, proxy labels do not equal verified security incidents. Heuristic rules based on HTTP (H-T-T-P) 4xx (four hundred level) or 5xx (five hundred level) status codes and firewall keywords describe rules of thumb, not ground-truth incidents verified by a security operations center (S-O-C) analyst.

Third, a high F1 (F-one) score does not imply useful anomaly ranking. Broad label windowing makes positive anomalies dominant, artificially elevating simple, unlearned baseline predictors.

Our core takeaway is straightforward: before we trust high accuracy scores, we must rigorously audit the evaluation protocol itself."

---

## Slide 3: Research Questions

**Slide Title:** Research Questions (RQ1, RQ2, RQ3)

**Spoken Script:**
"Rather than proposing a new state-of-the-art model, our paper investigates the validity of the measurement harness through 3 (three) core research questions:

Research Question 1 (R-Q-one): How much do OR-window (O-R window) proxy labels inflate anomaly prevalence and trivial baseline performance compared to stricter k-of-L (k-of-L) aggregation rules?

Research Question 2 (R-Q-two): How do model rankings and conclusions change when we move from an archive-order split in Protocol A (Protocol A) to a decontaminated backup-day holdout in Protocol B (Protocol B)?

Research Question 3 (R-Q-three): Does adding a Causal Temporal Convolutional Network, or TCN (T-C-N), branch justify its heavy inference cost during leave-one-out pseudo-log-likelihood scoring?"

---

## Slide 4: Data & Proxy Labeling

**Slide Title:** Data and Proxy Labeling

**Spoken Script:**
"Our evaluation uses a selective production dataset extracted from HUFLIT (H-U-F-L-I-T) campus daily backup archives across 5 (five) backup days.

From this stream, we retain exactly 1,000,000 (one million) unique raw syslog lines for Protocol B (Protocol B), while skipping 262,194 (two hundred sixty-two thousand, one hundred ninety-four) duplicate raw lines. We group logs into sliding template windows of length L = 20 (L equals twenty) with a stride of S = 10 (S equals ten).

For labeling, a raw log line is proxy-positive if an HTTP (H-T-T-P) error status, deny field, or failure keyword is triggered. Crucially, under standard OR-windowing (O-R windowing), an entire 20-line (twenty-line) window is labeled positive if ANY single line inside it is positive."

---

## Slide 5: Comparing Two Evaluation Protocols

**Slide Title:** Two Protocols. Different Conclusions.

**Spoken Script:**
"We contrast 2 (two) evaluation setups:

In Protocol A (Protocol A), records are split by archive order into 80% (eighty percent) training, 10% (ten percent) validation, and 10% (ten percent) testing. This creates severe validation contamination: our exact hash audit reveals that 36.235% (thirty-six point two three five percent) of distinct validation lines also appear in the training split.

To address this, we introduce Protocol B (Protocol B), which jointly applies 3 (three) decontamination measures:
Number 1: Exact SHA-1 (S-H-A one) line deduplication.
Number 2: Source-bounded windows that never cross backup day or service boundaries.
Number 3: Strict backup-day holdout, placing June 15th to 17th (June fifteenth to seventeenth) in train, June 18th (June eighteenth) in validation, and June 19th (June nineteenth) in test."

---

## Slide 6: The OR-Label Inflation Trap

**Slide Title:** The OR-Label Inflation Trap

**Spoken Script:**
"Slide 6 illustrates how OR-windowing (O-R windowing) distorts anomaly rates.

When a window is marked positive if at least 1 (one) out of 20 (twenty) lines triggers a proxy rule, the theoretical positive prevalence under independence is given by 1 minus (1 minus p) to the power of 20 (one minus, open parenthesis, one minus p, close parenthesis, to the twentieth power). With a line-level positive rate p = 0.0796 (p equals zero point zero seven nine six), the predicted window prevalence is approximately 0.81 (zero point eight one).

In practice, Protocol A (Protocol A) exhibits an observed test prevalence of 80.5% (eighty point five percent). Under this high prevalence, a trivial 'always-anomaly' baseline—which blindly predicts every window as anomalous—achieves an artificially inflated F1 (F-one) score of 0.892 (zero point eight nine two), despite having zero actual ranking capability!

In a separate Protocol B (Protocol B) sensitivity analysis using reconstructed line labels and fixed PCA scores (seed 42), stricter k-of-L (k-of-L) aggregation reduces test prevalence from 56.4% (fifty-six point four percent) at 1-of-20 (one-of-twenty), to 45.3% (forty-five point three percent) at 2-of-20 (two-of-twenty), and 38.7% (thirty-eight point seven percent) at 3-of-20 (three-of-twenty)."

---

## Slide 7: The Measured Technical Pipeline

**Slide Title:** The Measured Detection Pipeline

**Spoken Script:**
"Our detection pipeline consists of 3 (three) main stages:

Stage 1 (Stage one): Streaming Parsing. Raw syslog messages are parsed into template ID sequences using a custom positional similarity parser with regex masking and a 0.5 (zero point five) similarity threshold, rather than Drain3 (Drain-three).

Stage 2 (Stage two): Sequence Detection. We extract 20-token (twenty-token) sliding windows, dynamically replace 15% (fifteen percent) of the input tokens with a reserved MASK token, and pass them through a Transformer encoder with an optional Causal TCN (T-C-N) layer.

Stage 3 (Stage three): Root Cause Analysis. We provide a conceptual prompt and schema mock for LLM (L-L-M) narration. We emphasize that Stage 3 (Stage three) is a design-only framework and was not empirically measured with live LLMs in this paper."

---

## Slide 8: Experimental Setup & Baselines

**Slide Title:** Evaluation: Compare Ranking, Calibration, and Cost

**Spoken Script:**
"We evaluate 5 (five) detector families across 5 (five) random seeds: 42, 101, 202, 303, and 404 (forty-two, one hundred one, two hundred two, three hundred three, four hundred four), trained for 6 (six) epochs on CPU (C-P-U) with 2 (two) threads.

The models include classic PCA (P-C-A) reconstruction, a DeepLog-style (Deep-Log style) LSTM (L-S-T-M), LogAnomaly-lite (Log-Anomaly lite), a Masked Transformer without TCN, and a Masked TCN–Transformer.

We report ROC-AUC (R-O-C A-U-C) for ranking ability, AUPRC (A-U-P-R-C) lift over test prevalence, F1 (F-one) at a fixed threshold of mu plus 3 sigma (μ + 3σ), diagnostic F1 (F-one) at a validation-tuned threshold, and batch-1 (batch-one) leave-one-out scoring latency."

---

## Slide 9: Protocol A Results

**Slide Title:** Protocol A: Apparently Strong Ranking, Misleading F1

**Spoken Script:**
"Looking at Protocol A (Protocol A) results, deep learning models appear to perform well at first glance. DeepLog-style (Deep-Log style) achieves the highest mean ROC-AUC (R-O-C A-U-C) of 0.781 ± 0.020 (zero point seven eight one plus or minus zero point zero two zero), followed by LogAnomaly-lite (Log-Anomaly lite) at 0.777 ± 0.045 (zero point seven seven seven plus or minus zero point zero four five), and the Masked Transformer at 0.769 ± 0.035 (zero point seven six nine plus or minus zero point zero three five).

However, at the fixed threshold of mu plus 3 sigma (μ + 3σ), EVERY model's F1 (F-one) score fails to beat the trivial 'always-anomaly' baseline score of 0.892 (zero point eight nine two). This shows that the high F1 baseline is strongly influenced by the 80.5% (eighty point five percent) test prevalence."

---

## Slide 10: Protocol B Results & Model Ranking Shifts

**Slide Title:** Protocol B: Detector Rankings Shift

**Spoken Script:**
"When we switch to Protocol B (Protocol B)—with exact deduplication and held-out backup days—the evaluation picture changes drastically.

First, deep masked models lose their ranking capability on unseen backup days: ROC-AUC (R-O-C A-U-C) drops to 0.493 ± 0.009 (zero point four nine three plus or minus zero point zero zero nine) for the Masked Transformer without TCN, and 0.532 ± 0.112 (zero point five three two plus or minus zero point one one two) for the Masked TCN–Transformer.

Second, classical models retain modest positive AUPRC (A-U-P-R-C) lifts: +0.138 (plus zero point one three eight) for DeepLog-style (Deep-Log style) and +0.098 (plus zero point zero nine eight) for PCA (P-C-A). The detector ranking picture changes substantially under the decontaminated holdout."

---

## Slide 11: TCN Computational Cost Penalty

**Slide Title:** TCN Adds Cost Without a Reliable Gain

**Spoken Script:**
"Slide 11 evaluates the computational efficiency of adding a TCN (T-C-N) layer.

Measuring batch-1 (batch-one) leave-one-out pseudo-log-likelihood scoring latency on CPU (C-P-U) with 2 (two) threads:
The Masked Transformer without TCN requires 18.54 ms (eighteen point five four milliseconds) per batch.
Adding the Causal TCN (T-C-N) layer increases scoring latency to 51.11 ms (fifty-one point one one milliseconds) per batch.

The TCN model takes approximately 2.76 times as long to score each window, without a consistent detection or ranking improvement on the held-out backup day."

---

## Slide 12: Threshold Tuning vs Model Credibility

**Slide Title:** A Threshold Can Rescue F1 — But Not Credibility

**Spoken Script:**
"Slide 12 highlights the danger of threshold tuning.

At a fixed threshold of mu plus 3 sigma (μ + 3σ), most models suffer from near-zero recall, yielding low F1 (F-one) scores (for instance, 0.001 (zero point zero zero one) for the Masked Transformer and 0.151 (zero point one five one) for the TCN–Transformer).

However, if we select optimal thresholds on validation data and evaluate them on test data, all models achieve test F1 (F-one) scores between 0.729 (zero point seven two nine) and 0.745 (zero point seven four five). Notice how close these scores are to the trivial 'always-anomaly' baseline of 0.721 (zero point seven two one)!

This shows why threshold-tuned F1 must be interpreted alongside prevalence and ranking metrics; it does not, by itself, establish reliable anomaly detection."

---

## Slide 13: Threats to Validity

**Slide Title:** Threats to Validity — Stated Explicitly

**Spoken Script:**
"In the spirit of rigorous science, we explicitly document 6 (six) limitations:

1. Labels: We rely on HTTP (H-T-T-P) and keyword proxy labels, not SOC-adjudicated (S-O-C-adjudicated) ground truth.
2. Time: Backup-day folders represent collection periods, not verified event timestamps.
3. Splits: Protocol B (Protocol B) evaluates a single held-out day with joint decontamination factors.
4. Parser: We use a custom similarity parser with a 0.5 (zero point five) threshold without full parameter sweeps.
5. Scope: We evaluate selective campus extracts, not complete network telemetry.
6. System: The LLM (L-L-M) RCA (R-C-A) narration component is a design-only mock and remains unmeasured."

---

## Slide 14: Takeaways & Summary

**Slide Title:** Takeaways & Summary

**Spoken Script:**
"To conclude, our central message to AIOps (A-I-Ops) practitioners is: Before trusting a score, trust the evaluation.

We leave you with 3 (three) concrete recommendations:
First, always report test prevalence alongside trivial 'always-anomaly' baseline scores.
Second, keep sliding windows strictly source-bounded and audit for cross-split raw-line contamination.
Third, measure any neural architecture gain directly against its inference latency cost.

Thank you very much for your time and attention. I am now open to any questions from the committee."
