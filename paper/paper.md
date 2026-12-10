# Awake EEG-to-CLIP decoders do not transfer to dream reports: a pre-registered, well-powered null

**Draft v0.1, 2026-12-09.** Authors: [to fill]. Code and all results: [GitHub link to add]

## Abstract

Decoders trained on awake EEG can map brain activity into the CLIP image–text embedding space. It is tempting to apply them to sleep and "read" dream content. We tested this directly, with no training on sleep data.

**Method.**
- We trained EEG→CLIP decoders on THINGS-EEG2 (10 participants, 16,540 training images, 17 posterior channels).
- We applied them to the final 30 s of EEG before 155 awakenings (27 participants) in the Zhang & Wamsley (2019) dream dataset.
- For each awakening, we asked whether the decoded vector was closer to the CLIP text embedding of that awakening's own dream report than to other reports.
- The primary analysis was pre-registered before we looked at any dream data.

**Results.**
- **The primary test was null** (own-report percentile 0.496, chance 0.5; within-subject p = 0.45).
- **A diagnosis showed why the null was not yet informative.** The original decoder collapsed on sleep EEG, assigning nearly the same top concepts to every dream. Single-trial awake decoding in unseen people still worked, so the collapse was specific to sleep.
- **Hub removal fixed the collapse,** raising the number of distinct decoded concepts from 3 to about 130.
- **A stronger decoder raised the awake signal.** It was trained on single trials with an added text objective, and raised the awake single-trial, unseen-person text-matching effect from +0.046 to +0.128 above chance.
- **Neither decoder showed any dream transfer** across 16 exploratory variants (best estimate ≈ −0.03, SE ≈ 0.023).
- **What this excludes.** Transfer larger than roughly 10 % of the awake effect is ruled out for this pipeline.
- **A small below-chance tendency** is examined in a confound analysis (§5).

Wake-trained EEG decoders should not be assumed to read dreams. We release code, decoders and per-dream outputs.

## 1. Introduction

- **The idea.** Visual imagery during dreaming is thought to reuse perceptual cortex. If so, a decoder trained on awake perception might generalize to dreams.
  - fMRI work supports category-level wake→sleep-onset transfer (Horikawa et al., 2013).
  - Cued-sleep EEG work shows transfer for a handful of trained categories (Universal Sleep Decoder, arXiv 2309.16457).
- **What hasn't been tested.** Recent EEG→CLIP decoders (e.g. NICE, ATM) make open-vocabulary decoding possible. To our knowledge, no study has quantitatively tested whether such decoders, trained on awake data only, carry information about *natural, uncued* dream content.
  - Prior attempts were qualitative (DreamDiffusion on sleep EEG, arXiv 2407.02673).
  - Or they used the encoding direction without a decoding accuracy (dream-viewer).
- **What we do.**
  1. A pre-registered zero-shot test.
  2. A positive control establishing what effect size the decoder can deliver on single awake trials.
  3. A diagnosis and repair of a sleep-specific output collapse.
  4. A stronger decoder that gives the test real power.
  5. A confound analysis of a small below-chance tendency.

## 2. Data

- **Awake training data: THINGS-EEG2** (Gifford et al., 2022), using the official preprocessed release.
  - 10 participants; 17 posterior channels (Pz, P3, P7, O1, Oz, O2, P4, P8, P1, P5, PO7, PO3, POz, PO4, PO8, P6, P2).
  - 100 Hz, −0.2 to 0.79 s epochs.
  - 16,540 training images, 4 repetitions each.
  - 200 test images, 80 repetitions each. Test concepts are disjoint from training concepts.
- **Dream data: Zhang & Wamsley (2019),** from the DREAM database (CC-BY 4.0).
  - 308 awakenings from 28 participants, with 58-channel EEG at 400 Hz.
  - Awakening protocols: sleep onset (SO1–SO10), REM, NREM, and morning.
  - Each awakening has a transcribed report. Participants played a maze video game before sleep.
  - POz is missing and was replaced by the mean of PO3 and PO4.
- **Primary subset:** awakenings whose last scored epoch was sleep (N1, N2, N3 or REM) and whose report had at least 8 content words. **n = 155 from 27 participants** (N1 67, N2/N3 69, REM 19).

## 3. Methods

### 3.1 Decoders
- **Decoder A ("Step 2").**
  - Architecture: a NICE-style temporal–spatial convolutional encoder mapping a 17×100 epoch to a 768-d unit vector.
  - Training: symmetric InfoNCE against CLIP ViT-L/14 image embeddings, on 4-repetition averages; AdamW, lr 2e-4, early stopping on 74 held-out training concepts.
  - Normalization: per-participant channel z-scoring.
- **Decoder B ("Step 2c").** Built to match the dream setting:
  - **Data:** trained on single trials (each batch averages a random 1, 1, 2 or 4 repetitions), with augmentation (±50 ms shift, amplitude scaling, 10 % channel dropout, Gaussian noise).
  - **Architecture:** a channel-attention (ATM-style) transformer front end feeding a wider convolutional encoder.
  - **Objective:** an added cross-entropy term classifying the trial's concept against CLIP text embeddings of "a photo of a {concept}" for all training concepts (weight 0.5).
  - **Training and model selection:** 40 epochs with a cosine schedule; model selection by single-trial validation percentile.
- Final decoders were trained on all 10 participants.

### 3.2 Awake evaluation
- **Unseen-person (LOSO) evaluation** on participants 2, 4, 6 and 8.
- **Metric:** own-item percentile, i.e. the fraction of the 199 other test items whose target is less similar to the EEG embedding than the correct target (chance 0.5). This is the same metric used for dreams. Reported separately against image and text targets.
- **Settings:** single trials (k = 1, every repetition) and 80-trial averages.

### 3.3 Dream pipeline
1. Average reference, 0.5–40 Hz band-pass, resample to 100 Hz.
2. Keep the 17 matching channels and the last 30 s before awakening.
3. Per-recording channel z-scoring.
4. 1 s windows with a 0.5 s step (59 per awakening), with a 200 ms baseline.
5. Reports are cleaned of fillers. Long reports are split into chunks of 70 tokens or fewer, and their CLIP text embeddings averaged.

### 3.4 Pre-registered primary analysis
- Average the window embeddings for each dream, and compute cosine similarity to every report.
- Statistic: mean own-report percentile.
- Tests: global and within-participant permutation (10,000 shuffles, one-sided).

### 3.5 Exploratory analyses (post hoc, labelled as such)
- **Scoring variants:**
  - *center:* subtract the mean dream and mean report embedding.
  - *colz:* z-score each report's similarity column across dreams.
  - *win_colz:* score every window, z-score per report, then average per dream.
- **AdaBN:** BatchNorm statistics re-estimated on unlabeled sleep windows.
- **Concept test:** whole-word matching of the 1,854 THINGS concepts in reports, with ambiguous words such as "can" and "saw" removed.
- **Collapse index:** the number of distinct top-1 concepts across dreams.
- **Confound analysis** (§5; plan written before running).

## 4. Results

### 4.1 Awake decoding (unseen people)

| Decoder | k | Image pct | Text pct | Image top-5 | Text top-5 | Distinct top-1 (of 200) |
|---|---|---|---|---|---|---|
| A | 1 | 0.646 | 0.546 | 7.3 % | 3.6 % | 165.5 |
| A | 80 | 0.779 | 0.593 | 16.1 % | — | 26.5 |
| **B** | **1** | **0.692** | **0.628** | **9.4 %** | **6.1 %** | 159.8 |
| B | 80 | 0.818 | 0.727 | 18.4 % | 10.6 % | 44.3 |

Chance is 0.5 for percentiles and 2.5 % for top-5. Decoder B's single-trial text effect was consistent across held-out participants (0.619–0.643).

**Averaging trials made outputs converge on a few "hub" concepts.** For decoder A, the number of distinct top-1 concepts fell from 165.5 to 26.5 when going from 1 to 80 trials.

### 4.2 Pre-registered primary test (decoder A)
- Own-report percentile **0.496**: global p = 0.92, within-participant 0.501 (p = 0.45).
- All 35 window, reference and stage variants were also null.
- **Diagnosis: output collapse.** All 155 dreams received nearly the same top concepts (e.g. "knitting needle" was the top-1 concept for 50 % of dreams).

### 4.3 Exploratory: collapse repair and the stronger decoder
Primary subset, n = 155:

| Decoder | AdaBN | Scoring | Own-report pct | Within-subject | Distinct top-1 | Concept test |
|---|---|---|---|---|---|---|
| A | off | mean | 0.496 | 0.501 | 3 | 0.534 |
| A | off | colz | 0.459 | 0.460 | 131 | 0.455 |
| A | off | win_colz | 0.453 | 0.462 | 111 | 0.461 |
| B | off | mean | 0.491 | 0.487 | 9 | 0.512 |
| B | off | colz | 0.469 | 0.468 | 130 | 0.476 |
| B | off | win_colz | 0.460 | 0.451 | 117 | 0.498 |
| B | on | colz | 0.482 | 0.472 | 129 | 0.494 |
| B | on | win_colz | 0.472 | 0.457 | 118 | 0.504 |

- **Hub removal fixed the collapse,** but no variant shows above-chance matching.
- **Upper bound on transfer.** With decoder B, the awake single-trial text effect is +0.128. The dream estimate is ≈ −0.03 with SE ≈ 0.023, so the one-sided 95 % upper bound is ≈ +0.01. That means transfer is **below ≈ 10 % of the awake effect**.
- **The test had power.** Had dreams carried even half the awake effect (+0.064), the expected z with n = 155 would be ≈ 2.8.

## 5. Why below chance? Confound analysis

We wrote down the plan before running it (RESEARCH.md §4c). We used 5 configurations (decoder A: colz, win_colz; decoder B: colz, win_colz, mean) and two-sided p-values.

**1. The dip is weak.**
- Against the global permutation null, the below-chance deviation is −0.009 to −0.047, with two-sided p = 0.04–0.18. That is −1.3 to −2.0 SD.
- With 5 configurations and 16 earlier variants, none survives correction.
- We therefore treat it as most likely noise plus nuisance structure, not as an "anti-signal".

**2. For decoder A, nuisance structure explains most of the dip.**
- Non-own pairs that share an awakening protocol (SO / REM / NREM / Morning) are markedly *less* similar than pairs that don't: −0.27 to −0.28 SD.
- Same-participant pairs are also less similar: −0.06 to −0.07 SD.
- Under within-participant shuffles, the null mean itself drops to 0.475–0.485.
- Removing group means for stage, protocol, report length and participant from both embeddings moves the result from 0.453–0.459 to 0.486 (p_above = 0.73).

**3. For decoder B, the dip is not explained by the measured variables.**
- Stratified nulls stay at about 0.49–0.50, and residualizing leaves the result at 0.46.
- Two-sided p (0.06–0.18) is consistent with chance.

**4. Band power.**
- Per-dream scores were not related to report length, or to delta, theta, alpha or sigma power, for any configuration.
- For decoder A, higher posterior beta power went with lower scores (ρ = −0.19 to −0.22, p = 0.02 and 0.007, uncorrected). This was not seen for decoder B.

**5. Controlling for confounds does not uncover a hidden positive effect.**
- No residualized or stratified analysis shows above-chance transfer: all p_above ≥ 0.73.
- The conclusion of §4 stands.

Stage and protocol breakdowns are small and noisy (REM n = 19, NREM n = 11) and are reported only descriptively.

## 6. Discussion

[To expand. Points to cover:]

- **What the null does and does not mean.** It covers this pipeline only:
  - 17 posterior channels;
  - 1 s, stimulus-locked training epochs vs. ongoing sleep EEG;
  - the last 30 s before awakening;
  - report text as a noisy proxy of dream content.
- **Sleep-specific collapse is a general hazard.** Anyone applying wake decoders to sleep should report an output-diversity index and a single-trial positive control.
- **Domain gap.** Awake training epochs are time-locked to image onset, whereas dream imagery is not. Future work could train on imagery or unlocked awake EEG, and use dense-array sleep EEG.
- **Limits:**
  - one dream dataset;
  - most awakenings are sleep-onset/N1;
  - only 19 REM dreams;
  - report–content mismatch;
  - CLIP text of a long report ≠ the visual content of the last 30 s.

## 7. Reproducibility
- Kaggle scripts:
  - `step2_things_eeg_clip`
  - `step2b_single_trial_control`
  - `step2c_strong_decoder`
  - `step3_dream_transfer`
  - `step3b_dream_fixes`
  - `step3c_confound_check`
- The primary analysis was frozen in `RESEARCH.md` §4b before the dream data were analysed. All exploratory analyses are labelled.

## References
[to complete: Gifford 2022; Zhang & Wamsley 2019; Wong et al. DREAM database; Song et al. 2024 NICE; Li et al. 2024 ATM; Radford et al. 2021 CLIP; Horikawa et al. 2013; Li et al. AdaBN; Radovanović et al. 2010 hubness; arXiv 2309.16457; arXiv 2407.02673]
