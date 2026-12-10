# Dream Decoding: Research Tracker

> **One-line goal:** find out whether an AI trained on *awake* brain signals (EEG) can read anything about what people *dream*.

Started: 2026-12-09 · Status: **Positive control done: decoder works weakly on single awake trials, collapses on sleep. Stronger decoder works awake (single-trial text 0.628) but still shows NO transfer to dreams (Step 3b v3). Confound check done (dip not reliable). Writing up: draft in `paper/paper.md`** · Compute: Kaggle GPU (T4) · Local disk is nearly full, so heavy data stays on Kaggle.

---

## 1. The question

**Can a decoder trained on awake visual EEG pick up dream content from EEG recorded just before someone wakes up and reports a dream?**

- **Problem:** AI can already guess what picture an awake person is looking at from EEG. Nobody has shown, with proper numbers, whether that works on dreams.
- **Why it matters:** if it works, it's a first step toward "recording" dreams with a cheap EEG cap. If it doesn't, we show *how* sleep brain signals differ, which is also a useful result.
- **Working title:** *Do awake EEG visual decoders understand dreams? A cross-dataset test.*

## 2. What we're trying to achieve

| # | Goal | Success means |
|---|---|---|
| G1 | Build a working awake EEG → CLIP decoder | Clearly above chance on THINGS-EEG2 (200-way top-1 ≫ 0.5 %), close to published numbers |
| G2 | Make it work on **new people** | Above chance when tested on a person it never trained on (dream data comes from new people) |
| G3 | Apply it to dream EEG | A score for each dream: does the decoded embedding match *its own* dream report better than other reports? |
| G4 | Honest statistics | Permutation test (shuffle report pairings 10,000×), sleep-stage breakdown, controls |
| G5 | Publish | arXiv preprint + public GitHub code, shared with MedARC and the dream-research labs |

## 3. Plan and progress

- [x] **Step 1: Literature check** (2026-12-09). The gap is real but narrow (see §5).
- [ ] **Step 2: Awake decoder** (in progress). Kaggle script `notebooks/step2_things_eeg_clip/`
  - [x] Script written and pushed to Kaggle (2026-12-09)
  - [x] Results in: intra-subject, unseen person (LOSO), and the all-subjects model saved (2026-12-09, see §7)
  - [x] **Step 2c: stronger decoder** (done 8:36 PM, text pct 0.546 → 0.628; pushed 2026-12-09 7:38 PM, `notebooks/step2c_strong_decoder/`): trained on single trials (random 1/1/2/4-rep mixes), augmentation, channel-attention front end, extra CLIP-text concept loss, model selection on single-trial val. LOSO on persons 2/4/6/8, compared with Step 2b k=1 (image 0.646 / text 0.546). 63 channels is not possible: the OSF preprocessed files only contain the 17 posterior channels, and the raw data is too large for Kaggle
- [ ] **Step 3: Wake → dream test**
  - [ ] Get Dream2Image access: **the user must click "agree" on Hugging Face** (gated dataset)
  - [ ] Check Dream2Image's 17 channel names against our 17 posterior channels (**biggest risk**, see §6)
  - [ ] Request or download DREAM database datasets that include posterior channels
  - [x] Check the Zhang & Wamsley 2019 dream EEG on figshare. **Primary dream dataset now:** 308 awakenings, 58 channels, reports in `Data/Reports.csv`, 1 GB zip
  - [x] Step 3 script written, with the primary analysis pre-registered in §4b (2026-12-09)
  - [x] Ran on Kaggle (v1, 2026-12-09): **pre-registered primary result is null**. The decoder collapses to one generic output on dream EEG (see §7)
  - [x] **Positive control** (2026-12-09): single-trial, unseen-person awake text percentile 0.546, so the decoder isn't useless. The collapse is sleep-specific and made worse by averaging windows
  - [x] **Step 3b (exploratory, post hoc)** done (v1 nice decoder, v3 nice + strong: null, see §7); pushed 2026-12-09 7:38 PM, `notebooks/step3b_dream_fixes/`: every decoder × AdaBN off/on × scoring {mean (=Step 3), center (hub removal), colz (report-column z-score), win_colz (per-window scoring)}; fixed concept matcher (whole words, ambiguous words dropped) + collapse count. Run 1 = Step 2 decoder; re-run with the Step 2c decoder attached once it finishes
  - [ ] Embed dream reports with the CLIP text encoder; run the matching test and the permutation test
- [ ] **Step 4: Write up and share** (arXiv, GitHub, MedARC Discord, email the DREAM, Dream2Image and dream-viewer authors)

## 4. Method (current version)

- **Awake data:** THINGS-EEG2 (Gifford et al. 2022), official preprocessed files: 10 people, 17 posterior channels, 100 Hz, −0.2 to 0.8 s around each image. Training uses 16,540 images (1,654 concepts); testing uses 200 *new* concepts.
- **Target space:** CLIP ViT-L/14 (768-d). We chose CLIP over DINOv2 (the NeuralBench default) **because CLIP also embeds text**, and dream data has only text reports, not images.
- **Model:** NICE-style temporal-spatial conv encoder, trained with a CLIP contrastive loss.
- **Evaluation:** 200-way top-1 and top-5 against test images and against text prompts ("a photo of a …"). The text score previews the dream setting. Chance is 0.5 % top-1 and 2.5 % top-5.
- **Normalization:** per-person, per-channel z-score. The same step can be applied to dream EEG.

## 4b. Step 3 primary analysis (pre-registered 2026-12-09, BEFORE seeing any dream results)

Script: `notebooks/step3_dream_transfer/step3_dream_transfer.py`. Data: Zhang & Wamsley 2019.

- **Included:** awakenings whose last scored epoch is sleep (stage ≠ 0) and whose report has ≥ 8 content words after removing fillers ("umm", "like", …).
- **EEG:** last **30 s** before awakening, **average reference**, 0.5–40 Hz, resampled to 100 Hz, our 17 channels (POz = mean of PO3 and PO4), per-recording z-score, 1 s windows with a 0.5 s step, each baseline-corrected on its first 0.2 s. Decoder embeddings are averaged over windows.
- **Text:** cleaned report → CLIP ViT-L/14 text embedding. Long reports are split into chunks of 70 tokens or fewer, and the chunk embeddings are averaged.
- **Score:** for each dream, the percentile rank of its own report among all other included reports (0.5 = chance). Then the mean over dreams.
- **Test:** one-sided permutation test, 10,000 shuffles. **Two versions, both reported:** (a) global, and (b) **within-subject**, where reports are only shuffled among the same person's awakenings. (b) is the stricter one, because it rules out "this person's brain plus this person's way of speaking".
- **Claim rule:** we say "transfer detected" only if the within-subject p < 0.05. Global-only significance gets reported as "possible person-level confound".
- **Exploratory (labelled as such):** 10 s and 60 s windows, no re-referencing, stage splits (REM, N1, N2/N3, wake-last-epoch), and a THINGS-concept test (do objects named in a report rank higher for that dream's EEG?).

## 4c. Step 3c confound check (written 2026-12-09 11:45 PM, BEFORE running it)

Puzzle: every hub-corrected variant, with both decoders, puts the dream's own report slightly BELOW chance (0.45–0.48).
Hypothesis H1: a nuisance variable shifts EEG and report text in opposite directions. Candidates: sleep stage,
awakening protocol (sleep-onset SO1–10 / REM / NREM / Morning), report length, subject, EEG state (relative band power).
Tests (configs: nice & strong decoder, AdaBN off, scorings colz and win_colz, primary subset n=155):
1. **Stratified permutation nulls**: shuffle reports only within stage, within protocol, within length tertile,
   within subject, and within stage × length. If the observed value matches a stratified null mean, that variable explains the dip.
2. **Pairwise structure**: mean similarity of non-own pairs that share vs don't share each variable (same stage, protocol,
   subject, length tertile). H1 predicts sharing → LOWER similarity.
3. **Residualized test**: remove group means (stage, protocol, length tertile) from EEG and report embeddings,
   then rerun the own-report test. If H1 is right, the dip moves to ≈ 0.5; a real positive signal, if any, would show here.
4. **Band power**: correlate per-dream own-report percentile with relative delta/theta/alpha/beta power and report length.
Two-sided p-values from here on (the dip is below chance). Exploratory; reported regardless of outcome.

## 5. Related work (what exists, so we don't repeat it)

| Work | What it did | How we differ |
|---|---|---|
| Horikawa et al. 2013 (*Science*) | fMRI, 3 people, sleep onset, category-level | EEG, REM and NREM dreams, open vocabulary |
| SI-SD / Universal Sleep Decoder (Oxford, arXiv 2309.16457) | Wake → sleep transfer with sound cues, 15 categories | Natural dreams, not cued |
| dream-viewer repo + S. Yu CNS poster | **Encoding** model (AlexNet features → EEG), THINGS-EEG2 → Zhang & Wamsley dreams, scored by spatial correlation, no accuracy reported (README checked 2026-12-09) | **Decoding** direction (EEG → CLIP), modern decoder, text-matching of reports, several datasets, proper statistics |
| IIT Gandhinagar ES606 student repo | Within-dataset decoding of Dream2Image reports, above shuffle | Wake-trained, zero-shot transfer |
| DreamDiffusion on sleep EEG (arXiv 2407.02673) | Qualitative images only | Quantitative test |
| Fu et al. 2025 (arXiv 2501.09350) | fMRI dream → video, work in progress | EEG |
| **DreamCode** (EU project, Pavia, Oct 2026–Mar 2028) | Same broad goal, just started | **Competitor, so move fast** |

Datasets: [Zhang & Wamsley 2019 dream EEG (figshare)](https://doi.org/10.6084/m9.figshare.22226692) · [DREAM database](https://bridges.monash.edu/projects/The_Dream_EEG_and_Mentation_DREAM_database/158987) · [Dream2Image](https://huggingface.co/datasets/opsecsystems/Dream2Image) · [THINGS-EEG2 on OSF](https://osf.io/3jk45/)

## 6. Risks and open questions

1. **Channel mismatch: largely solved for Zhang & Wamsley (2026-12-09).** That dataset has 58 EEG channels at 400 Hz (labelled "-REF", so the recording reference is unknown; re-reference before use), and includes **16 of our 17** posterior channels. Only POz is missing; interpolate it from PO3 and PO4, or retrain on 16 channels. Each recording is about 73 s before awakening (60 × 1.2175 s records). There are 308 awakenings (sleep onset, NREM, REM, morning) with full-text reports and CC-BY 4.0, no gating. Dream2Image (17 channels) is still unchecked.
2. **Time window:** awake EEG is 1 s locked to an image. Dream EEG is a continuous stretch before waking. Plan: slide 1 s windows over the last 15–120 s and average the embeddings.
3. **Small dream data:** Dream2Image has 129 samples, so statistics need care. Add DREAM datasets where possible.
4. **Sleep vs wake signals differ** (SI-SD found this). Possible fix: domain alignment, using only unlabeled sleep EEG.
5. **Dream reports are text, not images.** That's why we use CLIP text. Reports may need cleaning or summarizing into short visual descriptions.

## 7. Results log

| Date | Experiment | Result | Notes |
|---|---|---|---|
| 2026-12-09 | Step 2 v3: **same person** (intra), mean of 10 | image top-1 **9.6 %** / top-5 **29.0 %**; text top-1 **3.3 %** / top-5 **10.9 %** (chance 0.5 / 2.5) | Best: person 8 (17.5 % top-1). Below NICE (~13–15 % top-1), so a basic but working baseline |
| 2026-12-09 | Step 2 v3: **unseen person** (LOSO), mean of 10 | image top-1 **3.6 %** / top-5 **14.1 %**; text top-1 **1.6 %** / top-5 **5.4 %** | ~2× chance for text top-5 across 2,000 trials (clearly above chance). This is the setting dreams are in. Weak but real |
| 2026-12-09 | **Step 3 v1 PRIMARY** (pre-registered): sleep + report, last 30 s, avg ref, n=155 dreams / 27 people | own-report percentile **0.496** (chance 0.5); global p = 0.92; **within-subject 0.501, p = 0.45** | **Null: no transfer detected.** All 35 exploratory variants are also null (no within-subject p < 0.05). Concept test 0.575 vs null 0.579, p = 0.91 |
| 2026-12-09 | Step 3 v1 diagnosis | Decoder **collapses** on dream EEG: all 155 dreams get almost the same top concepts (toucan, knitting needle, chopsticks, whipped cream in 100 % of them; only 24 distinct concepts overall) | So the null is **not yet informative**: the decoder outputs one generic vector for sleep EEG. Concept matcher bug: "can" and "saw" were matched as objects (verb senses). Global percentiles sit slightly below 0.5 in every variant (0.493–0.498), not yet explained |
| 2026-12-09 | **Step 2b positive control**: unseen person, **single trial** (k=1), 4 folds (persons 2/4/6/8), 16,000 trials | image percentile **0.646**, top-5 7.3 %; **text percentile 0.546**, top-5 3.6 % (chance 0.5 / 2.5 %). 165 of 200 distinct top-1 concepts (no collapse) | The decoder **does** carry a small text signal on single awake trials from new people. The collapse seen on dreams is **sleep-specific** |
| 2026-12-09 | Step 2b: averaging k = 1→80 trials | text percentile 0.546 → 0.593; but distinct top-1 concepts **165 → 26.5**, most-common share 12 % → 35 % | **Averaging makes outputs converge on a few "hub" concepts.** The dream pipeline averaged ~59 windows, which likely made the collapse worse. Suggests per-window scoring and hub removal |
| 2026-12-09 | Power note | Best case for dreams ≈ awake single-trial text effect (0.046 above chance). With 155 dreams (SE ≈ 0.023) that's only z ≈ 2 | Even if transfer were perfect, this decoder gives borderline power. **A stronger decoder is the biggest lever** |
| 2026-12-09 | **Step 3b v1 (exploratory)**, Step 2 decoder, primary subset n=155: AdaBN off/on × scoring {mean, center, colz, win_colz} | **Collapse fixed:** distinct top-1 concepts 3 → 100–131 (center / colz / win_colz). **Matching still not above chance:** own-report percentile 0.453–0.462 for the fixed scorings (within-subject 0.451–0.467); concept test 0.446–0.465 vs null ≈ 0.495. AdaBN changes little | Removing hubs makes the decoder give varied answers, but they don't match the dream. Every fixed variant sits slightly **below** chance (one-sided lower-tail p ≈ 0.03–0.06, uncorrected, 8 post-hoc variants). Most likely a confound (e.g. sleep stage / report style shifting EEG and text in opposite directions; N1 is lowest at 0.429), not meaning. Needs a check before any claim. Fixed matcher: 134 dreams with a concept mention (was 174) |
| 2026-12-09 | **Step 2c stronger decoder** (single-trial training + augmentation + channel attention + text concept loss), LOSO persons 2/4/6/8, 57 min on T4 | **k=1 (single trial): image pct 0.692 (was 0.646), text pct 0.628 (was 0.546)**, image top-5 9.4 %, text top-5 6.1 %, 160/200 distinct top-1. k=80: image 0.818, text 0.727, image top-1 4.5 % | **Text signal on single trials from new people up ~1.8× (0.046 → 0.128 above chance).** Still improving at epoch 40 (not converged). Saved `results/step2c/eeg_clip_strong.pt`. Power estimate for 155 dreams if transfer held: z ≈ 5 |
| 2026-12-09 | **Step 3b v3 (exploratory): Step 2c strong decoder on dreams**, primary n=155, 8 variants (AdaBN × 4 scorings). Results in `results/step3b_v3/` | Own-report percentile **0.460–0.493** (within-subject 0.449–0.487); concept test 0.476–0.512 (all p > 0.4). Collapse fixed by hub removal (92–130 distinct). REM (n=19) lowest, 0.34–0.42 | **Null again, now with a decoder that has real power.** Awake single-trial text effect is +0.128; on dreams the best estimate is ≈ −0.03 (SE ≈ 0.023), so the 95 % upper bound is ≈ +0.01, i.e. dream transfer is **below ~10 % of awake strength** for this decoder/setup. Consistent slight below-chance values (both decoders) still unexplained, likely a stage/report-style confound |
| 2026-12-09 | **Step 3c confound check** (plan §4c), 5 configs, `results/step3c/` | Dip two-sided p = 0.04–0.18 (not significant after correction). Decoder A: pairs sharing awakening protocol are −0.27 SD less similar; residualizing stage+protocol+length+subject moves 0.453→0.486. Decoder B: dip unexplained by measured variables (stratified nulls ≈ 0.49–0.50) but within chance. No residualized/stratified analysis shows above-chance transfer (p_above ≥ 0.73) | **Below-chance dip = noise + nuisance structure, not a real effect; the null conclusion stands.** Write-up drafted in `paper/paper.md` |
| 2026-12-09 | Step 2 v3: all-subjects model | saved `results/step2/eeg_clip_all_subjects.pt` | Used by Step 3. Run took 71 min on a T4 |

## 8. Decisions log

- 2026-12-09: Step 3 primary result recorded as **null**, exactly as pre-registered. Anything we try from here is exploratory and will be reported that way.

- 2026-12-09: Use Kaggle (T4) for all compute, because the laptop disk is nearly full.
- 2026-12-09: Use CLIP rather than DINOv2 as the target space, so we can compare against dream-report text.
- 2026-12-09: The NeuralBench 2026 challenge closed on 21 Nov 2026. We use its ideas and datasets as a benchmark only, and don't submit.
- 2026-12-09: Start with THINGS-EEG2 17-channel preprocessed data (about 1 GB per person, versus 220 GB raw).
- 2026-12-09: Make Zhang & Wamsley 2019 (part of DREAM) the first dream test set: open, 308 awakenings, 16 of 17 channels match. Dream2Image comes second.

## 9. How to run

```bash
cd ~/Desktop/DreamDecoding
.venv/bin/kaggle kernels push -p notebooks/step2_things_eeg_clip --accelerator NvidiaTeslaT4
.venv/bin/kaggle kernels status ibrahimgulbutt/dreamdecoding-step2-things-eeg-clip
.venv/bin/kaggle kernels output ibrahimgulbutt/dreamdecoding-step2-things-eeg-clip -p results/step2
```
