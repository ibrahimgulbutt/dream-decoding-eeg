# Can an awake EEG decoder read dreams?

**Short answer: not with today's EEG-to-CLIP decoders. We ran a pre-specified, well-powered test and found no transfer.**

We trained EEG→CLIP decoders on awake EEG (people viewing ~16,500 object images) and applied them, **with no sleep training at all**, to the last 30 s of EEG before 155 dream awakenings. We then asked whether each dream's decoded vector sits closer to *that dream's own report* than to other reports.

![Awake vs dream results](figures/fig1_awake_vs_dream.png)

📄 **Paper (PDF):** [paper/Butt_2026_awake_EEG_decoders_dreams.pdf](paper/Butt_2026_awake_EEG_decoders_dreams.pdf) · 🎬 **2-minute explainer video:** [video/dream_decoding_explainer.mp4](video/dream_decoding_explainer.mp4)

## Key findings

1. **Pre-specified primary test: null.** Own-report percentile **0.496** (chance 0.5); within-subject 0.501, p = 0.45.
2. **Awake decoders collapse on sleep EEG.** They give nearly the same answer for every dream: "knitting needle" was the top concept for 50 % of dreams. Awake single trials don't collapse, so the problem is sleep-specific. Averaging EEG windows makes it worse.
3. **Hub removal fixes the collapse** (3 → ~130 distinct answers across 155 dreams), but matching stays at chance.
4. **A stronger decoder doesn't help on dreams.** It was trained on single trials, with augmentation, channel attention and a CLIP-text objective. It raised the awake single-trial, unseen-person text effect from **0.546 to 0.628** (2.8× more signal above chance), yet dreams still scored **0.46–0.49**.
5. **Upper bound:** dream transfer is **below ~10 % of the awake effect** for this pipeline (95 % CI).
6. **The small below-chance dip is not real.** It isn't significant two-sided after correction, and it is largely explained by awakening protocol and participant structure (confound check, Step 3c). No confound-controlled analysis reveals hidden positive transfer.

| | Hub removal fixes the sleep collapse | Averaging pulls answers toward "hubs" |
|---|---|---|
| | ![collapse](figures/fig3_dream_collapse.png) | ![hubs](figures/fig2_averaging_hubs.png) |

## Data (public, not redistributed here)

- **Awake training data: [THINGS-EEG2](https://osf.io/3jk45/)** (Gifford et al., 2022, CC-BY 4.0). 10 participants, 17 posterior channels, 100 Hz.
- **Dream data: [Zhang & Wamsley 2019](https://doi.org/10.6084/m9.figshare.22226692)**, part of the [DREAM database](https://bridges.monash.edu/projects/The_Dream_EEG_and_Mentation_DREAM_database/158987) (CC-BY 4.0). 308 awakenings with reports; primary subset 155 dreams from 27 people.
- **Target space:** [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14). Images and text both map to 768-d.

## What's in this repo

| Path | What |
|---|---|
| `notebooks/step2_things_eeg_clip/` | Decoder A: NICE-style encoder, intra-subject + leave-one-subject-out evaluation |
| `notebooks/step2b_single_trial_control/` | Positive control: single-trial decoding in unseen people; averaging → hub collapse |
| `notebooks/step2c_strong_decoder/` | Decoder B: single-trial training, augmentation, channel attention, CLIP-text loss |
| `notebooks/step3_dream_transfer/` | **Pre-specified** wake→dream test (primary analysis frozen in `RESEARCH.md` §4b) |
| `notebooks/step3b_dream_fixes/` | Exploratory: hub removal (center / colz / per-window), AdaBN, fixed concept matcher |
| `notebooks/step3c_confound_check/` | Exploratory: stratified nulls, residualized embeddings, band power (plan in §4c) |
| `results/` | Logs, JSON results, per-dream CSVs, trained decoders (`.pt`) |
| `figures/` | Figures + the script that makes them |
| `paper/` | Write-up (preprint draft) |
| `video/` | Explainer video and its source (animated HTML scenes + narration script) |
| `RESEARCH.md` | Full lab notebook: plan, pre-registration, every result and decision, in order |

## Reproduce

Each step is a Kaggle script kernel (GPU T4, internet on). Scripts download the data themselves.

```bash
pip install kaggle
kaggle kernels push -p notebooks/step2_things_eeg_clip --accelerator NvidiaTeslaT4   # ~70 min
kaggle kernels push -p notebooks/step2c_strong_decoder --accelerator NvidiaTeslaT4   # ~60 min
kaggle kernels push -p notebooks/step3b_dream_fixes --accelerator NvidiaTeslaT4      # ~15 min
```

Later steps attach earlier kernels' outputs via `kernel_sources` in `kernel-metadata.json`. Change the username there to yours. The scripts also run on any machine with a GPU if you place the earlier outputs in the working directory.

## Honest limitations

- Only 17 posterior channels: the public preprocessed THINGS-EEG2 release has only these.
- Awake training epochs are locked to stimulus onset; dream imagery is not.
- One dream dataset, mostly sleep-onset/N1 awakenings, with only 19 REM dreams.
- Dream reports are a noisy, story-like proxy for the visual content of the last 30 s.

A null here means *this family of decoders, as built, doesn't transfer*. It does not mean dreams are undecodable.

## Citation

Preprint coming soon. Until then:

```bibtex
@misc{butt2026dreamdecoding,
  author = {Butt, Ibrahim Gul},
  title  = {Awake EEG-to-CLIP decoders do not transfer to dream reports: a pre-specified, well-powered null result},
  year   = {2026},
  howpublished = {\url{https://github.com/ibrahimgulbutt/dream-decoding-eeg}}
}
```

**Author:** Ibrahim Gul Butt (independent researcher) · ibrahimgulbutt242@gmail.com

## License

Code: MIT. Data belongs to the original authors under CC-BY 4.0; please cite them (Gifford et al., 2022; Zhang & Wamsley, 2019; Wong et al., DREAM database).
