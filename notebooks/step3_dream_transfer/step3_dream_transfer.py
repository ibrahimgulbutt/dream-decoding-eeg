# Step 3: wake -> dream transfer test
# ------------------------------------------------------------
# Question: does the AWAKE EEG->CLIP decoder from Step 2 put a dream's EEG
# closer to THAT dream's report than to other people's / other nights' reports?
#
# Dream data: Zhang & Wamsley 2019 (part of the DREAM database, CC-BY 4.0)
#   28 people, 308 awakenings, 58 EEG channels @ 400 Hz, ~73 s before each report.
# Decoder: eeg_clip_all_subjects.pt from the Step 2 Kaggle kernel (17 posterior channels, 100 Hz).
#
# PRIMARY ANALYSIS (fixed before looking at results, see RESEARCH.md section 4b):
#   - awakenings whose last epoch is sleep (stage != 0) and whose report has >= 8 content words
#   - last 30 s before awakening, average reference, 1 s windows, 0.5 s step, embeddings averaged
#   - score = percentile rank of the dream's own report among all candidate reports (0.5 = chance)
#   - p-value = permutation test (10,000 shuffles), both global and WITHIN-subject
#     (within-subject controls for "this person's EEG and this person's way of talking")
# Everything else (10 s / 60 s windows, per-stage splits, concept test, no re-reference) is exploratory.

import csv, glob, io, json, os, re, subprocess, sys, time, zipfile
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import mne
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mne"], check=True)
    import mne
mne.set_log_level("ERROR")

# ---------------- config ----------------
FIGSHARE_ARTICLE = 22226692
WINDOWS_S = [30, 10, 60]           # first one is primary
PRIMARY_WINDOW = 30
REFS = ["average", "none"]         # first one is primary
MIN_CONTENT_WORDS = 8
N_PERM = 10000
SEED = 2026
CLIP_NAME = "openai/clip-vit-large-patch14"

WORK = "/kaggle/working"
TMP = "/kaggle/tmp" if os.path.isdir("/kaggle") else "./tmp"
os.makedirs(TMP, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RNG = np.random.default_rng(SEED)
LOG = []


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def fetch(url, dst):
    if os.path.exists(dst):
        return dst
    r = subprocess.run(["curl", "-sSL", "--retry", "5", "--connect-timeout", "30", "--speed-limit", "50000", "--speed-time", "60", "-o", dst + ".part", url])
    if r.returncode != 0:
        raise RuntimeError("download failed: " + url)
    os.rename(dst + ".part", dst)
    return dst


# ---------------- decoder (must match Step 2 exactly) ----------------
class EEGEncoder(nn.Module):
    def __init__(self, n_ch=17, n_t=100, emb=768, k=40):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, k, (1, 25)), nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(k), nn.ELU(),
            nn.Conv2d(k, k, (n_ch, 1)), nn.BatchNorm2d(k), nn.ELU(), nn.Dropout(0.5),
            nn.Conv2d(k, k, (1, 1)), nn.Flatten())
        with torch.no_grad():
            d = self.conv(torch.zeros(1, 1, n_ch, n_t)).shape[1]
        self.proj = nn.Linear(d, emb)
        self.res = nn.Sequential(nn.GELU(), nn.Linear(emb, emb), nn.Dropout(0.5))
        self.norm = nn.LayerNorm(emb)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def forward(self, x):
        h = self.proj(self.conv(x.unsqueeze(1)))
        return F.normalize(self.norm(h + self.res(h)), dim=-1)


def load_decoder():
    hits = glob.glob("/kaggle/input/**/eeg_clip_all_subjects.pt", recursive=True) + \
        glob.glob("./eeg_clip_all_subjects.pt")
    if not hits:
        raise FileNotFoundError("eeg_clip_all_subjects.pt not found: attach the Step 2 kernel output")
    ck = torch.load(hits[0], map_location="cpu", weights_only=False)
    m = EEGEncoder(n_ch=len(ck["channels"]), n_t=ck["n_t"])
    m.load_state_dict(ck["state_dict"])
    log("decoder loaded from", hits[0], "channels", ck["channels"])
    return m.to(DEV).eval(), list(ck["channels"])


# ---------------- CLIP text ----------------
FILLERS = re.compile(r"\b(u+m+|u+h+|h+m+|e+r+m*|like|you know|i mean|kind of|sort of|i guess|"
                     r"\[inaudible word\]|inaudible)\b", re.I)


def clean_report(t):
    t = FILLERS.sub(" ", t)
    t = re.sub(r"\.{2,}|…", ". ", t)
    t = re.sub(r"\s+", " ", t).strip(" .,")
    return t


def content_words(t):
    stop = set("i a an the and or but so to of in on at it its it's was were is am be been with that this "
               "there then just me my we our they he she you your that's um uh yeah".split())
    return [w for w in re.findall(r"[a-z']+", t.lower()) if w not in stop and len(w) > 2]


class TextEmbedder:
    def __init__(self):
        from transformers import CLIPModel, CLIPTokenizer
        self.model = CLIPModel.from_pretrained(CLIP_NAME).to(DEV).eval()
        self.tok = CLIPTokenizer.from_pretrained(CLIP_NAME)

    @torch.no_grad()
    def __call__(self, texts):
        out = []
        for i in range(0, len(texts), 256):
            tk = self.tok(texts[i:i + 256], return_tensors="pt", padding=True, truncation=True,
                          max_length=77).to(DEV)
            f = self.model.text_projection(self.model.text_model(
                input_ids=tk["input_ids"], attention_mask=tk["attention_mask"]).pooler_output)
            out.append(F.normalize(f.float(), dim=-1).cpu())
        return torch.cat(out).numpy()

    def report(self, text):
        """Long reports exceed CLIP's 77 tokens: embed sentence chunks and average."""
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 3] or [text]
        chunks, cur = [], ""
        for s in sents:
            if len(self.tok(cur + " " + s)["input_ids"]) > 70 and cur:
                chunks.append(cur); cur = s
            else:
                cur = (cur + " " + s).strip()
        chunks.append(cur)
        e = self(chunks).mean(0)
        return e / np.linalg.norm(e)


# ---------------- dream EEG ----------------
def get_dream_data():
    root = f"{TMP}/zw"
    if not os.path.isdir(root):
        meta = json.loads(subprocess.run(["curl", "-sSL", f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE}"],
                                         capture_output=True, text=True).stdout)
        f = meta["files"][0]
        log("downloading", f["name"], round(f["size"] / 1e6), "MB")
        z = fetch(f["download_url"], f"{TMP}/zw.zip")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
        os.remove(z)
    base = glob.glob(f"{root}/*")[0]
    records = {r["Filename"]: r for r in csv.DictReader(open(f"{base}/Records.csv", encoding="utf-8-sig"))}
    reports = {r["Filename"]: r["Text of Report"] for r in
               csv.DictReader(open(f"{base}/Data/Reports.csv", encoding="utf-8-sig", errors="ignore"))}
    return base, records, reports


def eeg_windows(edf, chans, ref, last_s):
    """Return (n_windows, 17, 100) float32, matching Step 2 input format."""
    raw = mne.io.read_raw_edf(edf, preload=True)
    rename = {c: c.replace("-REF", "").upper() for c in raw.ch_names}
    raw.rename_channels(rename)
    eeg = [c for c in raw.ch_names if c not in ("LOC-A2", "ROC-A1", "EMG 1-2", "A1", "A2", "EDF ANNOTATIONS")]
    raw.pick(eeg)
    if ref == "average":
        raw.set_eeg_reference("average", projection=False)
    raw.filter(0.5, 40.0)
    raw.resample(100)
    up = {c.upper(): c for c in raw.ch_names}
    data = raw.get_data()                       # (n_ch, n_samples), volts
    rows = []
    for c in chans:
        cu = c.upper()
        if cu in up:
            rows.append(data[raw.ch_names.index(up[cu])])
        elif cu == "POZ":                       # missing in this montage: mean of neighbours
            rows.append((data[raw.ch_names.index(up["PO3"])] + data[raw.ch_names.index(up["PO4"])]) / 2)
        else:
            raise KeyError(f"channel {c} missing")
    x = np.stack(rows)[:, -int(last_s * 100):]
    # per-recording, per-channel z-score (same idea as Step 2)
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
    wins = np.stack([x[:, i:i + 100] for i in range(0, x.shape[1] - 100 + 1, 50)])
    wins = wins - wins[:, :, :20].mean(2, keepdims=True)   # baseline = first 0.2 s, like THINGS epochs
    return wins.astype(np.float32)


# ---------------- statistics ----------------
def own_rank_percentile(S):
    """S[i, j] = sim(dream EEG i, report j). Fraction of OTHER reports that score below the own report."""
    n = len(S)
    diag = np.diag(S)[:, None]
    below = (S < diag).sum(1)
    return below / (n - 1)


def fast_perm_within(S, subj, n_perm):
    """Faster within-subject permutation (the generic one above is O(n^2) per shuffle)."""
    groups = [np.where(subj == s)[0] for s in np.unique(subj)]
    groups = [g for g in groups if len(g) > 1]

    def stat(perm):
        vals = []
        for g in groups:
            sub = S[np.ix_(g, perm[g])]
            d = np.diag(sub)[:, None]
            vals.extend(((sub < d).sum(1)) / (len(g) - 1))
        return np.mean(vals)

    ident = np.arange(len(S))
    obs = stat(ident)
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = ident.copy()
        for g in groups:
            p[g] = RNG.permutation(g)
        null[k] = stat(p)
    return float(obs), float((1 + (null >= obs).sum()) / (1 + n_perm)), float(null.mean()), float(null.std())


def fast_perm_global(S, n_perm):
    obs = own_rank_percentile(S).mean()
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = RNG.permutation(len(S))
        null[k] = own_rank_percentile(S[:, p]).mean()
    return float(obs), float((1 + (null >= obs).sum()) / (1 + n_perm)), float(null.mean()), float(null.std())


# ---------------- concept test (exploratory) ----------------
def concept_test(E, reports_clean, emb):
    """Do THINGS concepts named in a report rank higher for that dream's EEG than chance?"""
    meta = np.load(fetch("https://osf.io/download/qkgtf/", f"{TMP}/image_metadata.npy"), allow_pickle=True).item()
    names = sorted({c.split("_", 1)[1].replace("_", " ") for c in
                    list(meta["train_img_concepts"]) + list(meta["test_img_concepts"])})
    C = emb([f"a photo of a {n}" for n in names])                    # (n_concepts, 768)
    sim = E @ C.T                                                     # (n_dreams, n_concepts)
    pct = np.argsort(np.argsort(sim, axis=1), axis=1) / (sim.shape[1] - 1)   # 0 = lowest, 1 = best
    mentions = []
    for t in reports_clean:
        tl = " " + re.sub(r"[^a-z ]", " ", t.lower()) + " "
        mentions.append([j for j, n in enumerate(names) if f" {n} " in tl or f" {n}s " in tl])
    have = [i for i, m in enumerate(mentions) if m]
    if not have:
        return {"n_dreams_with_concepts": 0}, names, sim

    def stat(assign):
        return np.mean([pct[i, mentions[assign[i]]].mean() for i in have])

    obs = stat(np.arange(len(E)))
    null = []
    for _ in range(N_PERM // 10):
        p = np.arange(len(E))
        p[have] = RNG.permutation(np.array(have))
        null.append(stat(p))
    null = np.array(null)
    return {"n_dreams_with_concepts": len(have), "mean_concept_percentile": float(obs),
            "perm_p": float((1 + (null >= obs).sum()) / (1 + len(null))),
            "null_mean": float(null.mean()),
            "top_mentioned": Counter(names[j] for i in have for j in mentions[i]).most_common(25)}, names, sim


# ---------------- main ----------------
def main():
    t0 = time.time()
    dec, chans = load_decoder()
    base, records, reports = get_dream_data()
    emb = TextEmbedder()

    items = []
    for fn, rec in sorted(records.items()):
        txt = reports.get(fn, "") or ""
        clean = clean_report(txt)
        items.append(dict(file=fn, case=rec["Case ID"], subject=rec["Subject ID"],
                          stage=int(rec["Last sleep stage"]), experience=rec["Experience"],
                          n_content=len(content_words(clean)), report=clean))
    log("records", len(items), "experience codes", Counter(i["experience"] for i in items))
    log("content words by experience code",
        {k: float(np.median([i["n_content"] for i in items if i["experience"] == k]))
         for k in set(i["experience"] for i in items)})

    results = {"config": dict(windows=WINDOWS_S, refs=REFS, min_words=MIN_CONTENT_WORDS, n_perm=N_PERM,
                              clip=CLIP_NAME, channels=chans), "runs": {}}

    for ref in REFS:
        for win in WINDOWS_S:
            tag = f"ref={ref}_last{win}s"
            E, keep = [], []
            for it in items:
                try:
                    w = eeg_windows(glob.glob(f"{base}/Data/PSG/{it['file']}")[0], chans, ref, win)
                except Exception as e:
                    log("skip", it["file"], repr(e)[:120]); continue
                with torch.no_grad():
                    z = dec(torch.tensor(w, device=DEV)).mean(0)
                E.append(F.normalize(z, dim=0).cpu().numpy()); keep.append(it)
            E = np.stack(E)
            T = np.stack([emb.report(it["report"]) if it["report"] else np.zeros(768, np.float32) for it in keep])
            run = {}
            subsets = {
                "primary_sleep_with_report": [k for k, it in enumerate(keep) if it["stage"] != 0 and it["n_content"] >= MIN_CONTENT_WORDS],
                "all_with_report": [k for k, it in enumerate(keep) if it["n_content"] >= MIN_CONTENT_WORDS],
                "REM": [k for k, it in enumerate(keep) if it["stage"] == 5 and it["n_content"] >= MIN_CONTENT_WORDS],
                "N1": [k for k, it in enumerate(keep) if it["stage"] == 1 and it["n_content"] >= MIN_CONTENT_WORDS],
                "N2N3": [k for k, it in enumerate(keep) if it["stage"] in (2, 3) and it["n_content"] >= MIN_CONTENT_WORDS],
                "wake_last_epoch": [k for k, it in enumerate(keep) if it["stage"] == 0 and it["n_content"] >= MIN_CONTENT_WORDS],
            }
            for name, idx in subsets.items():
                if len(idx) < 8:
                    run[name] = {"n": len(idx), "note": "too few"}; continue
                S = E[idx] @ T[idx].T
                subj = np.array([keep[k]["subject"] for k in idx])
                g = fast_perm_global(S, N_PERM)
                w_ = fast_perm_within(S, subj, N_PERM)
                run[name] = {"n": len(idx), "n_subjects": int(len(set(subj))),
                             "global_percentile": g[0], "global_p": g[1], "global_null_mean": g[2],
                             "within_subject_percentile": w_[0], "within_subject_p": w_[1],
                             "within_null_mean": w_[2]}
                log(tag, name, run[name])
            results["runs"][tag] = run

            if ref == REFS[0] and win == PRIMARY_WINDOW:
                pidx = subsets["primary_sleep_with_report"]
                ct, names, csim = concept_test(E[pidx], [keep[k]["report"] for k in pidx], emb)
                results["concept_test_primary"] = ct
                log("concept test", {k: v for k, v in ct.items() if k != "top_mentioned"})
                S = E[pidx] @ T[pidx].T
                pct = own_rank_percentile(S)
                with open(f"{WORK}/per_dream_primary.csv", "w", newline="") as f:
                    wr = csv.writer(f)
                    wr.writerow(["case", "subject", "stage", "own_report_percentile", "top10_decoded_concepts", "report"])
                    for r, k in enumerate(pidx):
                        top = [names[j] for j in np.argsort(-csim[r])[:10]]
                        wr.writerow([keep[k]["case"], keep[k]["subject"], keep[k]["stage"],
                                     round(float(pct[r]), 3), "; ".join(top), keep[k]["report"][:400]])

    results["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(results, open(f"{WORK}/results_step3.json", "w"), indent=2, default=str)
    open(f"{WORK}/log_step3.txt", "w").write("\n".join(LOG))
    log("done in", results["minutes"], "min")


main()
