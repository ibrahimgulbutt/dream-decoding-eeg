# Step 3c (EXPLORATORY): why do dreams score slightly BELOW chance? Confound check.
# ------------------------------------------------------------
# Plan written in RESEARCH.md section 4c before running. Reuses Step 3b code (decoders, windows, scorings).
# Tests: stratified permutation nulls, pairwise shared-variable similarity, residualized embeddings,
# band-power / report-length correlations. Two-sided p-values.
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
WINDOW_S = 30
REF = "average"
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
    """Download with stall protection: abort if < 50 KB/s for 60 s, then retry (resuming)."""
    if os.path.exists(dst):
        return dst
    for attempt in range(8):
        r = subprocess.run(["curl", "-sSL", "--retry", "3", "--connect-timeout", "30",
                            "--speed-limit", "50000", "--speed-time", "60",
                            "-C", "-", "-o", dst + ".part", url])
        if r.returncode == 0:
            os.rename(dst + ".part", dst)
            return dst
        log(f"download stalled/failed (curl {r.returncode}), retry {attempt + 1}: {url}")
        time.sleep(5)
    raise RuntimeError("download failed: " + url)


# ---------------- decoders ----------------
class EEGEncoder(nn.Module):
    """Step 2 architecture ("nice")."""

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


class StrongEncoder(nn.Module):
    """Channel-attention (ATM-style) front end + wider NICE-style conv + residual projection."""

    def __init__(self, n_ch=17, n_t=100, emb=768, d=128, k=64):
        super().__init__()
        self.tok = nn.Linear(n_t, d)
        self.pos = nn.Parameter(torch.zeros(1, n_ch, d))
        self.att = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d, 4, 2 * d, dropout=0.25, batch_first=True, norm_first=True), 1)
        self.back = nn.Linear(d, n_t)
        self.conv = nn.Sequential(
            nn.Conv2d(1, k, (1, 25)), nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(k), nn.ELU(),
            nn.Conv2d(k, k, (n_ch, 1)), nn.BatchNorm2d(k), nn.ELU(), nn.Dropout(0.5),
            nn.Conv2d(k, k // 2, (1, 1)), nn.Flatten())
        with torch.no_grad():
            dd = self.conv(torch.zeros(1, 1, n_ch, n_t)).shape[1]
        self.proj = nn.Linear(dd, emb)
        self.res = nn.Sequential(nn.GELU(), nn.Linear(emb, emb), nn.Dropout(0.5))
        self.norm = nn.LayerNorm(emb)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))
        self.text_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def forward(self, x):
        x = x + self.back(self.att(self.tok(x) + self.pos))      # channel attention, residual
        h = self.proj(self.conv(x.unsqueeze(1)))
        return F.normalize(self.norm(h + self.res(h)), dim=-1)




def load_decoders():
    out = {}
    for path in sorted(glob.glob("/kaggle/input/**/*.pt", recursive=True) + glob.glob("./*.pt")):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or "state_dict" not in ck:
            continue
        arch = ck.get("arch", "nice")
        cls = StrongEncoder if arch == "strong" else EEGEncoder
        m = cls(n_ch=len(ck["channels"]), n_t=ck["n_t"])
        m.load_state_dict(ck["state_dict"])
        out[arch] = (m.to(DEV).eval(), list(ck["channels"]))
        log("decoder", arch, "from", path)
    if not out:
        raise FileNotFoundError("no decoder checkpoint found: attach Step 2 / Step 2c outputs")
    return out


@torch.no_grad()
def adabn(model, windows):
    """Copy of model whose BatchNorm running stats are re-estimated on sleep windows (no labels used)."""
    import copy
    m = copy.deepcopy(model)
    bns = [mod for mod in m.modules() if isinstance(mod, nn.BatchNorm2d)]
    for bn in bns:
        bn.reset_running_stats(); bn.momentum = None          # cumulative average
    m.eval()
    for bn in bns:
        bn.train()
    X = torch.tensor(windows, device=DEV)
    perm = torch.randperm(len(X), device=DEV)
    for i in range(0, len(X), 512):
        m(X[perm[i:i + 512]])
    return m.eval()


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


# ---------------- scoring variants ----------------
METHODS = ["mean", "center", "colz", "win_colz"]


def _unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


def score_matrix(W, T, method):
    """W: list of (n_win_i, 768) window embeddings per dream; T: (n_targets, 768). Returns (n_dreams, n_targets)."""
    E = _unit(np.stack([w.mean(0) for w in W]))
    if method == "mean":
        return E @ T.T
    if method == "center":
        return _unit(E - E.mean(0)) @ _unit(T - T.mean(0)).T
    if method == "colz":
        S = E @ T.T
        return (S - S.mean(0)) / (S.std(0) + 1e-12)
    if method == "win_colz":
        Wall = np.concatenate(W)
        Sw = Wall @ T.T
        Sw = (Sw - Sw.mean(0)) / (Sw.std(0) + 1e-12)
        cuts = np.cumsum([0] + [len(w) for w in W])
        return np.stack([Sw[cuts[i]:cuts[i + 1]].mean(0) for i in range(len(W))])
    raise ValueError(method)


# ---------------- concept test (fixed matcher) ----------------
# THINGS concept names that are also common verbs / function words / other senses in speech.
AMBIGUOUS = set("""can saw bat bow fan file nail ring seal spring tank tie trunk match pitcher pool watch block
key bar case chest club deck fly iron jack jam lock nut organ palm plant press punch rock roll ruler scale
shell sink slide stamp star stick stool straw tape tire top trap wave wing yard bill bank board cap card
chain change cell clip current date line note park pick pin pitch plane pole post ram ray rest sign space
spot square stall step tip trip well light fire face back head hand""".split())


def concept_names():
    meta = np.load(fetch("https://osf.io/download/qkgtf/", f"{TMP}/image_metadata.npy"), allow_pickle=True).item()
    return sorted({c.split("_", 1)[1].replace("_", " ") for c in
                   list(meta["train_img_concepts"]) + list(meta["test_img_concepts"])})


def find_mentions(reports, names, drop_ambiguous=True):
    pats = [(j, re.compile(r"\b" + re.escape(n) + r"(s|es)?\b")) for j, n in enumerate(names)
            if not (drop_ambiguous and n in AMBIGUOUS)]
    return [[j for j, pt in pats if pt.search(t.lower())] for t in reports]


def concept_test(S, mentions, names, n_perm):
    pct = np.argsort(np.argsort(S, axis=1), axis=1) / (S.shape[1] - 1)
    have = [i for i, m in enumerate(mentions) if m]
    if len(have) < 5:
        return {"n_dreams_with_concepts": len(have)}

    def stat(assign):
        return np.mean([pct[i, mentions[assign[i]]].mean() for i in have])

    obs = stat(np.arange(len(S)))
    null = []
    for _ in range(n_perm):
        p = np.arange(len(S)); p[have] = RNG.permutation(np.array(have))
        null.append(stat(p))
    null = np.array(null)
    return {"n_dreams_with_concepts": len(have), "mean_concept_percentile": float(obs),
            "perm_p": float((1 + (null >= obs).sum()) / (1 + len(null))), "null_mean": float(null.mean()),
            "top_mentioned": Counter(names[j] for i in have for j in mentions[i]).most_common(25)}


# ---------------- confound check ----------------
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30)}
CONFIGS = [("nice", "colz"), ("nice", "win_colz"), ("strong", "colz"), ("strong", "win_colz"), ("strong", "mean")]


def band_power(edf, chans, last_s):
    """Relative band power over the posterior channels in the last `last_s` s (average reference)."""
    from scipy.signal import welch
    raw = mne.io.read_raw_edf(edf, preload=True)
    raw.rename_channels({c: c.replace("-REF", "").upper() for c in raw.ch_names})
    raw.pick([c for c in raw.ch_names if c not in ("LOC-A2", "ROC-A1", "EMG 1-2", "A1", "A2", "EDF ANNOTATIONS")])
    raw.set_eeg_reference("average", projection=False)
    raw.filter(0.5, 40.0); raw.resample(100)
    picks = [c for c in raw.ch_names if c.upper() in {x.upper() for x in chans}]
    x = raw.get_data(picks=picks)[:, -int(last_s * 100):]
    f, p = welch(x, fs=100, nperseg=400)
    p = p.mean(0)
    tot = p[(f >= 0.5) & (f < 30)].sum()
    return {b: float(p[(f >= lo) & (f < hi)].sum() / tot) for b, (lo, hi) in BANDS.items()}


def strat_null(S, groups, n_perm):
    """Own-report percentile under shuffles of reports WITHIN groups (2-sided p vs observed)."""
    ident = np.arange(len(S))
    obs = own_rank_percentile(S).mean()
    gidx = [np.where(groups == g)[0] for g in np.unique(groups)]
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = ident.copy()
        for g in gidx:
            p[g] = RNG.permutation(g)
        null[k] = own_rank_percentile(S[:, p]).mean()
    p2 = (1 + (np.abs(null - null.mean()) >= abs(obs - null.mean())).sum()) / (1 + n_perm)
    return {"observed": float(obs), "null_mean": float(null.mean()), "null_sd": float(null.std()), "p_two_sided": float(p2)}


def residualize(M, labels_list):
    """Remove group means (sequentially) for each grouping variable, then renormalize rows."""
    M = M.copy()
    for lab in labels_list:
        for g in np.unique(lab):
            M[lab == g] -= M[lab == g].mean(0)
    return _unit(M)


def pairwise(S, var):
    """Mean z-scored similarity of non-own pairs sharing vs not sharing `var`."""
    Z = (S - S.mean()) / S.std()
    off = ~np.eye(len(S), dtype=bool)
    same = (var[:, None] == var[None, :]) & off
    diff = (var[:, None] != var[None, :]) & off
    return {"same": float(Z[same].mean()), "different": float(Z[diff].mean()),
            "same_minus_diff": float(Z[same].mean() - Z[diff].mean()), "own": float(np.diag(Z).mean())}


def main():
    t0 = time.time()
    from scipy.stats import spearmanr
    decoders = load_decoders()
    chans = next(iter(decoders.values()))[1]
    base, records, reports = get_dream_data()
    emb = TextEmbedder()

    keep, wins, bp = [], [], []
    for fn, rec in sorted(records.items()):
        clean = clean_report(reports.get(fn, "") or "")
        it = dict(file=fn, case=rec["Case ID"], subject=rec["Subject ID"], stage=int(rec["Last sleep stage"]),
                  n_content=len(content_words(clean)), n_words=len(clean.split()), report=clean)
        if it["stage"] == 0 or it["n_content"] < MIN_CONTENT_WORDS:
            continue
        edf = glob.glob(f"{base}/Data/PSG/{fn}")[0]
        try:
            wins.append(eeg_windows(edf, chans, REF, WINDOW_S)); bp.append(band_power(edf, chans, WINDOW_S)); keep.append(it)
        except Exception as e:
            log("skip", fn, repr(e)[:120])
    n = len(keep)
    log("primary dreams", n)
    stage = np.array(["N2N3" if it["stage"] in (2, 3) else str(it["stage"]) for it in keep])
    proto = np.array([re.sub(r"\d+$", "", it["case"].split("_", 1)[1]) for it in keep])   # SO / REM / NREM / Morning
    subj = np.array([it["subject"] for it in keep])
    loglen = np.log([it["n_words"] for it in keep])
    lent = np.digitize(loglen, np.quantile(loglen, [1 / 3, 2 / 3]))
    stage_len = np.array([f"{a}|{b}" for a, b in zip(stage, lent)])
    log("stage", Counter(stage), "protocol", Counter(proto))
    T = np.stack([emb.report(it["report"]) for it in keep])

    results = {"n": n, "configs": {}}
    W_cache = {}
    for dname, method in CONFIGS:
        if dname not in decoders:
            continue
        if dname not in W_cache:
            with torch.no_grad():
                W_cache[dname] = [decoders[dname][0](torch.tensor(w, device=DEV)).cpu().numpy() for w in wins]
        W = W_cache[dname]
        S = score_matrix(W, T, method)
        tag = f"{dname}|{method}"
        r = {"strat_null": {}, "pairwise": {}, "residualized": {}, "correlations": {}}
        for gname, g in [("none(global)", np.zeros(n)), ("stage", stage), ("protocol", proto),
                         ("length_tertile", lent), ("subject", subj), ("stage_x_length", stage_len)]:
            r["strat_null"][gname] = strat_null(S, g, 5000)
            x = r["strat_null"][gname]
            log(f"{tag:18s} null within {gname:15s}: obs {x['observed']:.3f} null {x['null_mean']:.3f} "
                f"(sd {x['null_sd']:.3f}) p2={x['p_two_sided']:.3f}")
        for vname, v in [("stage", stage), ("protocol", proto), ("subject", subj), ("length_tertile", lent)]:
            r["pairwise"][vname] = pw = pairwise(S, v)
            log(f"{tag:18s} pairs sharing {vname:15s}: same {pw['same']:+.3f} diff {pw['different']:+.3f} "
                f"(same-diff {pw['same_minus_diff']:+.3f}); own pairs {pw['own']:+.3f}")
        for rname, labs in [("stage", [stage]), ("stage+protocol", [stage, proto]),
                            ("stage+protocol+length", [stage, proto, lent]),
                            ("stage+protocol+length+subject", [stage, proto, lent, subj])]:
            # residualize at the dream level (mean window embedding) and for reports
            E = _unit(np.stack([w.mean(0) for w in W]))
            Er, Tr = residualize(E, labs), residualize(T, labs)
            Sr = Er @ Tr.T
            if method in ("colz", "win_colz"):
                Sr = (Sr - Sr.mean(0)) / (Sr.std(0) + 1e-12)
            g = fast_perm_global(Sr, 5000)
            wv = fast_perm_within(Sr, subj, 2000)
            r["residualized"][rname] = {"percentile": g[0], "p_one_sided_above": g[1], "null_mean": g[2],
                                        "within_subject_percentile": wv[0], "within_p": wv[1]}
            log(f"{tag:18s} residualized [{rname:30s}]: pct {g[0]:.3f} (p_above={g[1]:.3f}) within {wv[0]:.3f} (p={wv[1]:.3f})")
        own = own_rank_percentile(S)
        for cname, cv in [("report_log_length", loglen)] + [(f"rel_{b}", np.array([x[b] for x in bp])) for b in BANDS]:
            rho, p = spearmanr(own, cv)
            r["correlations"][cname] = {"rho": float(rho), "p": float(p)}
        log(f"{tag:18s} own-pct correlations:", {k: f"{v['rho']:+.2f} (p={v['p']:.3f})" for k, v in r["correlations"].items()})
        r["own_pct_by_stage"] = {s_: float(own[stage == s_].mean()) for s_ in np.unique(stage)}
        r["own_pct_by_protocol"] = {s_: float(own[proto == s_].mean()) for s_ in np.unique(proto)}
        log(f"{tag:18s} own pct by stage", r["own_pct_by_stage"], "by protocol", r["own_pct_by_protocol"])
        results["configs"][tag] = r

    # does EEG state itself differ by stage and report length? (sanity: how strong are the nuisance links)
    for b in BANDS:
        v = np.array([x[b] for x in bp])
        rho, p = spearmanr(v, loglen)
        results.setdefault("bandpower_vs_length", {})[b] = {"rho": float(rho), "p": float(p),
                                                          "by_stage": {s_: float(v[stage == s_].mean()) for s_ in np.unique(stage)}}
    log("band power vs report length / by stage", results["bandpower_vs_length"])
    results["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(results, open(f"{WORK}/results_step3c.json", "w"), indent=2, default=str)
    open(f"{WORK}/log_step3c.txt", "w").write("\n".join(LOG))
    log("done in", results["minutes"], "min")


main()
