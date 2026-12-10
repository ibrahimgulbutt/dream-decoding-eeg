# Step 2b: positive control - can the awake decoder read SINGLE trials from UNSEEN people?
# ------------------------------------------------------------
# Step 2 scored each test image on EEG averaged over 80 repetitions. A dream happens once,
# so the fair comparison is single-trial decoding. If awake single trials from a new person
# are already near chance, dream decoding with this decoder cannot work.
#
# Same decoder recipe as Step 2 (trained on 4-rep averages of 9 people), tested on the
# held-out person with k = 1, 2, 5, 10, 20, 80 repetitions averaged.
# Metrics: top-1/top-5 (200-way) AND the dream-test metric "own-item percentile" (0.5 = chance),
# for images and for text prompts. Also a collapse check: how many distinct top-1 concepts
# the decoder outputs across single trials (a collapsed decoder gives the same answer every time).

import glob, json, os, random, shutil, subprocess, time, zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HELD_OUT = [2, 4, 6, 8]            # LOSO folds (subset to save GPU time)
SUBJECTS = list(range(1, 11))
KS = [1, 2, 5, 10, 20, 80]
EPOCHS, PATIENCE, BATCH, LR, SEED = 200, 15, 1024, 2e-4, 2026
N_VAL_CONCEPTS = 74
WORK = "/kaggle/working"
TMP = "/kaggle/tmp" if os.path.isdir("/kaggle") else "./tmp"
os.makedirs(TMP, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LOG = []
OSF_SUB = {1: "nb8wr", 2: "u43p5", 3: "fy4n6", 4: "py8jz", 5: "2cn7v",
           6: "bd83f", 7: "mw8hr", 8: "n9bzm", 9: "fv6jz", 10: "8fyu9"}


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.append(s)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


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


def load_subject(s):
    """train: (16540,17,100) mean over 4 reps; test: (200,80,17,100) ALL single trials."""
    z = fetch(f"https://osf.io/download/{OSF_SUB[s]}/", f"{TMP}/sub-{s:02d}.zip")
    out = f"{TMP}/sub-{s:02d}"
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out)
    dtr = np.load(glob.glob(f"{out}/**/preprocessed_eeg_training.npy", recursive=True)[0], allow_pickle=True).item()
    dte = np.load(glob.glob(f"{out}/**/preprocessed_eeg_test.npy", recursive=True)[0], allow_pickle=True).item()
    tr = dtr["preprocessed_eeg_data"].mean(1).astype(np.float32)
    te = dte["preprocessed_eeg_data"].astype(np.float32)
    shutil.rmtree(out); os.remove(z)
    # per-subject, per-channel z-score from TRAIN stats (applied to both)
    m = tr.mean(axis=(0, 2), keepdims=True); sd = tr.std(axis=(0, 2), keepdims=True) + 1e-6
    return (tr - m) / sd, (te - m[:, None]) / sd[:, None]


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


def clip_loss(z, t, scale):
    logits = scale.exp().clamp(max=100) * z @ t.T
    y = torch.arange(len(z), device=z.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


def train(Xtr, Ytr, Xva, Yva, tag):
    seed_all(SEED)
    Xtr, Ytr = torch.tensor(Xtr, device=DEV), torch.tensor(Ytr, device=DEV)
    Xva, Yva = torch.tensor(Xva, device=DEV), torch.tensor(Yva, device=DEV)
    m = EEGEncoder().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    best, best_state, bad = 1e9, None, 0
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, len(perm) - BATCH // 4, BATCH):
            idx = perm[i:i + BATCH]
            loss = clip_loss(m(Xtr[idx]), Ytr[idx], m.logit_scale)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = clip_loss(m(Xva), Yva, m.logit_scale).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    m.load_state_dict(best_state)
    log(f"[{tag}] stopped at epoch {ep + 1}, best val loss {best:.3f}")
    return m.eval()


@torch.no_grad()
def score(Z, T):
    """Z: (n_items, 768) EEG embeddings in test-item order; T: (200, 768) targets."""
    sim = Z @ T.T
    own = sim[np.arange(len(Z)), np.arange(len(Z))][:, None]
    rank = (sim > own).sum(1)
    return {"top1": float((rank < 1).mean() * 100), "top5": float((rank < 5).mean() * 100),
            "percentile": float(((sim < own).sum(1) / (sim.shape[1] - 1)).mean())}


@torch.no_grad()
def embed(m, X):
    return torch.cat([m(torch.tensor(X[i:i + 4096], device=DEV)).cpu() for i in range(0, len(X), 4096)]).numpy()


def evaluate(m, te, img_te, txt_te, names_te, rng):
    """te: (200, 80, 17, 100). For each k, average k random reps (10 draws), score."""
    out = {}
    for k in KS:
        draws = 1 if k == 80 else (80 if k == 1 else 10)
        acc = {f"{t}_{s}": [] for t in ("image", "text") for s in ("top1", "top5", "percentile")}
        top1_concepts = []
        for d in range(draws):
            if k == 1:
                X = te[:, d]                                            # every single repetition once
            else:
                idx = np.stack([rng.choice(80, k, replace=False) for _ in range(200)])
                X = np.stack([te[i, idx[i]].mean(0) for i in range(200)])
            Z = embed(m, X)
            for t, T in (("image", img_te), ("text", txt_te)):
                for s, v in score(Z, T).items():
                    acc[f"{t}_{s}"].append(v)
            top1_concepts.extend(np.argmax(Z @ txt_te.T, 1).tolist())
        out[k] = {kk: float(np.mean(v)) for kk, v in acc.items()}
        out[k]["distinct_top1_text_concepts"] = int(len(set(top1_concepts)))
        out[k]["most_common_top1_share"] = float(np.bincount(top1_concepts).max() / len(top1_concepts))
    return out


def main():
    t0 = time.time()
    log("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
    ct = np.load(glob.glob("/kaggle/input/**/clip_targets.npz", recursive=True)[0], allow_pickle=True)
    img_tr, img_te, txt_te = ct["img_tr"], ct["img_te"], ct["txt_te"]
    names_te, train_concepts = list(ct["names_te"]), list(ct["train_concepts"])
    concepts = sorted(set(train_concepts))
    val_c = set(np.random.RandomState(SEED).choice(concepts, N_VAL_CONCEPTS, replace=False))
    va = np.array([c in val_c for c in train_concepts]); tr_mask = ~va

    data = {}
    for s in SUBJECTS:
        data[s] = load_subject(s)
        log(f"subject {s} loaded", data[s][0].shape, data[s][1].shape)

    rng = np.random.default_rng(SEED)
    results = {"chance": {"top1": 0.5, "top5": 2.5, "percentile": 0.5}, "loso": {}}
    for s in HELD_OUT:
        others = [o for o in SUBJECTS if o != s]
        m = train(np.concatenate([data[o][0][tr_mask] for o in others]),
                  np.concatenate([img_tr[tr_mask]] * len(others)),
                  np.concatenate([data[o][0][va] for o in others]),
                  np.concatenate([img_tr[va]] * len(others)), f"loso s{s}")
        results["loso"][s] = evaluate(m, data[s][1], img_te, txt_te, names_te, rng)
        for k in KS:
            log(f"loso s{s} k={k}", {kk: round(v, 3) for kk, v in results["loso"][s][k].items()})

    results["loso_mean"] = {k: {kk: float(np.mean([results["loso"][s][k][kk] for s in HELD_OUT]))
                                for kk in results["loso"][HELD_OUT[0]][k]} for k in KS}
    for k in KS:
        log("MEAN k=%d" % k, {kk: round(v, 3) for kk, v in results["loso_mean"][k].items()})
    results["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(results, open(f"{WORK}/results_step2b.json", "w"), indent=2)
    open(f"{WORK}/log_step2b.txt", "w").write("\n".join(LOG))
    log("done in", results["minutes"], "min")


main()
