# Step 2c: a stronger, dream-oriented awake decoder
# ------------------------------------------------------------
# Lessons from Steps 2/2b/3:
#   - dreams are single events, but the Step 2 decoder was trained on 4-rep averages
#   - averaging pushes outputs toward a few "hub" answers (collapse)
#   - dreams are compared with TEXT, but Step 2 only learned image targets
# Changes vs Step 2 (same 17 posterior channels, 100 Hz, 1 s, so it fits the dream data):
#   1. train on SINGLE trials (random 1/1/2/4-rep mixes per batch) instead of 4-rep averages
#   2. augmentation: time shift, amplitude scaling, channel dropout, noise
#   3. channel-attention front end (ATM-style transformer over channels) + wider conv
#   4. extra loss: classify the trial's concept via CLIP TEXT "a photo of a <concept>"
#   5. model selection on single-trial val percentile (not 4-rep val loss)
# Evaluation: LOSO on persons 2, 4, 6, 8, single trials (k=1) and k=80, same metrics as Step 2b,
# so the numbers compare directly (Step 2b k=1: image pct 0.646, text pct 0.546).
# Then train on all 10 people and save eeg_clip_strong.pt for Step 3b.

import glob, json, os, random, shutil, subprocess, time, zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HELD_OUT = [2, 4, 6, 8]
SUBJECTS = list(range(1, 11))
EPOCHS, PATIENCE, BATCH, LR, SEED = 40, 6, 1024, 3e-4, 2026
TEXT_W = 0.5                      # weight of the concept-text loss
K_CHOICES = [1, 1, 2, 4]          # reps averaged per training batch (mostly single trials)
N_VAL_CONCEPTS = 74
CLIP_NAME = "openai/clip-vit-large-patch14"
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
    """train: (16540,4,17,100) ALL reps, float16; test: (200,80,17,100) all single trials, float16."""
    z = fetch(f"https://osf.io/download/{OSF_SUB[s]}/", f"{TMP}/sub-{s:02d}.zip")
    out = f"{TMP}/sub-{s:02d}"
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out)
    dtr = np.load(glob.glob(f"{out}/**/preprocessed_eeg_training.npy", recursive=True)[0], allow_pickle=True).item()
    dte = np.load(glob.glob(f"{out}/**/preprocessed_eeg_test.npy", recursive=True)[0], allow_pickle=True).item()
    tr = dtr["preprocessed_eeg_data"].astype(np.float32)
    te = dte["preprocessed_eeg_data"].astype(np.float32)
    ch = list(dtr["ch_names"])
    del dtr, dte
    shutil.rmtree(out); os.remove(z)
    # per-subject, per-channel z-score from single-trial train stats (dreams: per-recording z-score)
    m = tr.mean(axis=(0, 1, 3), keepdims=True); sd = tr.std(axis=(0, 1, 3), keepdims=True) + 1e-6
    return ((tr - m) / sd).astype(np.float16), ((te - m) / sd).astype(np.float16), ch


# ---------------- model (copied verbatim into Step 3b) ----------------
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


def clip_loss(z, t, scale):
    logits = scale.exp().clamp(max=100) * z @ t.T
    y = torch.arange(len(z), device=z.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


def augment(x):
    B = x.shape[0]
    shift = int(torch.randint(-5, 6, (1,)))
    x = torch.roll(x, shift, dims=2)
    x = x * (0.8 + 0.4 * torch.rand(B, x.shape[1], 1, device=x.device))
    x = x * (torch.rand(B, x.shape[1], 1, device=x.device) > 0.1).float()
    return x + 0.1 * torch.randn_like(x)


def draw_batch(X, idx):
    """X: (N,4,C,T) fp16 on GPU. Average a random subset of k reps per trial."""
    k = random.choice(K_CHOICES)
    xb = X[idx].float()
    if k == 4:
        return xb.mean(1)
    order = torch.rand(len(idx), 4, device=X.device).argsort(1)[:, :k]
    return torch.gather(xb, 1, order[:, :, None, None].expand(-1, -1, *xb.shape[2:])).mean(1)


@torch.no_grad()
def embed(m, X):
    return torch.cat([m(torch.as_tensor(X[i:i + 4096], device=DEV).float()).cpu()
                      for i in range(0, len(X), 4096)]).numpy()


def mean_pct(Z, T, own):
    sim = Z @ T.T
    o = sim[np.arange(len(Z)), own][:, None]
    return float(((sim < o).sum(1) / (sim.shape[1] - 1)).mean())


def train(Xtr, img_idx, con_idx, Xva_single, va_img_idx, img_tr, con_txt, tag):
    """Xtr (N,4,C,T) fp16; img_idx -> row of img_tr; con_idx -> row of con_txt."""
    seed_all(SEED)
    X = torch.as_tensor(Xtr, device=DEV)
    I = torch.as_tensor(img_idx, device=DEV); Cc = torch.as_tensor(con_idx, device=DEV)
    IMG = torch.as_tensor(img_tr, device=DEV); TXT = torch.as_tensor(con_txt, device=DEV)
    va_targets, va_own = np.unique(va_img_idx, return_inverse=True)
    m = StrongEncoder(n_ch=X.shape[2], n_t=X.shape[3]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best, best_state, bad = -1, None, 0
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(perm) - BATCH // 4, BATCH):
            idx = perm[i:i + BATCH]
            z = m(augment(draw_batch(X, idx)))
            loss = clip_loss(z, IMG[I[idx]], m.logit_scale)
            loss = loss + TEXT_W * F.cross_entropy(m.text_scale.exp().clamp(max=100) * z @ TXT.T, Cc[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        m.eval()
        v = mean_pct(embed(m, Xva_single), img_tr[va_targets], va_own)   # single-trial val percentile
        if v > best + 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
        if ep % 5 == 0:
            log(f"[{tag}] ep {ep + 1} loss {loss.item():.3f} val single-trial pct {v:.4f}")
    m.load_state_dict(best_state)
    log(f"[{tag}] stopped at epoch {ep + 1}, best val single-trial pct {best:.4f}")
    del X
    torch.cuda.empty_cache()
    return m.eval()


def score(Z, T):
    sim = Z @ T.T
    own = sim[np.arange(len(Z)), np.arange(len(Z))][:, None]
    rank = (sim > own).sum(1)
    return {"top1": float((rank < 1).mean() * 100), "top5": float((rank < 5).mean() * 100),
            "percentile": float(((sim < own).sum(1) / (sim.shape[1] - 1)).mean())}


def evaluate(m, te, img_te, txt_te):
    out = {}
    for k in (1, 80):
        acc = {f"{t}_{s}": [] for t in ("image", "text") for s in ("top1", "top5", "percentile")}
        top1 = []
        for d in (range(80) if k == 1 else [0]):
            X = te[:, d] if k == 1 else te.astype(np.float32).mean(1)
            Z = embed(m, X)
            for t, T in (("image", img_te), ("text", txt_te)):
                for s, v in score(Z, T).items():
                    acc[f"{t}_{s}"].append(v)
            top1.extend(np.argmax(Z @ txt_te.T, 1).tolist())
        out[k] = {kk: float(np.mean(v)) for kk, v in acc.items()}
        out[k]["distinct_top1_text_concepts"] = int(len(set(top1)))
        out[k]["most_common_top1_share"] = float(np.bincount(top1).max() / len(top1))
    return out


@torch.no_grad()
def concept_text_embeddings(names):
    from transformers import CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained(CLIP_NAME).to(DEV).eval()
    tok = CLIPTokenizer.from_pretrained(CLIP_NAME)
    out = []
    for i in range(0, len(names), 256):
        tk = tok([f"a photo of a {n}" for n in names[i:i + 256]], return_tensors="pt", padding=True).to(DEV)
        f = model.text_projection(model.text_model(input_ids=tk["input_ids"],
                                                   attention_mask=tk["attention_mask"]).pooler_output)
        out.append(F.normalize(f.float(), dim=-1).cpu())
    del model; torch.cuda.empty_cache()
    return torch.cat(out).numpy()


def main():
    t0 = time.time()
    log("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
    ct = np.load(glob.glob("/kaggle/input/**/clip_targets.npz", recursive=True)[0], allow_pickle=True)
    img_tr, img_te, txt_te = ct["img_tr"], ct["img_te"], ct["txt_te"]
    train_concepts = list(ct["train_concepts"])
    concepts = sorted(set(train_concepts))
    val_c = set(np.random.RandomState(SEED).choice(concepts, N_VAL_CONCEPTS, replace=False))
    va = np.array([c in val_c for c in train_concepts]); tr_mask = ~va
    fit_concepts = [c for c in concepts if c not in val_c]
    cid = {c: i for i, c in enumerate(fit_concepts)}
    con_txt = concept_text_embeddings([c.split("_", 1)[1].replace("_", " ") for c in fit_concepts])
    tr_rows = np.where(tr_mask)[0]; va_rows = np.where(va)[0]
    con_idx_rows = np.array([cid[train_concepts[r]] for r in tr_rows])
    log("fit concepts", len(fit_concepts), "val concepts", len(val_c))

    data, ch = {}, None
    for s in SUBJECTS:
        tr, te, ch = load_subject(s)
        data[s] = (tr, te)
        log(f"subject {s} loaded", tr.shape, te.shape)

    def build(subjs):
        Xtr = np.concatenate([data[o][0][tr_rows] for o in subjs])
        img_idx = np.concatenate([tr_rows] * len(subjs))
        con_idx = np.concatenate([con_idx_rows] * len(subjs))
        Xva = np.concatenate([data[o][0][va_rows].reshape(-1, *data[o][0].shape[2:]) for o in subjs])
        va_img = np.concatenate([np.repeat(va_rows, 4)] * len(subjs))
        return Xtr, img_idx, con_idx, Xva, va_img

    results = {"config": dict(epochs=EPOCHS, batch=BATCH, lr=LR, text_w=TEXT_W, k_choices=K_CHOICES,
                              channels=ch), "loso": {},
               "step2b_reference_k1": {"image_percentile": 0.646, "text_percentile": 0.546,
                                       "distinct_top1": 165.5}}
    for s in HELD_OUT:
        others = [o for o in SUBJECTS if o != s]
        Xtr, ii, cc, Xva, vi = build(others)
        m = train(Xtr, ii, cc, Xva, vi, img_tr, con_txt, f"loso s{s}")
        del Xtr, Xva
        results["loso"][s] = evaluate(m, data[s][1], img_te, txt_te)
        for k in (1, 80):
            log(f"loso s{s} k={k}", {kk: round(v, 3) for kk, v in results["loso"][s][k].items()})
        json.dump(results, open(f"{WORK}/results_step2c.json", "w"), indent=2)

    results["loso_mean"] = {k: {kk: float(np.mean([results["loso"][s][k][kk] for s in HELD_OUT]))
                                for kk in results["loso"][HELD_OUT[0]][k]} for k in (1, 80)}
    for k in (1, 80):
        log("MEAN k=%d" % k, {kk: round(v, 3) for kk, v in results["loso_mean"][k].items()})

    Xtr, ii, cc, Xva, vi = build(SUBJECTS)
    m = train(Xtr, ii, cc, Xva, vi, img_tr, con_txt, "all")
    torch.save({"arch": "strong", "state_dict": m.state_dict(), "channels": ch, "sfreq": 100, "tmin": -0.2,
                "n_t": 100, "clip": CLIP_NAME}, f"{WORK}/eeg_clip_strong.pt")
    log("saved eeg_clip_strong.pt")

    results["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(results, open(f"{WORK}/results_step2c.json", "w"), indent=2)
    open(f"{WORK}/log_step2c.txt", "w").write("\n".join(LOG))
    log("done in", results["minutes"], "min")


main()
