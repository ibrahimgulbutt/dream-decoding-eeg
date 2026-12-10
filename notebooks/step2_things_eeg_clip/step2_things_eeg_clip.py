# Step 2: EEG -> CLIP decoder on THINGS-EEG2 (awake data)
# ------------------------------------------------------------
# Goal: teach a small network to map 1 s of EEG (17 posterior channels,
# 100 Hz) into CLIP space, where pictures AND text live together.
# Later (Step 3) the same network is applied to dream EEG, and its output
# is compared with CLIP embeddings of dream-report text.
#
# Runs on Kaggle (GPU T4, internet ON). Data: official THINGS-EEG2
# preprocessed files from OSF (Gifford et al. 2022, CC-BY 4.0).
#
# Experiments
#   A. intra-subject : train+test on the same person (standard benchmark)
#   B. LOSO          : train on 9 people, test on the 10th (unseen person)
#                      -> this is what matters for dreams (new people)
#   C. all-subjects  : train on all 10, save weights for Step 3
# Metrics (200-way, test concepts never seen in training)
#   image top-1 / top-5 : EEG embedding vs CLIP image embeddings
#   text  top-1 / top-5 : EEG embedding vs CLIP text "a photo of a <concept>"
#   chance = 0.5 % / 2.5 %

import glob, json, os, random, shutil, subprocess, time, zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- config ----------------
SUBJECTS = list(range(1, 11))
RUN_INTRA = True
RUN_LOSO = True
RUN_ALL = True
EPOCHS = 200
PATIENCE = 15
BATCH = 1024
LR = 2e-4
N_VAL_CONCEPTS = 74            # 74 concepts x 10 images = 740 validation images
CLIP_NAME = "openai/clip-vit-large-patch14"   # 768-d image/text space
SEED = 2026

WORK = "/kaggle/working"
TMP = "/kaggle/tmp" if os.path.isdir("/kaggle") else "./tmp"
os.makedirs(TMP, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LOG = []


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def fetch(url, dst):
    if os.path.exists(dst):
        return dst
    for attempt in range(5):
        r = subprocess.run(["curl", "-sSL", "--retry", "5", "--connect-timeout", "30", "--speed-limit", "50000", "--speed-time", "60", "-o", dst + ".part", url])
        if r.returncode == 0:
            os.rename(dst + ".part", dst)
            return dst
        log("download retry", attempt, url)
        time.sleep(10)
    raise RuntimeError("download failed: " + url)


# ---------------- data ----------------
OSF_SUB = {1: "nb8wr", 2: "u43p5", 3: "fy4n6", 4: "py8jz", 5: "2cn7v",
           6: "bd83f", 7: "mw8hr", 8: "n9bzm", 9: "fv6jz", 10: "8fyu9"}
OSF_IMG_TRAIN, OSF_IMG_TEST, OSF_META = "3v527", "znu7b", "qkgtf"


def load_subject(s):
    """Return train (16540,17,100) averaged over 4 reps, test (200,17,100) averaged over 80 reps."""
    cache = f"{TMP}/sub{s:02d}_avg.npz"
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["tr"], d["te"], list(d["ch"])
    z = fetch(f"https://osf.io/download/{OSF_SUB[s]}/", f"{TMP}/sub-{s:02d}.zip")
    out = f"{TMP}/sub-{s:02d}"
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out)
    ftr = glob.glob(f"{out}/**/preprocessed_eeg_training.npy", recursive=True)[0]
    fte = glob.glob(f"{out}/**/preprocessed_eeg_test.npy", recursive=True)[0]
    dtr = np.load(ftr, allow_pickle=True).item()
    dte = np.load(fte, allow_pickle=True).item()
    tr = dtr["preprocessed_eeg_data"].mean(1).astype(np.float32)
    te = dte["preprocessed_eeg_data"].mean(1).astype(np.float32)
    ch = list(dtr["ch_names"])
    if s == SUBJECTS[0]:
        log("raw shapes", dtr["preprocessed_eeg_data"].shape, dte["preprocessed_eeg_data"].shape,
            "times", float(dtr["times"][0]), "->", float(dtr["times"][-1]))
    del dtr, dte
    shutil.rmtree(out); os.remove(z)
    np.savez(cache, tr=tr, te=te, ch=np.array(ch))
    return tr, te, ch


def zscore(x):
    """Per-subject, per-channel z-score (same thing we can do on dream EEG)."""
    m = x.mean(axis=(0, 2), keepdims=True)
    sd = x.std(axis=(0, 2), keepdims=True) + 1e-6
    return (x - m) / sd


# ---------------- CLIP targets ----------------
def clip_targets():
    cache = f"{WORK}/clip_targets.npz"
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["img_tr"], d["img_te"], d["txt_te"], list(d["names_te"])
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    meta = np.load(fetch(f"https://osf.io/download/{OSF_META}/", f"{TMP}/image_metadata.npy"),
                   allow_pickle=True).item()
    for key, oid in [("training_images", OSF_IMG_TRAIN), ("test_images", OSF_IMG_TEST)]:
        if not os.path.isdir(f"{TMP}/{key}"):
            with zipfile.ZipFile(fetch(f"https://osf.io/download/{oid}/", f"{TMP}/{key}.zip")) as zf:
                zf.extractall(TMP)
    model = CLIPModel.from_pretrained(CLIP_NAME, torch_dtype=torch.float16).to(DEV).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_NAME)

    def find(root, concept, fname):
        p = f"{TMP}/{root}/{concept}/{fname}"
        if os.path.exists(p):
            return p
        return glob.glob(f"{TMP}/**/{concept}/{fname}", recursive=True)[0]

    @torch.no_grad()
    def embed_images(paths):
        out = []
        for i in range(0, len(paths), 256):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + 256]]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(DEV, torch.float16)
            # version-proof: vision tower pooled output -> projection (same as get_image_features)
            feats = model.visual_projection(model.vision_model(pixel_values=px).pooler_output)
            out.append(F.normalize(feats.float(), dim=-1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def embed_texts(texts):
        tok = proc(text=texts, return_tensors="pt", padding=True).to(DEV)
        feats = model.text_projection(model.text_model(input_ids=tok["input_ids"],
                                                       attention_mask=tok["attention_mask"]).pooler_output)
        return F.normalize(feats.float(), dim=-1).cpu().numpy()

    tr_paths = [find("training_images", c, f) for c, f in zip(meta["train_img_concepts"], meta["train_img_files"])]
    te_paths = [find("test_images", c, f) for c, f in zip(meta["test_img_concepts"], meta["test_img_files"])]
    names_te = [c.split("_", 1)[1].replace("_", " ") for c in meta["test_img_concepts"]]
    log("embedding", len(tr_paths), "train and", len(te_paths), "test images with", CLIP_NAME)
    img_tr, img_te = embed_images(tr_paths), embed_images(te_paths)
    txt_te = embed_texts([f"a photo of a {n}" for n in names_te])
    np.savez(cache, img_tr=img_tr, img_te=img_te, txt_te=txt_te, names_te=np.array(names_te),
             train_concepts=np.array(meta["train_img_concepts"]))
    del model
    torch.cuda.empty_cache()
    return img_tr, img_te, txt_te, names_te


# ---------------- model ----------------
class EEGEncoder(nn.Module):
    """NICE-style temporal-spatial conv encoder (Song et al., ICLR 2024), sized for 17x100 input."""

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
    m = EEGEncoder(n_ch=Xtr.shape[1], n_t=Xtr.shape[2], emb=Ytr.shape[1]).to(DEV)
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
def evaluate(m, Xte, img_te, txt_te):
    z = m(torch.tensor(Xte, device=DEV)).cpu()
    res = {}
    for name, T in [("image", img_te), ("text", txt_te)]:
        sim = z @ torch.tensor(T).T                          # (200, 200)
        rank = (sim > sim.diag().unsqueeze(1)).sum(1)          # 0 = correct is best
        res[f"{name}_top1"] = float((rank < 1).float().mean() * 100)
        res[f"{name}_top5"] = float((rank < 5).float().mean() * 100)
    return res


def split_val(n_img, train_concepts):
    concepts = sorted(set(train_concepts))
    rng = np.random.RandomState(SEED)
    val_c = set(rng.choice(concepts, N_VAL_CONCEPTS, replace=False))
    is_val = np.array([c in val_c for c in train_concepts])
    return ~is_val, is_val


# ---------------- main ----------------
def main():
    t0 = time.time()
    log("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
    img_tr, img_te, txt_te, names_te = clip_targets()
    train_concepts = list(np.load(f"{WORK}/clip_targets.npz", allow_pickle=True)["train_concepts"])
    tr_mask, va_mask = split_val(len(img_tr), train_concepts)

    data, ch = {}, None
    for s in SUBJECTS:
        tr, te, ch = load_subject(s)
        data[s] = (zscore(tr), zscore(te))
        log(f"subject {s} loaded", tr.shape, te.shape)
    log("channels", ch)

    results = {"config": dict(epochs=EPOCHS, batch=BATCH, lr=LR, clip=CLIP_NAME, channels=ch,
                              chance_top1=0.5, chance_top5=2.5), "intra": {}, "loso": {}}

    if RUN_INTRA:
        for s in SUBJECTS:
            tr, te = data[s]
            m = train(tr[tr_mask], img_tr[tr_mask], tr[va_mask], img_tr[va_mask], f"intra s{s}")
            results["intra"][s] = evaluate(m, te, img_te, txt_te)
            log(f"intra s{s}", results["intra"][s])

    if RUN_LOSO:
        for s in SUBJECTS:
            others = [o for o in SUBJECTS if o != s]
            Xtr = np.concatenate([data[o][0][tr_mask] for o in others])
            Ytr = np.concatenate([img_tr[tr_mask]] * len(others))
            Xva = np.concatenate([data[o][0][va_mask] for o in others])
            Yva = np.concatenate([img_tr[va_mask]] * len(others))
            m = train(Xtr, Ytr, Xva, Yva, f"loso s{s}")
            results["loso"][s] = evaluate(m, data[s][1], img_te, txt_te)
            log(f"loso s{s}", results["loso"][s])

    for k in ["intra", "loso"]:
        if results[k]:
            keys = next(iter(results[k].values())).keys()
            results[k + "_mean"] = {kk: float(np.mean([v[kk] for v in results[k].values()])) for kk in keys}
            log(k, "MEAN", results[k + "_mean"])

    if RUN_ALL:
        Xtr = np.concatenate([data[s][0][tr_mask] for s in SUBJECTS])
        Ytr = np.concatenate([img_tr[tr_mask]] * len(SUBJECTS))
        Xva = np.concatenate([data[s][0][va_mask] for s in SUBJECTS])
        Yva = np.concatenate([img_tr[va_mask]] * len(SUBJECTS))
        m = train(Xtr, Ytr, Xva, Yva, "all")
        torch.save({"state_dict": m.state_dict(), "channels": ch, "sfreq": 100, "tmin": -0.2,
                    "n_t": 100, "clip": CLIP_NAME}, f"{WORK}/eeg_clip_all_subjects.pt")
        log("saved eeg_clip_all_subjects.pt")

    results["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(results, open(f"{WORK}/results_step2.json", "w"), indent=2)
    open(f"{WORK}/log_step2.txt", "w").write("\n".join(LOG))
    log("done in", results["minutes"], "min")


main()
