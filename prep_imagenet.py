# ImageNet-1k (ILSVRC-2012) -> fixed-resolution uint8 memmaps for fast GPU-side augmentation.
# Source: Hugging Face ILSVRC/imagenet-1k (gated: accept the terms on the dataset page and save a read token in
# ~/.cache/huggingface/token).  Parquet shards: columns image{bytes,path}, label (0..999, official synset order).
# Each image: shorter side resized to R, centre crop R x R.
# usage: python prep_imagenet.py OUT_DIR [R=144] [NPROC]
import os, sys, io, json, subprocess, time, urllib.request, numpy as np
from multiprocessing import Pool
OUT = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 144
NP = int(sys.argv[3]) if len(sys.argv) > 3 else max(os.cpu_count() - 2, 4)
REPO = "ILSVRC/imagenet-1k"; RAW = os.path.join(OUT, "raw"); os.makedirs(RAW, exist_ok=True)

def token():
    p = os.environ.get("HF_TOKEN_PATH", os.path.expanduser("~/.cache/huggingface/token"))
    return os.environ.get("HF_TOKEN") or open(p).read().strip()

def shards(split):
    req = urllib.request.Request(f"https://huggingface.co/api/datasets/{REPO}/tree/main/data", headers={"Authorization": f"Bearer {token()}"})
    return sorted(x["path"] for x in json.load(urllib.request.urlopen(req)) if os.path.basename(x["path"]).startswith(split + "-"))

def fetch(rel):
    dst = os.path.join(RAW, os.path.basename(rel))
    if os.path.exists(dst + ".ok"): return dst
    for attempt in range(20):   # resumable download
        r = subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "5", "-H", f"Authorization: Bearer {token()}", "-o", dst,
                            f"https://huggingface.co/datasets/{REPO}/resolve/main/{rel}"])
        if r.returncode == 0: open(dst + ".ok", "w").close(); return dst
        time.sleep(10)
    raise RuntimeError(f"download failed: {rel}")

def img(b):
    from PIL import Image
    im = Image.open(io.BytesIO(b)); im.draft("RGB", (R, R)); im = im.convert("RGB")
    w, h = im.size; s = R / min(w, h)
    im = im.resize((max(R, round(w * s)), max(R, round(h * s))), Image.BILINEAR)
    w, h = im.size; l, t = (w - R) // 2, (h - R) // 2
    return np.asarray(im.crop((l, t, l + R, t + R)), dtype=np.uint8)

def work(job):
    path, off, xf = job
    import pyarrow.parquet as pq
    X = np.load(xf, mmap_mode="r+"); tab = pq.read_table(path); ims = tab.column("image").to_pylist(); lab = tab.column("label").to_numpy()
    for i, d in enumerate(ims): X[off + i] = img(d["bytes"])
    X.flush(); return off, lab

def build(split, name):
    xf, yf = os.path.join(OUT, f"{name}_x_r{R}.npy"), os.path.join(OUT, f"{name}_y.npy")
    if os.path.exists(yf): print(name, "exists"); return
    files = shards(split)
    with Pool(8) as dl: paths = dl.map(fetch, files)          # parallel downloads
    import pyarrow.parquet as pq
    n = [pq.ParquetFile(p).metadata.num_rows for p in paths]; offs = np.concatenate([[0], np.cumsum(n)[:-1]]); N = int(sum(n))
    np.lib.format.open_memmap(xf, mode="w+", dtype=np.uint8, shape=(N, R, R, 3)).flush()
    Y = np.full(N, -1, np.int16); t0 = time.time()
    with Pool(NP) as pool:
        for k, (off, lab) in enumerate(pool.imap_unordered(work, [(p, int(o), xf) for p, o in zip(paths, offs)])):
            Y[off:off + len(lab)] = lab
            if k % 20 == 0: print(name, k, len(paths), f"{time.time() - t0:.0f}s", flush=True)
    assert (Y >= 0).all(); np.save(yf, Y); print(name, "done", N, flush=True)

if __name__ == "__main__":
    build("validation", "val")
    build("train", "train")
