# Builds labelled biological sequence-classification sets used by delayed_dl.py --task cls
#   protein_species: species of origin of UniProtKB/Swiss-Prot proteins (10 most frequent species, balanced)
#   dna_promoter:    promoter (TSS +/- 200 bp) vs. distal windows on human chr21 (hg38), spatial train/test split
import gzip, os, sys, re, urllib.request, collections, numpy as np
D = sys.argv[1]; rng = np.random.default_rng(0); L = 512
def enc(seqs, L):
    X = np.zeros((len(seqs), L), np.uint8)
    for i, s in enumerate(seqs):
        b = np.frombuffer(s[:L].encode(), np.uint8); X[i, :len(b)] = b
    return X
# ---- protein species ----
out = f"{D}/protein_species.npz"
if not os.path.exists(out):
    seqs, sp, cur, cur_sp = [], [], [], None
    with gzip.open(f"{D}/protein.fa.gz", "rt") as f:
        for line in f:
            if line.startswith(">"):
                if cur: seqs.append("".join(cur)); sp.append(cur_sp)
                m = re.search(r" OS=(.*?) OX=", line); cur_sp = m.group(1) if m else "?"; cur = []
            else: cur.append(line.strip())
        if cur: seqs.append("".join(cur)); sp.append(cur_sp)
    top = [s for s, _ in collections.Counter(sp).most_common(10)]
    X, y = [], []
    for c, name in enumerate(top):
        idx = [i for i, s in enumerate(sp) if s == name]; rng.shuffle(idx); idx = idx[:2500]
        X += [seqs[i] for i in idx]; y += [c] * len(idx)
    X = enc(X, L); y = np.array(y, np.int16); p = rng.permutation(len(y)); X, y = X[p], y[p]; n = int(0.85 * len(y))
    np.savez(out, Xtr=X[:n], ytr=y[:n], Xte=X[n:], yte=y[n:], classes=np.array(top))
    print("protein_species", X.shape, collections.Counter(y.tolist()), top)
# ---- DNA promoter ----
out = f"{D}/dna_promoter.npz"
if not os.path.exists(out):
    rg = f"{D}/refGene.txt.gz"
    if not os.path.exists(rg): urllib.request.urlretrieve("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz", rg)
    tss = set()
    with gzip.open(rg, "rt") as f:
        for line in f:
            c = line.split("\t")
            if c[2] != "chr21": continue
            tss.add(int(c[4]) if c[3] == "+" else int(c[5]))
    tss = np.array(sorted(tss))
    with gzip.open(f"{D}/dna.fa.gz", "rt") as f: chrom = "".join(l.strip() for l in f if not l.startswith(">")).upper()
    def ok(a): return 0 <= a and a + L <= len(chrom) and "N" not in chrom[a:a + L]
    pos = []
    for t in tss:
        for _ in range(8):
            a = int(t + rng.integers(-200, 201) - L // 2)
            if ok(a): pos.append(a)
    neg = []
    while len(neg) < len(pos):
        a = int(rng.integers(0, len(chrom) - L))
        if ok(a) and np.min(np.abs(tss - (a + L // 2))) > 10000: neg.append(a)
    starts = np.array(pos + neg); y = np.array([1] * len(pos) + [0] * len(neg), np.int16)
    cut = np.quantile(starts, 0.8); tr = starts < cut      # spatial split: last 20% of the chromosome is held out
    X = enc([chrom[a:a + L] for a in starts], L)
    def bal(Xs, ys, r=np.random.default_rng(1)):   # class-balance each split (the held-out region is gene-dense)
        i1, i0 = np.where(ys == 1)[0], np.where(ys == 0)[0]; n = min(len(i1), len(i0))
        idx = np.r_[r.choice(i1, n, replace=False), r.choice(i0, n, replace=False)]; r.shuffle(idx); return Xs[idx], ys[idx]
    Xa, ya = bal(X[tr], y[tr]); Xb, yb = bal(X[~tr], y[~tr])
    np.savez(out, Xtr=Xa, ytr=ya, Xte=Xb, yte=yb)
    print("dna_promoter", X.shape, "train", tr.sum(), "test", (~tr).sum(), "pos frac test", y[~tr].mean(), "unique TSS", len(tss))
