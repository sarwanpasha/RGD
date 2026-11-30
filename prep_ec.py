# Enzyme Commission (EC) top-level class prediction from sequence (UniProtKB/Swiss-Prot reviewed enzymes)
#   label = first EC digit (1 oxidoreductases ... 7 translocases); proteins whose EC numbers disagree at the top level are dropped
import gzip, io, os, sys, urllib.request, collections, numpy as np
D = sys.argv[1]; rng = np.random.default_rng(0); L = 512; out = f"{D}/protein_ec.npz"
if not os.path.exists(out):
    tsv = f"{D}/sprot_ec.tsv.gz"
    if not os.path.exists(tsv):
        url = ("https://rest.uniprot.org/uniprotkb/stream?compressed=true&fields=accession%2Cec%2Csequence"
               "&format=tsv&query=%28reviewed%3Atrue%29%20AND%20%28ec%3A*%29")
        urllib.request.urlretrieve(url, tsv)
    by = collections.defaultdict(list)
    with gzip.open(tsv, "rt") as f:
        next(f)
        for line in f:
            acc, ec, seq = line.rstrip("\n").split("\t")
            tops = {e.strip().split(".")[0] for e in ec.split(";") if e.strip()}
            if len(tops) == 1:
                c = int(tops.pop())
                if 1 <= c <= 7: by[c].append(seq)
    X, y = [], []
    for c in sorted(by):
        s = by[c]; idx = rng.permutation(len(s))[:3000]; X += [s[i] for i in idx]; y += [c - 1] * len(idx)
    Xa = np.zeros((len(X), L), np.uint8)
    for i, s in enumerate(X):
        b = np.frombuffer(s[:L].encode(), np.uint8); Xa[i, :len(b)] = b
    y = np.array(y, np.int16); p = rng.permutation(len(y)); Xa, y = Xa[p], y[p]; n = int(0.85 * len(y))
    np.savez(out, Xtr=Xa[:n], ytr=y[:n], Xte=Xa[n:], yte=y[n:])
    print("protein_ec", Xa.shape, {c: len(v) for c, v in sorted(by.items())}, collections.Counter(y.tolist()))
