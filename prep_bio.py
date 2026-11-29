# Downloads and converts biological sequence corpora to raw byte files used by lf_dl.py (--data protein / dna)
import gzip, os, sys, urllib.request
D = sys.argv[1]; os.makedirs(D, exist_ok=True)
SRC = {"protein": "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
       "dna": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr21.fa.gz"}
for name, url in SRC.items():
    out = f"{D}/{name}"
    if os.path.exists(out): print("exists", out); continue
    gz = f"{D}/{name}.fa.gz"
    if not os.path.exists(gz): urllib.request.urlretrieve(url, gz)
    with gzip.open(gz, "rt") as f:
        if name == "protein":   # one sequence per line, headers dropped
            seqs, cur = [], []
            for line in f:
                if line.startswith(">"):
                    if cur: seqs.append("".join(cur)); cur = []
                else: cur.append(line.strip())
            if cur: seqs.append("".join(cur))
            data = "\n".join(seqs) + "\n"
        else:                   # chr21, upper-cased, unknown bases (N) removed
            data = "".join(l.strip() for l in f if not l.startswith(">")).upper().replace("N", "")
    open(out, "w").write(data); print(name, len(data), "bytes")
