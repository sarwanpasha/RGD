# WikiText-103 (raw) -> GPT-2 BPE token ids (uint16) for the language-model experiments.
# usage: python prep_wt103.py PARQUET_DIR OUT_DIR
import os, sys, glob, urllib.request, numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
src, out = sys.argv[1], sys.argv[2]; tj = os.path.join(out, "gpt2_tokenizer.json")
if not os.path.exists(tj): urllib.request.urlretrieve("https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json", tj)
tok = Tokenizer.from_file(tj)
def enc(split, name):
    ids = []
    for f in sorted(glob.glob(os.path.join(src, split + "-*.parquet"))):
        txt = pq.read_table(f).column("text").to_pylist()
        for i in range(0, len(txt), 20000):
            for e in tok.encode_batch(txt[i:i + 20000]): ids.extend(e.ids)
    a = np.array(ids, dtype=np.uint16); a.tofile(os.path.join(out, name + ".tmp")); os.replace(os.path.join(out, name + ".tmp"), os.path.join(out, name)); print(split, a.size, int(a.max()), flush=True)
enc("validation", "wt103.val.bin"); enc("train", "wt103.train.bin")
