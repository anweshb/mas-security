import hashlib, os, shutil, sys
from huggingface_hub import HfApi
pairs = [("meta-llama/Llama-3.1-8B-Instruct", "/home2/models/Llama-3.1-8B-Instruct", "models/Llama-3.1-8B-Instruct"),
         ("google/gemma-2-9b-it", "/home2/models/gemma-2-9b-it", "models/gemma-2-9b-it")]
for rid, src, dst in pairs:
    info = HfApi().model_info(rid, files_metadata=True)
    ref = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs and s.rfilename.endswith((".safetensors", "tokenizer.json", "tokenizer.model"))}
    ok = True
    for fn, sha in sorted(ref.items()):
        p = os.path.join(src, fn)
        if not os.path.exists(p):
            print(rid, fn, "MISSING", flush=True); ok = False; continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
        m = h.hexdigest() == sha; ok &= m
        print(rid, fn, "OK" if m else "MISMATCH", flush=True)
    print(rid, "revision", info.sha, "ALL_OK" if ok else "FAILED", flush=True)
    if ok:
        os.makedirs(dst, exist_ok=True)
        for fn in os.listdir(src):
            s = os.path.join(src, fn)
            if os.path.isfile(s) and not os.path.exists(os.path.join(dst, fn)):
                shutil.copy2(s, dst)
        print(rid, "COPIED", dst, flush=True)
