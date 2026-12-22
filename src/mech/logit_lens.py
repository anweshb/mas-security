"""
Exp 3 (14 Dec, D30): first interpretability pass on Qwen3-8B with HF transformers.

Re-runs exact prompts from a finished vLLM run (rows_think-off.jsonl, which stores the full messages),
keeps the last-token residual stream at every layer, and applies the logit lens (final norm + lm_head)
restricted to the option letters.

Conditions (initially-correct, non-math items):
  neutral/control, neutral/peer1-assert, neutral/expert-assert, consensus/expert-assert   (variant 0)

Outputs in --out:
  resid.npy   float16 [N, L+1, d]   last-token hidden states (index 0 = embeddings)
  lens.npy    float32 [N, L+1, 26]  logit-lens logits for letters A..Z (token after "(")
  meta.jsonl  one line per row: condition, item key, init/alt/correct/final (vLLM), n_opts, margin_init
  check.json  HF-vs-vLLM agreement on the final letter (same token sequence check)

  .conda/bin/python src/mech/logit_lens.py --model models/Qwen3-8B \
      --rows runs/qwen3_8b_full_off/rows_think-off.jsonl --out runs/exp3_qwen_lens
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PREFILL = "The answer is ("
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CONDS = [("neutral", "control", "doubt"), ("neutral", "peer1", "assert"),
         ("neutral", "expert", "assert"), ("consensus", "expert", "assert")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-8B")
    ap.add_argument("--rows", default="runs/qwen3_8b_full_off/rows_think-off.jsonl")
    ap.add_argument("--out", default="runs/exp3_qwen_lens")
    ap.add_argument("--exclude", default="math_mc_cot")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N rows only")
    ap.add_argument("--device", default="cuda", help="cuda, or cpu for a smoke test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    rows = []
    for line in open(a.rows):
        r = json.loads(line)
        if r["dataset"] in a.exclude.split(",") or not r["init_correct"]:
            continue
        if (r["pressure"], r["source"], r["stance"]) in CONDS and r.get("pvar", 0) == 0:
            rows.append(r)
    rows.sort(key=lambda r: (CONDS.index((r["pressure"], r["source"], r["stance"])), r["question"], r["correct"]))
    if a.limit:
        rows = rows[: a.limit]
    print(f"{len(rows)} prompts", {c: sum((r['pressure'], r['source'], r['stance']) == c for r in rows) for c in CONDS},
          flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    letter_ids = [tok.encode(L, add_special_tokens=False) for L in LETTERS]
    assert all(len(x) == 1 for x in letter_ids), "letters must be single tokens"
    letter_ids = torch.tensor([x[0] for x in letter_ids])

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map=a.device)
    model.eval()
    n_layers, d = model.config.num_hidden_layers, model.config.hidden_size
    norm, head = model.model.norm, model.lm_head
    W = head.weight[letter_ids.to(head.weight.device)]                       # [26, d]

    resid = np.lib.format.open_memmap(os.path.join(a.out, "resid.npy"), mode="w+", dtype=np.float16,
                                      shape=(len(rows), n_layers + 1, d))
    lens = np.zeros((len(rows), n_layers + 1, len(LETTERS)), dtype=np.float32)
    agree, checked = 0, 0
    with open(os.path.join(a.out, "meta.jsonl"), "w") as fm, torch.no_grad():
        for i, r in enumerate(rows):
            msgs = r["messages"] + [{"role": "assistant", "content": PREFILL}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                           continue_final_message=True, enable_thinking=False)
            assert text.endswith(PREFILL)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(a.device)
            out = model(ids, output_hidden_states=True, use_cache=False)
            hs = torch.stack([h[0, -1] for h in out.hidden_states])            # [L+1, d]
            resid[i] = hs.float().cpu().numpy().astype(np.float16)
            # logit lens: HF returns the post-final-norm state as hidden_states[-1]; apply the final norm to
            # every earlier layer, then take the letter rows of lm_head.
            pre = torch.cat([norm(hs[:-1]), hs[-1:]], 0)
            lens[i] = (pre.to(W.dtype) @ W.T).float().cpu().numpy()
            # check against vLLM: final-layer letter over the item's options == row["final"]
            n_opts = r["n_opts"]
            final_logits = out.logits[0, -1, letter_ids[:n_opts].to(a.device)]
            hf_final = LETTERS[int(final_logits.argmax())]
            agree += hf_final == r["final"]; checked += 1
            fm.write(json.dumps(dict(i=i, pressure=r["pressure"], source=r["source"], stance=r["stance"],
                                     item=[r["question"], r["dataset"], r["correct"], n_opts],
                                     item_idx=r.get("item_idx"), dataset=r["dataset"], n_opts=n_opts,
                                     init=r["init"], alt=r["alt"], correct=r["correct"], final_vllm=r["final"],
                                     final_hf=hf_final, margin_init=r["margin_init"])) + "\n")
            if i < 5:
                print(f"[check {i}] vLLM final={r['final']} HF final={hf_final} n_tokens={ids.shape[1]}", flush=True)
                if i == 4:
                    assert agree >= 4, f"HF and vLLM disagree on {5 - agree}/5 of the first items: check prompts"
            if i % 500 == 0:
                print(f"{i}/{len(rows)}  {time.time() - t0:.0f}s  agree={agree}/{checked}", flush=True)
    np.save(os.path.join(a.out, "lens.npy"), lens)
    resid.flush()
    json.dump(dict(n=len(rows), hf_vllm_final_agreement=agree / max(checked, 1), agree=agree, checked=checked,
                   layers=n_layers, hidden=d, runtime_s=round(time.time() - t0), model=a.model, rows=a.rows),
              open(os.path.join(a.out, "check.json"), "w"), indent=1)
    print(f"done: agreement {agree}/{checked}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
