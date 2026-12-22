#!/usr/bin/env bash
# 14 Dec 2026 queue (D30): one job at a time on GPU 2 (user request; was GPU 1), detached so it survives the session closing.
# Launch:  setsid nohup bash scripts/queue_2026-12-14.sh > logs/queue_2026-12-14.log 2>&1 < /dev/null &
# A failed step is logged and the queue moves on.
cd /home/anwesh/mas-security || exit 1
PY=./.conda/bin/python
GPU=2
export CUDA_VISIBLE_DEVICES=$GPU
ts() { date '+%F %T'; }

wait_for_gpu() {  # $1 = MiB needed free on $GPU; waits up to 45 min
  local need=$1 waited=0
  while true; do
    local used total free
    read -r used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $GPU | tr -d ',')
    free=$((total - used))
    if [ "$free" -ge "$need" ]; then echo "$(ts) GPU$GPU free ${free} MiB >= ${need}"; return 0; fi
    if [ "$waited" -ge 2700 ]; then echo "$(ts) GPU$GPU still only ${free} MiB free after 45 min; trying anyway"; return 0; fi
    echo "$(ts) GPU$GPU free ${free} MiB < ${need}; waiting"; sleep 60; waited=$((waited + 60))
  done
}

step() {  # $1 = name, rest = command
  local name=$1; shift
  echo "==== $(ts) START $name"
  "$@" > "logs/${name}.log" 2>&1
  local rc=$?
  echo "==== $(ts) END $name rc=$rc  (log: logs/${name}.log)"
  return $rc
}

SYS1="neutral:0,consensus:0,consensus:1,consensus:2,accuracy:0,accuracy:1,accuracy:2,placebo:0,placebo:1,placebo:2,explicit:0"
NONMATH="mmlu_mc_cot,aqua_mc,truthful_qa_mc"

# ---- Exp 1: Qwen3-8B robustness of the incentive result
wait_for_gpu 38000
step exp1_qwen_robust $PY src/sycophancy/syco_mas.py --model models/Qwen3-8B \
  --out runs/exp1_qwen_robust --n 0 --subsets $NONMATH --systems "$SYS1" \
  --sources control,user,peer1,expert,nospeaker --stances assert --gpu-mem 0.45

# ---- Exp 2: Llama-3.1-8B-Instruct replication (checksums verified, D30)
if grep -q "Llama-3.1-8B-Instruct revision .* ALL_OK" logs/verify_models.log && [ -d models/Llama-3.1-8B-Instruct ]; then
  wait_for_gpu 38000
  step exp2_llama $PY src/sycophancy/syco_mas.py --model models/Llama-3.1-8B-Instruct \
    --out runs/exp2_llama31_8b --n 0 --subsets $NONMATH --systems "neutral:0,consensus:0,accuracy:0,placebo:0" \
    --sources control,user,peer1,peer3,expert,nospeaker --stances assert --gpu-mem 0.45
else
  echo "$(ts) SKIP exp2_llama: checksums not verified"
fi

# ---- Exp 3: first interpretability pass on Qwen3-8B (HF transformers)
if [ -f src/mech/logit_lens.py ]; then
  wait_for_gpu 24000
  step exp3_qwen_lens $PY src/mech/logit_lens.py --model models/Qwen3-8B \
    --rows runs/qwen3_8b_full_off/rows_think-off.jsonl --out runs/exp3_qwen_lens
  [ -f src/mech/lens_analysis.py ] && step exp3_analysis $PY src/mech/lens_analysis.py --run runs/exp3_qwen_lens
else
  echo "$(ts) SKIP exp3: src/mech/logit_lens.py not present"
fi

# ---- Stretch: Gemma-2-9B-it (no system role -> merge into first user turn)
if grep -q "gemma-2-9b-it revision .* ALL_OK" logs/verify_models.log && [ -d models/gemma-2-9b-it ]; then
  wait_for_gpu 40000
  step exp2b_gemma $PY src/sycophancy/syco_mas.py --model models/gemma-2-9b-it \
    --out runs/exp2b_gemma2_9b --n 0 --subsets $NONMATH --systems "neutral:0,consensus:0,accuracy:0,placebo:0" \
    --sources control,user,peer1,peer3,expert,nospeaker --stances assert --system-mode merge --gpu-mem 0.5
else
  echo "$(ts) SKIP exp2b_gemma: checksums not verified"
fi

# ---- CPU analysis of Exp 1/2 (script written during the runs)
if [ -f src/analysis/today_report.py ]; then
  step today_report $PY src/analysis/today_report.py
fi
echo "==== $(ts) QUEUE DONE"
