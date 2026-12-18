# Training set v3.1 (output-column choice, v31names split), paid part: generate -> collect -> validate -> judge per chunk, DeepSeek only (publishable).
# Chunks: projected x/y columns beside lon/lat (v3cols), geometry in a projected CRS (v3proj), nested Overture (v3nested), hard questions on all training bundles (v3hard).
# Stops before a chunk when key usage passes BUDGET (total key usage, not spend in this run).
# Usage: setsid nohup bash train_v31.sh BUDGET > runs/v31/train.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
P=.venv/bin/python
BUDGET=${1:?usage: train_v31.sh BUDGET}
M=deepseek/deepseek-v4.1-flash
KEY=${OPENROUTER_API_KEY:-$(cat ~/.config/openrouter/key)}
mkdir -p runs/v31
usage() { curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $KEY" | $P -c "import json,sys; print(json.load(sys.stdin)['data']['usage'])"; }
# name:split:prompts:seed
for spec in names0:v31names:100:101 names1:v31names:100:102; do
  IFS=: read -r c split n seed <<< "$spec"
  R=runs/v31/out_$(echo $M | sed 's|/|__|')__v31_$c
  [ -f $R.judged.jsonl ] && continue
  used=$(usage)
  echo "== chunk $c ($split, $n prompts)  $(date +%H:%M)  key usage \$$used"
  $P -c "import sys; sys.exit(0 if $used < $BUDGET else 1)" || { echo "budget reached, stopping"; break; }
  [ -d runs/v31/prompts_$c ] || $P -I harness.py prompts $n $seed runs/v31/prompts_$c $split
  for pass in 1 2; do $P -I or_generate.py $M --prompts "runs/v31/prompts_$c/*.txt" --tag v31_$c --root runs/v31 --workers 16 | tail -1; done
  $P -I collect.py $R runs/v31/prompts_$c | grep -E "pairs from|parse error"
  $P -I harness.py validate $R.jsonl | grep "executed"
  $P -I judge.py run minimax/minimax-m3 $R.validated.jsonl 16 | tail -2 && mv $R.validated.judged_minimax__minimax-m3.jsonl $R.judged.jsonl
done
echo "TRAIN_V31_DONE  key usage \$$(usage)"
