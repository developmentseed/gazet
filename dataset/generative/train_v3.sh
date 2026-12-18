# Training set v3, paid part: generate -> collect -> validate -> judge per chunk, DeepSeek only (publishable).
# Chunks: projected x/y columns beside lon/lat (v3cols), geometry in a projected CRS (v3proj), nested Overture (v3nested), hard questions on all training bundles (v3hard).
# Stops before a chunk when key usage passes BUDGET (total key usage, not spend in this run).
# Usage: setsid nohup bash train_v3.sh BUDGET > runs/v3/train.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
P=.venv/bin/python
BUDGET=${1:?usage: train_v3.sh BUDGET}
M=deepseek/deepseek-v4.1-flash
KEY=${OPENROUTER_API_KEY:-$(cat ~/.config/openrouter/key)}
mkdir -p runs/v3
usage() { curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $KEY" | $P -c "import json,sys; print(json.load(sys.stdin)['data']['usage'])"; }
# name:split:prompts:seed
for spec in cols0:v3cols:80:91 proj0:v3proj:80:92 nested0:v3nested:120:93 hard0:v3hard:120:94 cols1:v3cols:60:95 proj1:v3proj:60:96 hard1:v3hard:120:97; do
  IFS=: read -r c split n seed <<< "$spec"
  R=runs/v3/out_$(echo $M | sed 's|/|__|')__v3_$c
  [ -f $R.judged.jsonl ] && continue
  used=$(usage)
  echo "== chunk $c ($split, $n prompts)  $(date +%H:%M)  key usage \$$used"
  $P -c "import sys; sys.exit(0 if $used < $BUDGET else 1)" || { echo "budget reached, stopping"; break; }
  [ -d runs/v3/prompts_$c ] || $P -I harness.py prompts $n $seed runs/v3/prompts_$c $split
  for pass in 1 2; do $P -I or_generate.py $M --prompts "runs/v3/prompts_$c/*.txt" --tag v3_$c --root runs/v3 --workers 16 | tail -1; done
  $P -I collect.py $R runs/v3/prompts_$c | grep -E "pairs from|parse error"
  $P -I harness.py validate $R.jsonl | grep "executed"
  $P -I judge.py run minimax/minimax-m3 $R.validated.jsonl 16 | tail -2 && mv $R.validated.judged_minimax__minimax-m3.jsonl $R.judged.jsonl
done
echo "TRAIN_V3_DONE  key usage \$$(usage)"
