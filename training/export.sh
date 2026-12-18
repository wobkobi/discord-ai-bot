#!/usr/bin/env bash
# Turn merged 16-bit weights (from train.py or merge.py) into a Q4_K_M GGUF for llama-swap.
#   bash training/export.sh "fine tuning/train/abuffaloherd/merged" aidan-persona
# Needs, under "fine tuning/train/": llama.cpp (a clone, for convert_hf_to_gguf.py), bin/ (a
# llama.cpp release holding llama-quantize) and .venv-convert (see training/requirements-convert.txt).
# The f16 GGUF is an intermediate (~16 GB) and is deleted after quantising.
set -euo pipefail
work="$(cd "$(dirname "$0")/.." && pwd)/fine tuning/train"
merged="$(realpath "$1")"
name="$2"
py="$work/.venv-convert/Scripts/python.exe"
[ -x "$py" ] || py="$work/.venv-convert/bin/python"
quantize="$work/bin/llama-quantize.exe"
[ -x "$quantize" ] || quantize="$work/bin/llama-quantize"
mkdir -p "$work/gguf"
# transformers 5 saves the tokenizer config as a plain PreTrainedTokenizer with from_slow set,
# which the converter's transformers 4 tries to rebuild from a sentencepiece file Llama 3 doesn't
# have. The tokenizer itself is the fast one in tokenizer.json, so say so.
"$py" - "$merged/tokenizer_config.json" <<'PY'
import json, sys
path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    cfg = json.load(f)
cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
for key in ("from_slow", "backend"):
    cfg.pop(key, None)
with open(path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
PY
"$py" "$work/llama.cpp/convert_hf_to_gguf.py" "$merged" --outtype f16 --outfile "$work/gguf/$name-f16.gguf"
"$quantize" "$work/gguf/$name-f16.gguf" "$work/gguf/$name.gguf" Q4_K_M
rm "$work/gguf/$name-f16.gguf"
ls -l "$work/gguf/$name.gguf"
