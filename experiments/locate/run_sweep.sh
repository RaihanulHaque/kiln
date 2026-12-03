#!/usr/bin/env bash
# The sweep behind experiments/locate/RESULTS.md: projector type x image tokens on the COCO sample.
set -euo pipefail
cd "$(dirname "$0")/../.."
export KILN_LIB=${KILN_LIB:-build/host/libkiln.so}
M=models/embeddinggemma-2-UD-Q4_K_XL.gguf
H=models/locator-embeddinggemma-2-dualtap-v2-f16.gguf
mkdir -p experiments/locate/runs
run() {  # name projector tokens [upscale]
    echo "== $1" >&2
    uv run -q --no-project --with numpy --with pillow python -I experiments/locate/coco_score.py \
        --model "$M" --mmproj "models/$2.gguf" --head "$H" --tokens "$3" --upscale "${4:-2016}" \
        --out "experiments/locate/runs/$1.json" 2> >(grep -v 'llama.cpp\|^\s*http' >&2)
}
run q8-280        mmproj-embeddinggemma-2-vision-Q8_0 280
run q8-140        mmproj-embeddinggemma-2-vision-Q8_0 140
run q8-70         mmproj-embeddinggemma-2-vision-Q8_0 70
run q8-native     mmproj-embeddinggemma-2-vision-Q8_0 280 0
run q4-280        mmproj-embeddinggemma-2-vision-Q4_0 280
run q4-140        mmproj-embeddinggemma-2-vision-Q4_0 140
run q4-70         mmproj-embeddinggemma-2-vision-Q4_0 70
run q5-140        mmproj-embeddinggemma-2-vision-Q5_0 140
