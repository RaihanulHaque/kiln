#!/usr/bin/env bash
# Score distilled vision encoders (experiments/locate/modal_distill_vision.py) like run_sweep.sh scored the teacher.
#   conda run -n ML modal volume get kiln-locate-distill students/ experiments/locate/students/
#   experiments/locate/run_students.sh 6 8 10
set -euo pipefail
cd "$(dirname "$0")/../.."
export KILN_LIB=${KILN_LIB:-build/host/libkiln.so}
PY=${PY:-python3}
M=models/embeddinggemma-2-UD-Q4_K_XL.gguf
H=models/locator-embeddinggemma-2-dualtap-v2-f16.gguf
T=models/mmproj-embeddinggemma-2-vision-Q8_0.gguf
mkdir -p experiments/locate/runs
for n in "$@"; do
    for q in q8_0 q4_0; do
        out=models/mmproj-embeddinggemma-2-vision-s$n-${q^^}.gguf
        [ -f "$out" ] || $PY -I scripts/prune_projector.py "$T" "$out" --student experiments/locate/students/s$n.pt --type $q
    done
    for tok in 280 140; do
        for q in q8_0 q4_0; do
            name=s$n-${q%_0}-$tok
            echo "== $name" >&2
            $PY -I experiments/locate/coco_score.py --model "$M" --head "$H" --tokens "$tok" \
                --mmproj models/mmproj-embeddinggemma-2-vision-s$n-${q^^}.gguf \
                --out experiments/locate/runs/$name.json 2>/dev/null | tail -1
        done
    done
done
