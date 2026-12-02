# Decisions with an embedding model: experiments

The measurements behind `kiln_decide` on an embedding model (`docs/DECISIONS.md`) and the
scripts to repeat them. `RESULTS.md` has every table. Data and outputs go to `build/decide/`
(git-ignored). The scripts call `build/host/libkiln.so` through ctypes (`kiln_py.py`; set
`KILN_LIB` for another path) and run in the conda env `ML` (numpy, pyarrow).

## Setup

```bash
cmake --preset host && cmake --build --preset host -j
scripts/fetch_models.sh --media                 # embeddinggemma-2 and its projector, d1-omni
mkdir -p build/decide/dl build/decide/res && cd build/decide/dl
H=https://huggingface.co/api/datasets
curl -fL -o ag.parquet   $H/fancyzhx/ag_news/parquet/default/test/0.parquet
curl -fL -o sst2.parquet $H/stanfordnlp/sst2/parquet/default/validation/0.parquet
curl -fL -o b77.parquet  $H/PolyAI/banking77/parquet/default/test/0.parquet
curl -fL -o yelp.parquet $H/Yelp/yelp_review_full/parquet/yelp_review_full/test/0.parquet
curl -fL -o pets.parquet $H/timm/oxford-iiit-pet/parquet/default/test/0.parquet      # 410 MB
curl -fsSL https://huggingface.co/datasets/PolyAI/banking77/raw/main/README.md | sed -n '/class_label/,/splits/p' \
  | grep -E "^\s+'?[0-9]+'?:" | sed -E "s/^\s+'?([0-9]+)'?: (.*)/\1 \2/" > ../b77_labels.txt
```

`embeddinggemma-2-Q8_0.gguf` is not in `fetch_models.sh` (the tests use the Q4 file). It comes from
the same repository as the Q4 file.

## Runs, from `experiments/decide`

| command | what it does |
|---|---|
| `python embed_run.py MODEL out_dir` | vectors of every state, option and example, three prompts |
| `python d1_run.py D1_MODEL out_dir` | the same questions through `kiln_decide` on d1-omni (`--limit N` caps every task in `--tasks`; Banking77 takes 1.8 s a question, so run it as `--tasks b77 --limit 300`) |
| `python score.py emb_dir [d1_dir]` | accuracy and calibration for every setting |
| `python image_run.py MODEL MMPROJ out.npz` / `python score_image.py out.npz` | the same for photos |
| `python check_c.py MODEL [MMPROJ]` | the C path (`kiln_decide`, `kiln_decide_media`), to compare with `score.py` |

`tasks.py` holds the questions and option descriptions. They were written before any run.
Change them and the numbers in `docs/DECISIONS.md` no longer apply.
