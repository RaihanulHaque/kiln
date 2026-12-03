# kiln_locate on COCO: projector type and image tokens

Run on 2026-12-03 on the Ryzen 5 8500G (Linux x86_64, CPU, 6 threads) with
`experiments/locate/run_sweep.sh`. Model: EmbeddingGemma 2 UD-Q4_K_XL; box head:
`locator-embeddinggemma-2-dualtap-v2-f16.gguf`; projectors made with `scripts/strip_projector.py`
(vision encoder only).

**The box head was trained on 24k COCO train2017 photos** (its card, ryuma007/kiln-locator-embeddinggemma-2-GGUF);
the 300 photos here are from val2017, so it never trained on them. Its card does not say which photos chose
its best epoch: if they were val2017, the absolute numbers may be slightly high; the comparisons between rows
(same photos, same head) hold either way.

## The sample

300 photos of COCO val2017 picked with a fixed seed (`coco_pick.py`): each has at least one object
covering 1% of the photo. 2356 labelled objects; 917 questions "find a <category>" for categories
present, plus one absent category per photo (300 questions) to count false alarms.

COCO photos are about 640 x 480, which the encoder takes as about 130 tokens whatever the limit.
A phone photo is far larger and always hits the limit, so each photo is enlarged to 2016 px on its
long side first (`enlarge()` in `coco_score.py`). The last row is the photos as they are: it lands
between the 140 and 70 rows, as its token count says, so enlarging does not bend the comparison.

## Results

| projector | tokens (median) | AP50 | top box right | P@0.25 | R@0.25 | false alarm | encoder | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0, 217 MB | 280 (264) | 49.8 | 67.6% | 77.0% | 35.4% | 0.3% | 2.48 s | 2.70 s |
| Q4_0, 144 MB | 280 (264) | 49.3 | 68.3% | 76.7% | 35.2% | 0.3% | 2.54 s | 2.76 s |
| Q8_0 | 140 (128) | 41.4 | 57.8% | 70.8% | 28.1% | 0.7% | 0.87 s | 1.00 s |
| Q5_0, 162 MB | 140 (128) | 40.6 | 57.6% | 71.4% | 28.4% | 0.7% | 1.02 s | 1.15 s |
| Q4_0 | 140 (128) | 41.3 | 57.1% | 70.2% | 27.6% | 1.0% | 1.02 s | 1.15 s |
| Q8_0 | 70 (63) | 29.1 | 43.0% | 63.2% | 18.8% | 0.3% | 0.36 s | 0.44 s |
| Q4_0 | 70 (63) | 29.4 | 43.4% | 62.6% | 18.9% | 0.7% | 0.40 s | 0.48 s |
| Q8_0, photos as they are | 280 (117) | 39.9 | 55.9% | 70.4% | 27.8% | 0.7% | 0.79 s | 0.89 s |

Times are medians per photo. What the columns mean (IoU = overlap area / union area of two boxes):

- **AP50**: COCO-style average precision with a box counted right at IoU >= 0.5, per category,
  averaged over the 79 categories that occur.
- **top box right**: for a category in the photo, its highest-scoring box hits one of its objects.
- **P@0.25 / R@0.25**: of the boxes an app sees at the default `min_score` (0.25), the share that
  are right; of all labelled objects, the share such a box finds. Recall is low partly because
  COCO labels small background objects the grid cannot see, and `max_boxes` was 10.
- **false alarm**: an absent category still gets a box at score >= 0.25.

## What it says

- **4-bit and 5-bit encoders lose nothing measurable.** At every token count Q4_0 is within
  0.5 AP50 of Q8_0, above it as often as below. The projector can be 144 MB (555 MB with audio).
- **They are not faster on this CPU** (5 to 17% slower for the encoder). On ARM it has to be
  measured; Q4_0 was 20% faster than Q4_K_M for chat on the Pixel 8 (`docs/QUANT.md`).
- **Tokens trade quality for speed, steeply.** 140 tokens: 2.7 times faster, AP50 down 8 points;
  70 tokens: 6 times faster, down 21. Quantization does not change this, so a faster encoder at
  280 tokens needs a smaller encoder (fewer layers, distilled), not fewer bits.
- **It rarely invents objects**: under 1% false alarms at every setting.

## Distilled vision encoders (6 and 8 layers)

Trained on 2026-12-03 with `modal_distill_vision.py` on one A100 each (5000 steps of 16 photos,
about 45 minutes and $1.60 each). Each student starts as evenly spaced teacher layers and learns
to give the teacher's output tokens; the patch embedding, position tables and connector stay the
teacher's. Pruning without that training is useless (12 layers: AP50 5.4 and 1.2 on 150 photos).
Token cosine with the teacher on 256 held-out val2017 photos: 0.67 (6 layers), 0.72 (8 layers).
Scored on the same 300 photos as above; encoder times on the Ryzen, one run after another.

| encoder | tokens | AP50 | top box right | P@0.25 | R@0.25 | false alarm | encoder | total | file |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| teacher, 16 layers, Q8_0 | 280 | 49.8 | 67.6% | 77.0% | 35.4% | 0.3% | 2.48 s | 2.70 s | 217 MB |
| **8 layers, Q8_0** | 280 | **46.8** | 62.3% | 75.4% | 33.7% | 1.3% | **1.16 s** | 1.36 s | 140 MB |
| 8 layers, Q4_0 | 280 | 46.1 | 62.6% | 74.5% | 33.0% | 1.3% | 1.24 s | 1.45 s | 104 MB |
| **8 layers, 10000 steps, Q8_0** | 280 | **47.3** | 63.9% | 75.7% | 34.3% | 1.3% | 1.18 s | 1.40 s | 140 MB |
| 8 layers, 10000 steps, Q4_0 | 280 | 47.0 | 64.1% | 75.9% | 34.0% | 1.7% | 1.27 s | 1.48 s | 104 MB |
| teacher, Q8_0 | 140 | 41.4 | 57.8% | 70.8% | 28.1% | 0.7% | 0.87 s | 1.00 s | 217 MB |
| **6 layers, Q8_0** | 280 | **41.8** | 59.1% | 72.5% | 30.5% | 0.7% | **0.88 s** | 1.08 s | 121 MB |
| 6 layers, Q4_0 | 280 | 39.9 | 58.1% | 72.4% | 30.7% | 0.7% | 0.93 s | 1.14 s | 94 MB |
| **8 layers, Q8_0** | 140 | **38.3** | 53.2% | 66.9% | 26.5% | 1.0% | **0.43 s** | 0.56 s | 140 MB |
| 8 layers, Q4_0 | 140 | 38.4 | 55.6% | 70.0% | 27.0% | 1.3% | 0.48 s | 0.60 s | 104 MB |
| **8 layers, 10000 steps, Q8_0** | 140 | **38.8** | 55.0% | 69.5% | 27.3% | 0.7% | 0.45 s | 0.58 s | 140 MB |
| 8 layers, 10000 steps, Q4_0 | 140 | 38.6 | 54.6% | 68.5% | 27.3% | 1.3% | 0.50 s | 0.64 s | 104 MB |
| 6 layers, Q8_0 | 140 | 33.2 | 48.1% | 66.4% | 23.7% | 1.0% | 0.33 s | 0.45 s | 121 MB |
| 6 layers, Q4_0 | 140 | 33.8 | 49.2% | 67.7% | 24.1% | 0.3% | 0.36 s | 0.49 s | 94 MB |
| teacher, Q8_0 | 70 | 29.1 | 43.0% | 63.2% | 18.8% | 0.3% | 0.36 s | 0.44 s | 217 MB |

What it says, by time budget for the encoder:

- **about 0.35 to 0.45 s**: the teacher at 70 tokens scores 29.1; the 6-layer student at 140 tokens
  33.2 in the same time, the 8-layer one 38.3 for 0.07 s more. Fewer layers at more tokens beat
  more layers at fewer tokens.
- **about 0.9 s**: the 6-layer student at 280 tokens (41.8) ties the teacher at 140 (41.4).
- **about 1.2 s**: the 8-layer student at 280 tokens scores 46.8, 3 points under the teacher's best
  in less than half its time (2.48 s); the teacher has no setting between 0.87 and 2.48 s here.
- Q4_0 students lose 0 to 2 points and are not faster on this CPU, as for the teacher.
- False alarms rise a little (0.3% to 1.3%), still rare.

The "10000 steps" rows are the 8-layer student trained 5000 steps more from where it stopped, at half
the learning rate (`--resume s8 --out-name s8b --lr 5e-5`; 43 minutes, about $1.50). Its held-out
cosine rose from 0.722 to 0.743 and was still rising slowly. On the photos: AP50 +0.5 at both token
counts, the top box right 1.6 to 1.8 points more often, its IoU 0.547 to 0.565. A small gain,
the same direction everywhere; another 5000 steps would likely give less again. A
10-layer student ran out of GPU memory at batch 16; the script now uses 12 for 10 layers or more.
Not measured: phones, and box accuracy with the head retrained for a student.

## Repeat

```bash
scripts/fetch_models.sh --media
python scripts/strip_projector.py models/mmproj-embeddinggemma-2-Q8_0.gguf models/mmproj-embeddinggemma-2-vision-Q8_0.gguf
python scripts/strip_projector.py models/mmproj-embeddinggemma-2-Q8_0.gguf models/mmproj-embeddinggemma-2-vision-Q4_0.gguf --type q4_0
python scripts/strip_projector.py models/mmproj-embeddinggemma-2-Q8_0.gguf models/mmproj-embeddinggemma-2-vision-Q5_0.gguf --type q5_0
# COCO 2017 annotations (252 MB) from images.cocodataset.org; then the 300 photos (49 MB):
unzip -j models/coco/annotations_trainval2017.zip annotations/instances_val2017.json -d models/coco
python experiments/locate/coco_pick.py models/coco/instances_val2017.json models/coco --n 300
experiments/locate/run_sweep.sh        # about 50 minutes on the Ryzen; raw boxes in experiments/locate/runs/
```

The projector files are on Hugging Face: [ryuma007/embeddinggemma-2-vision-distilled-GGUF](https://huggingface.co/ryuma007/embeddinggemma-2-vision-distilled-GGUF)
(16, 8 and 6 layers, Q8_0 and Q4_0; the 8-layer files are the 10000-step student).

Students: `conda run -n ML modal run experiments/locate/modal_distill_vision.py --layers 6,8`, then
`modal volume get kiln-locate-distill students/ experiments/locate/students/` and
`experiments/locate/run_students.sh 6 8`.

`coco_score.py --rescore experiments/locate/runs/<name>.json` recomputes the metrics from saved boxes.
