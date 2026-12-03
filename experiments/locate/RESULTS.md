# kiln_locate on COCO: projector type and image tokens

Run on 2026-12-03 on the Ryzen 5 8500G (Linux x86_64, CPU, 6 threads) with
`experiments/locate/run_sweep.sh`. Model: EmbeddingGemma 2 UD-Q4_K_XL; box head:
`locator-embeddinggemma-2-dualtap-v2-f16.gguf`; projectors made with `scripts/strip_projector.py`
(vision encoder only).

**Not known yet: whether the box head was trained on COCO.** If it saw val2017 photos, the absolute
numbers are too high. The comparisons between rows (same photos, same head) hold either way.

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

`coco_score.py --rescore experiments/locate/runs/<name>.json` recomputes the metrics from saved boxes.
