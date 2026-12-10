# A model format of kiln's own: plan

**Status (2026-12-10): steps 1 to 4 built on `feat/kgraph` and checked on Linux x86 (Ryzen 5
8500G); see §7 and §8 for what was run.** This doc looks at whether kiln should have its own binary
model format, like ONNX or TFLite's `.tflite`, for small models that are not LLMs. Its answer is:
kiln already has one, and the work worth doing is to make it general. Steps 5 and 6 are not built.

## 1. The short answer

kiln already has a model format of its own. It is **GGUF plus a graph stored inside the file**:

- `scripts/convert_ocria.py` reads ONNX files and writes one GGUF file. The weights are GGUF
  tensors. Each network's list of operations (its *graph*) is stored as JSON under a metadata key
  (`ocria.<net>.graph`).
- `src/backends/ocr/ocr_graph.cpp` (now `src/graph/graph.cpp`) reads that JSON and builds the same computation out of ggml
  calls.

That is exactly the shape of a custom format: a container, a weight blob, a graph and an
engine. A new container would add nothing, for three reasons:

| what an edge format needs | does GGUF already do it? |
|---|---|
| load without copying (the file is mapped into memory and the weights are used in place: *mmap*) | yes, ggml maps GGUF files |
| aligned weights (each tensor starts at an address the CPU reads fast) | yes, 32 bytes by default (`general.alignment`) |
| typed metadata (numbers, strings, arrays) | yes |
| 4-, 5-, 6- and 8-bit weights with kernels for Arm and x86 | yes, every ggml quant type |
| one file for many networks | yes, OCRia-nano is six networks in one 16 MB file |

`docs/OCR_PERFORMANCE.md` §8 learned the same thing from the OCR port: *"The format does not
decide the speed; the engine does."* `docs/QUANT.md` found the same for weights: a new quant
format at the same bits per weight cannot beat Q4_0 on the Pixel 8.

**So the speed comes from the engine, not from a new container.** The problem is that kiln's
engine only works for one model.

## 2. What is missing: every small model is a one-off

Today each model that is not an LLM gets its own converter *and* its own engine:

| model | converter | engine |
|---|---|---|
| OCRia-nano (OCR) | `convert_ocria.py`: hard-codes the six network names and charsets | `kiln::ocr::Graph`: general ops, but lives inside the OCR backend and only loads `ocria` files |
| Dual-Tap box head (`kiln_locate`, on `feat/locate-edge`, not in `main`) | `convert_locator.py`: a fixed list of PyTorch weight names | hand-written ggml calls in `locator.cpp` |

A third small model (a voice-activity detector for the voice loop, a face or object detector, a
classifier) would mean a third converter and a third engine. **That repeated cost is what a
general format removes.**

Example: suppose you want to add a small image classifier, say a MobileNet exported to ONNX.
Today you would copy `convert_ocria.py`, change the names, add a backend, and wire a new graph
builder. With the plan below you run one converter on the `.onnx` file and call one loader.
The OCR work (the fused convolution, channels-first layout, reused memory) applies for free.

## 3. The proposal: `kgraph`, a graph section inside GGUF

Keep GGUF as the container. Define one set of metadata keys, called **kgraph** here, that any
file can carry. Turn `kiln::ocr::Graph` into a general `kiln::graph::Graph` that reads it.

### 3.1 What goes in the file

```
GGUF header                      (unchanged)
general.architecture = "ocria"   (or any model's own name; the backend that owns it decides)
kgraph.version       = 1, or 2 when some weights are F16
kgraph.nets          = ["det", "router", ...]          one file can hold several networks
kgraph.<net>.graph   = JSON: inputs, outputs, nodes    (today's format, plus the fields below)
<model-specific keys>  e.g. ocria.rec_latin.charset    (kept where they are)
tensors              = weights, named "<net>.<n>"      F32, F16 or a ggml quant type
```

The graph JSON gains three things it lacks today:

1. **Typed inputs and outputs**: a name, a data type and a shape where a dimension may be a name
   (`["N", 3, "H", "W"]`). Today the engine knows the input only by convention.
2. **An op-set version.** Each op name (`Conv`, `Relu`, `FakeQuant`, ...) is part of kgraph
   version 1. A file that uses an op the engine does not know fails at load with a message that
   names the op. It does not crash in the middle of a run.
3. **Work done at conversion, not at load.** Today the engine works out at load which
   convolutions to fuse with their bias, ReLU and FakeQuant (the *epilogue*), and rearranges the
   depthwise kernels channels-first. The converter can do both and write the result into the
   file, so loading is only mapping the file. *Do this only if loading is measured to be slow.*
   The OCR model is 16 MB, and the cost of loading has not been measured on its own.

**JSON stays.** It is parsed once per load, and the OCR graphs are small. A binary graph
(FlatBuffers, say) would help only if a profile shows JSON parsing in the load time. JSON is
also easy to read when you are debugging.

### 3.2 What does not change

- **LLMs, Whisper and Parakeet stay on llama.cpp and whisper.cpp.** Their engines are years of
  tuned work. kgraph is for small networks those engines do not cover.
- **Memory planning stays in ggml.** `ggml_gallocr` already reuses one block of memory for the
  activations, and `Graph` already keeps it between runs (`galloc_`).
- **Weights stay F32 by default.** That keeps outputs equal to ONNX Runtime. F16 or Q8_0 is an
  option per file, and every use must be measured against the reference before it ships (the
  OCR FakeQuant story in `CLAUDE.md` shows how a small rounding change moves outputs).

### 3.3 The converter: start from ONNX

```
PyTorch model ──torch.onnx.export──► .onnx ──onnxsim──► kgraph_convert.py ──► .gguf
                                                              │
                                        rewrites: QDQ → FakeQuant, Conv1d → 2-D, constants folded
```

- **Input is ONNX, not PyTorch directly.** Exporting is PyTorch's job (`torch.onnx.export`), and
  ONNX Runtime gives a ready reference to compare against. A `torch.export` input can be added
  later, feeding the same internal graph, if a model refuses to export.
- **The rewrites already exist** in `convert_ocria.py`: weight dequantization, the
  QuantizeLinear / DequantizeLinear pair becoming `FakeQuant`, and cutting a graph before a
  tail kiln does itself (the CTC decode). They move into the general converter. The OCR-specific
  parts (network names, charsets, detector thresholds) stay in a thin `convert_ocria.py` that
  calls it.
- **Unknown ops stop the conversion** with the op name, as today (`SUPPORTED`).

### 3.4 The reference check, for every model

`scripts/kgraph_check.py <model.onnx> <model.gguf>` runs the same random input through ONNX
Runtime and through kiln (a small `kiln-cli` mode that runs one network and writes its outputs).
It then prints the largest difference per output. The bar is the one the OCR port used: **within
1e-6 for F32 weights**. For F16 or quantized weights the bar is set per model and written down.

## 4. Steps

Each step is one PR, and each keeps every existing test passing.

| step | what | done when |
|---|---|---|
| 1 (done) | Move `ocr_graph.{h,cpp}` to `src/graph/` (namespace `kiln::graph`); the OCR backend uses it. No behaviour change. | `kiln-tests models` gives the same count; OCR page times unchanged (second of two calls, quiet machine) |
| 2 (done) | `kgraph_convert.py` + `kgraph_check.py`, run in the `ML` conda env | OCRia-nano's six networks converted by the general script match ONNX Runtime within 1e-6 |
| 3 (done) | `kgraph.*` keys read by the engine; old `ocria.*` files still load | an old and a new OCR file give identical results in the tests |
| 4 (done) | Second user: the Dual-Tap box head, exported to ONNX and run through kgraph instead of `locator.cpp` | boxes equal to the hand-written path; its latency not worse (measure on the A17) |
| 5 (done on Linux x86) | Weight types: F16 for convolutions, as a converter option (§9) | difference from the F32 file written down per network; speed on the A17 (not run yet) |
| 6 | A third model chosen by need (a voice-activity detector for the voice loop is the obvious one). Check its ONNX op list against kgraph first. | its own reference check |

**Not in this plan: a public `kiln_graph_run` in `kiln.h`.** Each model keeps its own API
(`kiln_ocr`, `kiln_locate`). A general "run this graph" call would be an ABI change, so it waits
until an app needs it.

## 5. Before step 2

The scripts run in the `ML` conda env. It got onnx 1.23.2, onnxruntime 1.30.0 and onnxsim on
2026-12-10 (numpy 2.5.3 was already there):

```bash
conda run -n ML pip install onnx onnxruntime onnxsim
```

`convert_ocria.py` also imports `gguf` from `third_party/llama.cpp/gguf-py`, so the submodule
must be checked out.

## 6. Open questions

- Shape arithmetic. PyTorch exports often compute a shape at run time (`Shape`, `Gather`,
  `Concat` feeding `Expand` or `Reshape`). kgraph has none of that: the locator head avoids it by a
  rewrite (§8), but the next model may not allow one. Adding it means evaluating integer
  shape ops while the graph is built, which ggml does not do.
- Does a voice-activity detector that runs well on a phone exist as plain convolutions? Silero
  VAD has an LSTM and an STFT, which kgraph would have to grow to cover. Check before choosing it.
- GPU: every OCR number is CPU-only (`OCR_PERFORMANCE.md` §9). kgraph builds plain ggml graphs, so
  Metal or Vulkan might work unchanged, but that is not known.

## 7. What was built and checked (2026-12-10, Linux x86, Ryzen 5 8500G)

Built on `feat/kgraph`:

- `src/graph/graph.{h,cpp}`: the engine, moved from `src/backends/ocr/ocr_graph.*`, namespace
  `kiln::graph`. It reads `kgraph.<net>.graph` and falls back to `ocria.<net>.graph`. It refuses a
  `kgraph.version` newer than its own (1 then, 2 since step 5), and an unknown op at load (`is_supported_op`).
- `scripts/kgraph_convert.py`: the general ONNX converter (`--arch`, `--net name=file.onnx`,
  `--output name=tensor`). It writes typed inputs, and outputs that name the ONNX tensor they
  equal. `scripts/convert_ocria.py` is now a thin wrapper that adds OCRia's own metadata.
- `tools/kgraph-run`: runs one network on an input file. `scripts/kgraph_check.py`: compares
  it with ONNX Runtime.

Checks, all in the `ML` env:

| check | result |
|---|---|
| new `convert_ocria.py` vs the old file (`models/ocria-nano-1.gguf`) | the 6 graphs' nodes, inputs and outputs identical; all 342 tensors identical in type, shape and bytes; charsets and thresholds identical |
| kiln on the old file vs the new file, same input, all 6 networks | bit-identical outputs |
| `kgraph_check.py`, detector (160 x 160 and 2 x 544 x 1408) | max diff 1.1e-7 (values up to 0.043) |
| router (3 x 32 x 512) | max diff 8.2e-7 (values up to 3.4) |
| CJK / RTL / world recognizers (2 x 32 x 200) | max diff 8.6e-6 / 1.3e-5 / 2.2e-5 (values up to 13 / 19 / 23) |
| Latin recognizer (8-bit, 1 x 32 x 64, 4 x 32 x 320, 8 x 32 x 640) | top class identical at every position; 0%, 17.9% and 11.9% of values moved by whole 8-bit steps (0.333), up to 6.3 |
| `kiln-tests` with the old file, and with the new file (`KILN_TEST_MEDIA=tests/media`) | 656 passed, 0 failed, both; `main` gives 656 too |
| `kiln-cli --ocr`, calls 2 to 6, alternating `main` and branch builds twice | English page 60 to 90 ms on both, Bengali page 30 to 47 ms on both: no difference beyond noise (the machine was not checked to be quiet) |

**About the Latin recognizer.** ONNX Runtime has to run with its graph optimizer off
(`kgraph_check.py` does this). With the optimizer on, it turns the 8-bit quantize / dequantize
pairs into integer kernels that round differently. Even with it off, random input moves some
values by whole 8-bit steps. kiln and ONNX Runtime add a convolution's products in a different
order, so a value a hair from a rounding boundary lands on the other side, and later layers carry
the step on. Every other network stays within 1e-6 of its value's size, or about that. The
recognizer's answer (the top class at each position, which is what gets decoded into letters)
was the same everywhere. `OCR_PERFORMANCE.md` reports 1e-6 for every graph, but that was on real
OCR inputs, and this check used random pixels: not the same test. The engine code is unchanged
from `main`, so this is how kiln already behaved, not something this branch introduced.

Not run: a phone, macOS, the GPU. The second user (step 4) is next: the locator head is on
`feat/locate-edge`, not on `main`.

## 8. Step 4: the Dual-Tap box head on kgraph (2026-12-10, Linux x86, Ryzen 5 8500G)

`feat/locate-edge` was merged into `feat/kgraph` for this. There is no PyTorch class or
checkpoint for the head in the repo, so `scripts/locator_to_kgraph.py` rebuilds it in PyTorch
from what `locator.cpp` computes, fills it with the weights of the version-2 GGUF, exports ONNX
(opset 21, PyTorch's dynamo exporter, which needs `onnxscript`) and converts it. The result is a
version-3 head: `locator.version = 3`, the network as `kgraph.head.graph`. `LocatorHead` runs a
version-3 file through `kiln::graph` and a version-2 file through its hand-written graph. The
preparation of the inputs and the decoding of the boxes are shared.

The engine needed, and now has: two inputs, dilated convolutions (the im2col path), `Gelu`,
`GroupNormalization` (one pass on the channels-first layout, statistics summed in double),
`Unsqueeze` (N, C) -> (N, C, 1, 1), and a `ReduceMean` over H and W. The converter now keeps
small integer initializers (an axes list) as constants.

**One rewrite.** `locator.cpp` repeats the image's 64 channels once per query and convolves
`[image, query maps]`. The ONNX version splits the stem kernel instead: the image part runs once,
the query part per query, and the results add, since the image's result broadcasts over the
queries. That's the same sum in another order. It was needed because the repeat exports as
`Expand` with a shape computed at run time, which kgraph can't do (§6).

| check | result |
|---|---|
| `kgraph_check.py` against ONNX Runtime, 1 query on 16 x 16 and 5 queries on 24 x 18 | max diff 2.6e-6 (values up to 7) |
| `kiln-tests`, new section: v3 against v2 head, two models, every patch's box (3 queries x 81 patches = 243 boxes) on `red_circle.png` and `invoice.png` | largest difference 0.00043 in a box edge (0..1), 0.00007 in a score; same top query. v2 convolves with F16 kernels on F16 copies of the activations, v3 in F32 |
| `kiln-cli --locate` with each head, 6 images, 45 boxes at min score 0.05 | the same boxes and scores; one edge differs by a pixel after rounding |
| `kiln-tests models` (with `KILN_TEST_MEDIA=tests/media`) | 703 passed, 0 failed |
| head time, `kiln-cli --locate`, calls 2 to 8 (or 2 to 6), v2 and v3 alternated twice | 9 x 9 grid: v2 5.7 to 11 ms, v3 4.1 to 4.9 ms. 27 x 10 grid (270 tokens): v2 16.7 to 23.2 ms, v3 12.4 to 13.7 ms |

Why v3 is faster has not been profiled. A likely reason is that `ggml_conv_2d` with an F16
kernel copies every activation into F16 first, while kgraph's im2col and matrix multiply stay in
F32, and its GroupNorm is one pass. That's a guess.

**The cost was file size.** The v3 file was 5.5 MB in F32, the v2 file 2.7 MB in F16. Step 5 (§9)
brought it back to 2.8 MB: `locator_to_kgraph.py` now writes F16 by default.

Not run: a phone (where memory bandwidth, not arithmetic, may decide), macOS, the GPU. Not done:
retiring the version-2 path. Files made before this are version 2, and a published head
should be republished as version 3 before the hand-written graph is removed.

## 9. Step 5: F16 weights (2026-12-10, Linux x86, Ryzen 5 8500G)

`kgraph_convert.py --f16` (and `locator_to_kgraph.py` by default) stores in F16 the weights that
ggml multiplies as matrices: the weight of a `Gemm`, and of a convolution with one group and more
than one input channel. Everything else stays F32: biases, GroupNorm scales, depthwise and
one-channel kernels, which the engine reads as floats. A file with any F16 weight says
`kgraph.version = 2`, so a kiln built before this refuses it instead of reading half-floats as
floats. The engine (`kVersion = 2`) also copies into F32, at load, any F16 weight it finds in a
place that is read as floats, so a file from another converter still works.

| check | result |
|---|---|
| locator head file size | v2 (hand-written, F16) 2.77 MB; v3 F32 5.54 MB; v3 F16 **2.78 MB**. 1,377,920 of the 1,381,829 weights are F16 |
| `kgraph_check.py` against ONNX Runtime, 3 queries on 9 x 9 and 5 queries on 27 x 10 | F32 file: 2.4e-6 and 7.3e-6; F16 file: 2.4e-6 and 7.3e-6 (values up to 6.7). The weights came from the F16 v2 file, so F16 loses nothing |
| a test file with every weight F16, biases and norm scales too | loads (the engine converts those to F32) and stays within 3.1e-3 of ONNX Runtime, the cost of rounding the biases to F16 |
| `kgraph-run`, 6 threads, median of 40 runs, two runs each | 9 x 9, 3 queries: 3.72 ms F32, 3.70 ms F16. 27 x 10, 5 queries: 18.3 to 18.5 ms F32, 18.2 to 18.6 ms F16 |
| `kiln-cli --locate`, invoice.png, 3 queries, calls 2 to 6, the three files alternated twice | v2 5.5 to 6.4 ms; v3 F32 4.1 to 5.3 ms; v3 F16 4.1 to 5.1 ms |
| `kiln-tests models` with the F16 file as `models/locator-embeddinggemma-2-dualtap-v3.gguf` | 703 passed, 0 failed |

On this desktop F16 changes size, not speed: the head is small enough that arithmetic, not
reading weights, decides. On a phone, where memory bandwidth is the limit for larger networks,
that may differ; it has not been run. The OCR file stays F32 (version 1): its Latin recognizer
rounds activations to 8 bits, and F16 would have to be checked against that first.

`kiln_locator_info.head_bytes` used to count every byte twice (the loader's context also holds
one tensor with all the weight bytes); it now sums the file's own tensor sizes, 2.64 MiB for both
F16 files.
