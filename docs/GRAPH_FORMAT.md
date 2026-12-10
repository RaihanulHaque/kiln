# A model format of kiln's own: plan

**Status (2026-12-10): steps 1 to 3 built on `feat/kgraph` and checked on Linux x86 (Ryzen 5
8500G); see §7 for what was run.** This doc looks at whether kiln should have its own binary
model format, like ONNX or TFLite's `.tflite`, for small models that are not LLMs. Its answer is:
kiln already has one, and the work worth doing is to make it general. Steps 4 to 6 are not built.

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
kgraph.version       = 1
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
| 4 | Second user: the Dual-Tap box head, exported to ONNX and run through kgraph instead of `locator.cpp` | boxes equal to the hand-written path; its latency not worse (measure on the A17) |
| 5 | Weight types: F16 for convolutions, as a converter option | difference from the F32 file written down per network; speed on the A17 |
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

- Are the ops the locator head needs (GroupNorm, Linear, and whatever its activation is) already
  in ggml? They need adding to kgraph. Read `locator.cpp` on `feat/locate-edge` before step 4.
- Does a voice-activity detector that runs well on a phone exist as plain convolutions? Silero
  VAD has an LSTM and an STFT, which kgraph would have to grow to cover. Check before choosing it.
- GPU: every OCR number is CPU-only (`OCR_PERFORMANCE.md` §9). kgraph builds plain ggml graphs, so
  Metal or Vulkan might work unchanged, but that is not known.

## 7. What was built and checked (2026-12-10, Linux x86, Ryzen 5 8500G)

Built on `feat/kgraph`:

- `src/graph/graph.{h,cpp}`: the engine, moved from `src/backends/ocr/ocr_graph.*`, namespace
  `kiln::graph`. It reads `kgraph.<net>.graph` and falls back to `ocria.<net>.graph`. It refuses a
  `kgraph.version` newer than its own (1), and an unknown op at load (`is_supported_op`).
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
