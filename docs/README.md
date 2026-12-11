# kiln docs

- [GETTING_STARTED.md](GETTING_STARTED.md): using kiln in a Flutter app, from an empty project to a first chat and a first decision.
- [CONCEPTS.md](CONCEPTS.md): start here for how it works. Cores vs threads, pinning, the probe, heat, KV cache, reasoning and the thinking budget, decision models, embedding models, templates, in plain language.
- [CODEBASE.md](CODEBASE.md): file-by-file map and what happens inside one chat call.
- [ARCHITECTURE.md](ARCHITECTURE.md): layers, rules, threading model, roadmap.
- [RELEASE.md](RELEASE.md): checklist before tagging the core or publishing to pub.dev.
- [devices/](devices/README.md): what kiln found and measured on each phone it was run on (Galaxy S26 Ultra so far).
- [OCR_PERFORMANCE.md](OCR_PERFORMANCE.md): how the OCR model (OCRia-nano-1) runs on ggml and how it was made 3 to 5 times faster with unchanged outputs.
- [GRAPH_FORMAT.md](GRAPH_FORMAT.md): kgraph, kiln's own model format (GGUF plus a graph from ONNX). Why not a new container, the general converter and engine, and how they were checked against ONNX Runtime.
- [CPU.md](CPU.md): low-level notes on phone CPU inference: bandwidth, big.LITTLE, ISA, DVFS, the threading policy, and a desktop (x86, SMT) case study.
- [GLOSSARY.md](GLOSSARY.md): every term used in stats, CLI output and benchmarks.
- [bench/README.md](bench/README.md): resource-usage benchmarks, method, charts, raw data.
- [../CHANGELOG.md](../CHANGELOG.md): what changed in each version, and where it was verified.
- `img/`: screenshots of the Flutter example app.
