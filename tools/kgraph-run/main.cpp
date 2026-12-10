// kgraph-run: runs one network of a kgraph GGUF on one input and writes its outputs, so
// scripts/kgraph_check.py can compare them with ONNX Runtime. A developer tool, not part of libkiln:
// it compiles src/graph/graph.cpp in directly.
//
//   kgraph-run model.gguf <net> in.bin out.bin [-t threads] [-r repeats]
//
// in.bin and out.bin: uint32 count, then per tensor: uint32 rank, int64 dims[rank], float32 data
// (ONNX order, last axis fastest). in.bin holds the inputs in the order the graph lists them.
// With -r n the network runs n times and the time of each run after the first goes to stderr.
#include "../../src/graph/graph.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static bool read_inputs(const char* path, std::vector<std::vector<int64_t>>& shapes, std::vector<std::vector<float>>& data) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    uint32_t count = 0;
    bool ok = fread(&count, 4, 1, f) == 1 && count > 0 && count <= 64;
    for (uint32_t k = 0; ok && k < count; ++k) {
        uint32_t rank = 0;
        ok = fread(&rank, 4, 1, f) == 1 && rank > 0 && rank <= 8;
        std::vector<int64_t> shape(rank);
        if (ok) ok = fread(shape.data(), 8, rank, f) == rank;
        size_t n = 1;
        if (ok) for (int64_t d : shape) n *= (size_t)d;
        std::vector<float> v(n);
        if (ok) ok = fread(v.data(), 4, n, f) == n;
        shapes.push_back(std::move(shape));
        data.push_back(std::move(v));
    }
    fclose(f);
    return ok;
}

static bool write_outputs(const char* path, const std::vector<kiln::graph::Tensor>& outs) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    uint32_t count = (uint32_t)outs.size();
    bool ok = fwrite(&count, 4, 1, f) == 1;
    for (const auto& t : outs) {
        uint32_t rank = (uint32_t)t.shape.size();
        ok = ok && fwrite(&rank, 4, 1, f) == 1 && fwrite(t.shape.data(), 8, rank, f) == rank &&
             fwrite(t.data.data(), 4, t.data.size(), f) == t.data.size();
    }
    return fclose(f) == 0 && ok;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: kgraph-run model.gguf <net> in.bin out.bin [-t threads] [-r repeats]\n");
        return 2;
    }
    int threads = 4, repeats = 1;
    for (int i = 5; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-t")) threads = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-r")) repeats = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    ggml_context* w = nullptr;
    gguf_init_params gp = {false, &w};
    gguf_context* g = gguf_init_from_file(argv[1], gp);
    if (!g) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }

    std::string err;
    kiln::graph::Graph graph;
    if (!graph.load(g, w, argv[2], err)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    std::vector<std::vector<int64_t>> shapes;
    std::vector<std::vector<float>> data;
    if (!read_inputs(argv[3], shapes, data)) { fprintf(stderr, "cannot read input %s\n", argv[3]); return 1; }
    std::vector<kiln::graph::Graph::Input> inputs;
    for (size_t k = 0; k < shapes.size(); ++k) inputs.push_back({shapes[k], data[k].data()});

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, threads);
    std::vector<kiln::graph::Tensor> outs;
    for (int r = 0; r < repeats; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!graph.run(cpu, inputs, outs, err)) { fprintf(stderr, "run: %s\n", err.c_str()); return 1; }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r > 0) fprintf(stderr, "run %d: %.2f ms\n", r, ms);
    }
    if (!write_outputs(argv[4], outs)) { fprintf(stderr, "cannot write %s\n", argv[4]); return 1; }
    ggml_backend_free(cpu);
    gguf_free(g);
    ggml_free(w);
    return 0;
}
