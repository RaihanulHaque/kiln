/* bench: time ettin_embed on one core, as a microcontroller would run it.
 *
 *   cc -std=c99 -O2 ettin.c bench.c -o bench -lm
 *   ./bench ettin17m.bin [tokens=64] [runs=20]
 *
 * The input is a fixed made-up id sequence: [CLS], ordinary token ids, [SEP]. Speed does not depend on
 * which ids they are. Prints the time per call in both modes and the bytes of scratch.
 */
#include "ettin.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: bench model.bin [tokens] [runs]\n"); return 2; }
    const int T = argc > 2 ? atoi(argv[2]) : 64, runs = argc > 3 ? atoi(argv[3]) : 20;
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    void* blob = malloc((size_t)size);
    if (!blob || fread(blob, 1, (size_t)size, f) != (size_t)size) { fprintf(stderr, "read failed\n"); return 1; }
    fclose(f);

    ettin_model m;
    const int rc = ettin_load(&m, blob, (size_t)size);
    if (rc) { fprintf(stderr, "ettin_load: %d\n", rc); return 1; }
    const size_t sb = ettin_scratch_bytes(&m, T);
    void* scratch = malloc(sb);
    int32_t* ids = malloc(sizeof(int32_t) * (size_t)T);
    float* out = malloc(sizeof(float) * (size_t)m.hidden);
    for (int t = 0; t < T; ++t) ids[t] = 1000 + (t * 7919) % 30000;
    ids[0] = 50281;                 /* [CLS] */
    ids[T - 1] = 50282;             /* [SEP] */
    printf("%d tokens, scratch %.0f KB\n", T, sb / 1024.0);
    const char* names[] = {"float", "int8"};
    for (int mode = 0; mode < 2; ++mode) {
        ettin_embed(&m, ids, T, mode, scratch, out);   /* warm up */
        const double t0 = now();
        for (int r = 0; r < runs; ++r) ettin_embed(&m, ids, T, mode, scratch, out);
        printf("%-5s %.1f ms per call\n", names[mode], (now() - t0) * 1e3 / runs);
    }
    return 0;
}
