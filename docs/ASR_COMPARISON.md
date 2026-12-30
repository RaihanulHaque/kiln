# Speech models compared: Whisper, Moonshine, Parakeet, Qwen3-ASR

One run on one machine, to see how the speech model kiln runs today (Qwen3-ASR 0.6B) compares
with the small models people usually reach for. It answers two questions: which model writes
down English best, and why kiln cannot simply load Whisper or Parakeet.

**Where this was run:** Linux x86_64, Ryzen 5 8500G, CPU only, 8 threads, 2026-10-13. Not run
on macOS, Android or iOS. Section 6 has the steps to repeat it on a Mac.
Section 7 is a later and separate run: tinyasr on Bengali, on Linux and the Galaxy A17 5G.

**How far to trust it:** the numbers below were written down from the run's output. The folder
with the models, the audio, the scripts and every transcript was a temporary one and was lost
when the machine restarted, so the raw data cannot be checked any more. Treat the table as a
first look, and repeat it before deciding anything on it.

## 1. What was compared

| model | what it is | file used | run with |
|---|---|---|---|
| Whisper tiny, base, small | OpenAI's models, 39 to 244 million weights, 99 languages | `ggml-tiny.bin`, `ggml-base.bin`, `ggml-base-q5_1.bin`, `ggml-small.bin`, `ggml-small-q5_1.bin` from `ggerganov/whisper.cpp` | whisper.cpp (commit 0c7be69), `whisper-cli` |
| Moonshine base | a 62-million-weight model built for short commands, English | `csukuangfj/sherpa-onnx-moonshine-base-en-int8` | sherpa-onnx 1.13.8 (ONNX Runtime) |
| Parakeet TDT 0.6B v2 | NVIDIA's 600-million-weight model, English | `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` | sherpa-onnx 1.13.8 (ONNX Runtime) |
| Qwen3-ASR 0.6B | an audio encoder plus a small Qwen3 text model, many languages | `Qwen3-ASR-0.6B-Q8_0.gguf` and its `mmproj` from `ggml-org/Qwen3-ASR-0.6B-GGUF` | **kiln 0.4.0**, `kiln-cli --transcribe` |

"q5_1" and "int8" mean the weights are stored with fewer bits (5 and 8) to make the file smaller.

At the time of this run only Qwen3-ASR ran through kiln; the others ran in their own programs.
Since then kiln has gained a whisper.cpp backend, and Whisper and Parakeet now load into it
(section 5). The accuracy numbers below are unchanged by that: they are the models' own.

## 2. The recordings

All real speech, none of it generated.

| set | what | size |
|---|---|---|
| clean | LibriSpeech, read audiobooks, one speaker (`hf-internal-testing/librispeech_asr_dummy`, config `clean`) | 73 clips, 481 s, 1150 words |
| other | LibriSpeech `test-other`, the harder half: 12 speakers, 5 clips from each of 12 places in `openslr/librispeech_asr` | 60 clips, 305 s, 853 words |
| long | the three chapters of the clean set, each chapter's clips joined in order | 145 s, 135 s and 201 s; 335, 343 and 472 words |
| long, no correct text | a speech by George W. Bush on the Columbia disaster (Wikimedia Commons); a toy advert spoken very fast ("Micro Machines", from OpenAI's Whisper samples); the JFK clip from whisper.cpp | 199 s, 30 s, 11 s |

Every file was converted to 16 kHz, one channel, 16-bit wav first.

## 3. Results

**WER** (word error rate) is the share of words a model got wrong: 5% means one word in
twenty. Lower is better. Before counting, both texts go through the same clean-up
(`whisper-normalizer`: lower case, no punctuation, "nine" and "9" made equal), so a missing
comma is not an error.

**Speed** is seconds of audio divided by seconds of work: 6x means a 6-second clip takes one
second. Model loading is not counted.

| model | size on disk | WER clean | WER other | WER long chapters | speed, short clips | speed, long clips | peak memory |
|---|---|---|---|---|---|---|---|
| Whisper tiny | 78 MB | 10.2% | 12.8% | 9.2% | 20x | 40x | 0.3 GB |
| Whisper base | 148 MB | 7.8% | 8.9% | 7.2% | 9x | 22x | 0.4 GB |
| Whisper base, 5-bit | 60 MB | 8.3% | 8.2% | 7.3% | 10x | 26x | 0.3 GB |
| Whisper small, 5-bit | 190 MB | 5.7% | 6.2% | 7.4% | 3.0x | 9x | 0.6 GB |
| Whisper small | 488 MB | 5.8% | 6.0% | 6.5% | 2.7x | 8x | 0.9 GB |
| Moonshine base, 8-bit | 286 MB | 6.4% | 5.7% | fails (169%) | 26x | 2.4x | 8.2 GB |
| Parakeet TDT 0.6B v2, 8-bit | 661 MB | **2.4%** | **2.1%** | **2.3%** | 20x | 12x | 2.9 GB |
| Qwen3-ASR 0.6B, 8-bit, in kiln | 1019 MB | 3.8% | 3.9% | 3.5% | 5.9x | 5.5x | 1.7 GB |

Peak memory is the highest of the three sets, which is the long one for every model. Parakeet
needed 1.1 GB on the short clips and 2.9 GB on a 3-minute clip given in one piece.

Qwen3-ASR in kiln on the long files, one call each: the 199-second speech in 37 s, the three
chapters in 24, 25 and 40 s. All of them fit in the default context of 4096 tokens.

The Bush speech has no correct text, so the models can only be compared with each other.
Against Parakeet's transcript: Qwen3-ASR differs in 0.8% of the words, Whisper tiny in 3.2%,
Whisper small 5-bit in 4.5%, Whisper base in 5.1%, and Whisper base 5-bit in 19%, because it
left out 63 words in a row.

## 4. What the results say

- **Parakeet is the best for English**: fewest errors on every set, and three to four times
  faster than Qwen3-ASR on short clips.
- **Qwen3-ASR is second.** About one and a half times Parakeet's errors. It is the largest
  file and the slowest for its quality, but it is the only one of the four families that
  kiln runs, and it took 3-minute recordings in one call without losing text.
- **Whisper is slow on short clips.** It always works on 30 seconds of sound, so a 3-second
  command is padded and costs as much as a 30-second one. That is why its "short clips" speed
  is two to three times lower than its "long clips" speed.
- **Whisper loses text on long audio.** Whisper small 5-bit left out two whole sentences of
  one chapter, and Whisper base 5-bit left out 63 words of the Bush speech.
- **Moonshine is for short clips only.** It was fast and decent on clips of a few seconds. On
  the long files it wrote one sentence over and over and used 8 GB of memory.

Examples. A clip from the "other" set; the correct text is *if you're clean they say honest
poverty, and if you're dirty they say serve you right*:

| model | wrote |
|---|---|
| Whisper tiny | If you are clean they say "Unspoverty" and if you are dirty they say "Serve you right". |
| Whisper base | If you're clean, they say, "On his poverty." And if you're dirty, they say, "Serve you right." |
| Whisper small, Moonshine, Parakeet, Qwen3-ASR | honest poverty (all four correct) |

The fast toy advert; the words are *dramatic details, terrific trim, precision paint jobs*:

| model | wrote |
|---|---|
| Whisper tiny | dramatic-to-tails for effect-driven position-page-out |
| Whisper base | dramatic details for a fixed room position, page art |
| Whisper small, 5-bit | dramatic details, terrific trims, precision paint jobs |
| Moonshine base | dramatic details for a friction, precision page on |
| Parakeet | dramatic details, perfect trim, precision, paint jobs |
| Qwen3-ASR | dramatic details, terrific trim, precision paint jobs |

**One real failure in kiln.** A 2.9-second clip that says "Truly, truly, Fan" came back from
Qwen3-ASR as Chinese: 朱莉，朱莉，凡。 The model guesses the language from the sound, and three
short words were not enough. With `--language English` (`kiln_transcribe_options.language`)
it answered in English ("Julie, Julie Fan.", still the wrong words, as Whisper tiny also
wrote). An app that knows which language is spoken should always pass it.

Limits of this run:

- The sets are small. With 1150 and 853 words, one or two errors move a score by 0.1 to 0.2
  points. The order of the models is clear; the decimals are not.
- English only. Parakeet v2 and Moonshine are English models; Whisper and Qwen3-ASR are built
  for many languages, and that was not tested.
- The desktop was in use during the run. Each model was run twice and the faster time is
  shown. Most agreed within 5%; Whisper base varied up to three times between the two runs,
  so its speed is approximate.
- Whisper ran with whisper.cpp's default search (it keeps the 5 best candidates while
  writing); the others always take the single most likely word.
- No phone. The phone speed is what decides whether a model is usable for voice input.

## 5. Why llama.cpp alone could not load Whisper or Parakeet, and what was done

**Update:** kiln 0.4.0 runs Whisper and Parakeet through a second engine, whisper.cpp, which
ships both (`libwhisper` and `libparakeet`) on the same ggml that llama.cpp uses. The backend
is `src/backends/whispercpp/`; the files are whisper.cpp's own format (`ggml-base-q5_1.bin`,
`ggml-parakeet-tdt-0.6b-v3-q8_0.bin`), loaded with `kiln_model_load` like any model. On the
M4 Pro the 3-second test clip takes 53 ms with Parakeet and 84 ms with Whisper base; on the
Pixel 8 CPU 0.3 s and 3.0 s, against 3.8 s for Qwen3-ASR. The reasoning below
is kept because it explains why a second engine was needed.

kiln's first engine is llama.cpp. llama.cpp runs one kind of model: a text model that reads
tokens and writes the next one. Sound gets in only through an encoder (the `mmproj` file) that
turns it into vectors the text model reads as if they were words.

**Qwen3-ASR has exactly that shape**: an audio encoder, then a small Qwen3 chat model that
writes the sentence. llama.cpp runs both halves, so `kiln_transcribe` works.

**Whisper** is an encoder followed by its own decoder, which is not a text model llama.cpp
knows. llama.cpp contains only the first half (`tools/mtmd/models/whisper-enc.cpp`), because
other models (Ultravox, Voxtral, Qwen2-Audio) use Whisper's encoder as their ears. Nothing in
llama.cpp turns that encoder's output into words. Whisper files are also not GGUF: whisper.cpp
has its own format (`ggml-base.bin`), and `kiln_model_load` refuses a file that is not GGUF
(`KILN_ERR_MODEL_LOAD`).

**Parakeet** has no text model at all. It uses another method, called a transducer: for each
slice of sound a tiny network decides whether to write a piece of a word or to move on to the
next slice. llama.cpp has no code for that loop. The file `tools/mtmd/models/parakeet.cpp` in
llama.cpp is the encoder of one large NVIDIA chat model (Nemotron 3 Nano Omni), not a way to
run Parakeet. Parakeet's own files are ONNX, not GGUF.

What adding them would take. kiln was built for more than one engine: `src/core/internal.h`
has the `Backend` interface and `src/core/registry.cpp` the list.

| model | engine to add | what it costs |
|---|---|---|
| Whisper | whisper.cpp | The smaller step: it is built on ggml, the same maths library as llama.cpp. But two copies of ggml in one library have to be kept apart, and Whisper was the weakest family here. |
| Parakeet | ONNX Runtime, through sherpa-onnx | A second, unrelated engine: a larger app (the Android library alone is in the tens of megabytes; not measured here), its own build for Android and iOS, and model files that are not GGUF. It was the best model here. |

What happened: Qwen3-ASR measured 3.8 s for a 3-second clip on the Pixel 8, so a second engine
was needed, and whisper.cpp turned out to carry Parakeet as well as Whisper, so one engine gave
both at the cost of one more submodule and no second copy of ggml.

## 6. Repeating it on a Mac

Not run on macOS: these are the steps used on Linux, with the Mac differences noted. The
helper scripts of the Linux run were lost with the temporary folder, so this is by hand.

One thing to keep in mind when reading Mac numbers: kiln and whisper.cpp use the GPU (Metal)
on a Mac by default, and the sherpa-onnx package from pip runs on the CPU. So speeds on the
Mac compare engines on different hardware. Add `--cpu` to `kiln-cli` and `-ng` to
`whisper-cli` for a CPU against CPU comparison. Close other apps first.

**kiln and Qwen3-ASR** (this is also the first macOS run of 0.4.0):

```bash
git fetch && git checkout feat/transcribe
cmake --preset host && cmake --build --preset host -j
scripts/fetch_models.sh --media --speech
./build/host/kiln-tests models                    # 398 passed on Linux x86
./build/host/kiln-cli -m models/Qwen3-ASR-0.6B-Q8_0.gguf --mmproj models/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf \
    --transcribe tests/media/speech_train.wav --transcribe third_party/llama.cpp/tools/mtmd/test-2.mp3
```

Each clip prints its text, then a line with the time and "x real time".

**Whisper**, in a folder outside the repo:

```bash
git clone --depth 1 https://github.com/ggml-org/whisper.cpp && cd whisper.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target whisper-cli -j
curl -L -o ggml-base.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin
./build/bin/whisper-cli -m ggml-base.bin -l en -nt -otxt clip1.wav clip2.wav    # writes clip1.wav.txt, ...
```

It wants 16 kHz wav: `ffmpeg -i in.mp3 -ar 16000 -ac 1 -c:a pcm_s16le out.wav`. The last lines
it prints give `load time` and `total time`; work time is the difference.

**Parakeet** (and Moonshine), in the same kind of folder:

```bash
python3 -m venv venv && ./venv/bin/pip install sherpa-onnx numpy
R=https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/main
mkdir parakeet && for f in tokens.txt joiner.int8.onnx decoder.int8.onnx encoder.int8.onnx; do curl -L -o parakeet/$f $R/$f; done
./venv/bin/python - clip1.wav clip2.wav <<'EOF'
import sys, time, wave, numpy as np, sherpa_onnx
rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder="parakeet/encoder.int8.onnx", decoder="parakeet/decoder.int8.onnx", joiner="parakeet/joiner.int8.onnx",
    tokens="parakeet/tokens.txt", num_threads=8, model_type="nemo_transducer")
for f in sys.argv[1:]:
    w = wave.open(f)                                   # 16 kHz, one channel, 16-bit
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    t = time.time(); s = rec.create_stream(); s.accept_waveform(16000, x); rec.decode_stream(s)
    print(f"{len(x) / 16000:.1f} s in {time.time() - t:.2f} s: {s.result.text}")
EOF
```

**Recordings with correct texts.** The clean set comes from the Hugging Face rows API, which
returns each clip's text and a link to its audio:
`https://datasets-server.huggingface.co/rows?dataset=hf-internal-testing/librispeech_asr_dummy&config=clean&split=validation&offset=0&length=100`.
The "other" set is the same call with `dataset=openslr/librispeech_asr&config=other&split=test`.
The clips of one chapter (the middle number of the id, as in `1272-128104-0003`) joined in
order make a long recording with a known text.

**Scoring**: `pip install jiwer whisper-normalizer`, pass both texts through
`whisper_normalizer.english.EnglishTextNormalizer()`, then `jiwer.wer(correct, written)`.

If this is going to be repeated more than once, it should become a script in `scripts/` that
is run and checked on the machine it is written on.

## 7. Bengali: tinyasr (2026-12-30)

[tinyasr](https://github.com/dkaraush/tinyasr) is a Rust library with small 4-bit speech models
(29 to 38 MB downloads, 75 languages; code and models are Apache 2.0), published by Telegram on Hugging Face as
`TelegramMessenger/TinyASR`. **kiln does not run it.** It was measured with its own library, at
commit `c2e03f2`, to see whether it is worth adding for Bengali, which Parakeet v3 does not know.

**Where this was run:** Linux x86_64 (Ryzen 5 8500G, CPU) and the Galaxy A17 5G. Not run on
macOS or iOS. Only finished recordings: live transcription was not tried.

Two words used below. At each slice of sound the model scores the possible next pieces of text,
"nothing" among them. **Greedy** (`beam = 1`) takes the best one and moves on. **Beam 4**, tinyasr's
default, keeps the four best sentences so far and picks one at the end.

### Read Bengali

98 clips from the start of the FLEURS `bn_in` test set (1312 s, 1854 words), on the Ryzen:

| model | search | words wrong (WER) | characters wrong (CER) |
|---|---|---|---|
| `bn.tzf` (40 MB, 36 MB download) | beam 4 | 12.9% | 3.9% |
| `bn.tzf` | greedy | 13.4% | 4.2% |
| `gu-bn-pa-si-or-as.tzf` (six languages) | beam 4 | 15.0% | 4.4% |

tinyasr's own table says 14.45% for `bn` with beam 4 on 400 FLEURS clips. Part of the errors is
spelling only: the reference has `6000` where the model writes the number in words.

### Bengali mixed with English: run both searches

81 clips of natural speech (1090 s: a business talk, a lecture, an admissions video) from
`kraider24k/banglish-speech-corpus-v0`. Both models write both languages in one sentence. But
**beam search loses whole sentences**. The last column counts clips where it wrote less than half
as many words as greedy did with the same model; the empty clips are among them.

| model | search | words written | empty clips | under half of greedy |
|---|---|---|---|---|
| `bn` | greedy | 2806 | 0 | |
| `bn` | beam 4 (default) | 2340 | 9 | 15 |
| `bn` | beam 8 | 1984 | 18 | 26 |
| six languages | greedy | 2823 | 0 | |
| six languages | beam 4 | 2533 | 1 | 6 |

It looks like the open issue [dkaraush/tinyasr#91](https://github.com/dkaraush/tinyasr/issues/91);
the cause was not traced here. None of the 98 FLEURS clips lost words this way.

Greedy left no clip empty, but it is less steady about English words. One recorded Bengali sentence
with a short English phrase in it was changed slightly in 13 ways (louder, quieter, a little silence in
front, and so on). Greedy wrote the phrase in English letters in 8 of the 13, beam 4 in all 13. That is
one sentence: on other clips beam 4 did not always prefer English letters.

So **run both, and use the beam 4 text unless it has fewer than 80% of greedy's words**:

| clips | greedy's text used | words written | empty clips |
|---|---|---|---|
| 81 mixed | 19 | 2816 (greedy alone 2806) | 0 |
| 98 FLEURS | 0 | 1851 (greedy alone 1855) | 0 |

On FLEURS that is beam 4's 12.9% WER. The two groups are far apart: of the mixed clips, those below the line had
73% of greedy's words at most, and the others 89% or more. The 80% was chosen on these same clips, so it still
needs a test on new ones. The cost is about the time of both searches added together.

There is no error rate for this set: its texts do not line up with the start and end of the
clips, and they spell the same English word sometimes in Latin and sometimes in Bengali letters. tinyasr does that
too ("digit" and ডিজিট, 10 and দশ), so an app has to accept both. Names can go wrong:
"Perplexity" became পাবলিক সিটি.

### Speed

| device | search, threads | speed |
|---|---|---|
| Ryzen 5 8500G | greedy, 1 | 26x |
| Ryzen 5 8500G | beam 4, 1 | 25x |
| Ryzen 5 8500G | beam 4, 4 | 47x |
| Galaxy A17 5G | greedy, 2 | 11x to 12x |

Both searches one after the other were not timed on the phone; adding up the separate runs gives about
5x real time on two threads. On the Ryzen the peak memory was about 115 MB. The phone run, with Parakeet next to it, is in
[devices/galaxy-a17-5g.md](devices/galaxy-a17-5g.md).

### Still open

- Noise, prices and item names, and the speech of the people who would use it.
- Live transcription. [dkaraush/tinyasr#72](https://github.com/dkaraush/tinyasr/issues/72) reports it
  falling behind and growing in memory on a slow device.
- How to add it: link the Rust library through its C API, or port the models to kiln.
  The files are tinyasr's own format (`.tzf`), so kiln's Zipformer2 backend does not load them.

### Repeating it

The test program was a small Rust one with `tinyasr` as a path dependency. For each clip it does
the following, and the clock covers these lines only:

```rust
// before the clips: let mut m = Models::load_file("bn.tzf", "silero_vad.onnx")?; m.set_threads(threads);
let mut t = Transcription::new(&m, "bn", beam)?;   // 1 = greedy, 4 = the default beam
t.push(&pcm);                                      // the whole clip: 16 kHz, one channel, f32
t.finish();
let words: Vec<String> = t.flat_map(|p| p.into_iter().map(|w| w.text)).collect();
```

- **Settings:** `threads` and `beam` are the ones in each table row. The text can differ a little
  between processors: the phone and the Ryzen agreed on 90 of the 98 FLEURS clips.
- **Files** (SHA-256, first 16 digits): `bn.tzf` `4ffebaba81f6b29e`, `gu-bn-pa-si-or-as.tzf`
  `51e11a0bd0b8f4d5`, `silero_vad.onnx` `f6f4407b41e05e27`. The revisions of the two datasets were not written down.
- **FLEURS clips:** the first 70 MB of `data/bn_in/audio/test.tar.gz` in `google/fleurs`, without the
  last clip, which is cut off. The correct texts are the third column of `data/bn_in/test.tsv`.
- **Scoring:** both texts in Unicode NFC, Bengali digits turned into 0 to 9, lower case, punctuation
  turned into spaces, zero-width characters removed; then the edit distance of each clip on its own,
  added up and divided by the number of words in all the correct texts (characters without spaces for CER).
