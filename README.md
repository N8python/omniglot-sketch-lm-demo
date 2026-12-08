# Sketch model in the browser

Live demo: **https://n8programs.com/omniglot-sketch-lm-demo/**

A 55M-parameter autoregressive transformer over discrete image tokens, and the autoencoder that makes the tokens, running
entirely in the browser with ONNX Runtime Web (WebGPU, falling back to the CPU). Nothing is sent to a server.

Training code, evaluation and everything needed to reproduce the models: https://github.com/N8python/omniglot-sketch-lm

Full-precision weights: https://huggingface.co/N8Programs/omniglot-sketch-lm

## What you can do

- **Generate from nothing.** The pretrained model samples the 64 tokens of a 32×32 image in a random order.
- **Fill in.** Draw something, choose which of the 8×8 cells the model should fill, and it samples those cells given the rest.
  The given tokens come from encoding your whole drawing, and each token depends on pixels well outside its own cell, so tokens
  next to the region being filled carry some information about what was drawn there.
- **Variations.** Draw one character; a copy of the model fine-tuned on pairs of Omniglot drawings draws it again, four ways,
  with classifier-free guidance against the same model without your drawing.

Temperature, min-p and (for variations) the guidance strength are adjustable. The defaults are temperature 1, min-p 0.05 and
guidance 3.

## How it runs

| File | What it is |
|---|---|
| `index.html`, `app.js` | The page: drawing pad, token schedule, key/value cache, sampling. |
| `models/lm_step*.onnx` | One step of the language model (two tokens in, cached keys and values kept by the page). `lm_step` is the pretrained model, `lm_step_pairs` the Omniglot pair fine-tune. |
| `models/encoder.onnx`, `models/decoder.onnx` | The FSQ autoencoder: 32×32 image to 8×8 codes and back. |
| `models/*.q8.json`, `models/*.q8.*.bin` | The weights of those graphs, quantized (below). |
| `meta.json` | Token ids and shapes the page needs. |
| `test_vectors*.json` | Reference outputs; the page checks itself against them on start-up and logs the result to the console. |
| `vendor/` | ONNX Runtime Web 1.31.1, unmodified (MIT, see `vendor/LICENSE-onnxruntime.txt`). |
| `export_web.py`, `quantize_web.py` | How the files in `models/` were made. |

### Quantized weights

The fp32 graphs are 220 MB per language model, too large to serve. The weights are stored at 8 bits each with one scale per
output channel (float16 for the encoder), in parts of at most 40 MiB. When the page loads a model it expands the weights back
to fp32 and hands them to ONNX Runtime as the graph's external data, so the graph itself still computes in fp32.

| Graph | fp32 | Served | Stored as |
|---|---|---|---|
| Pretrained language model | 219.7 MB | 55.2 MB | 8-bit |
| Pair fine-tuned language model | 219.7 MB | 55.2 MB | 8-bit |
| Encoder | 35.3 MB | 17.6 MB | float16 |
| Decoder | 30.8 MB | 7.7 MB | 8-bit |

Measured effect of the rounding, on the PyTorch models with the same rounded weights:

- Pretrained model, 256 validation documents: loss 3.4834 → 3.4848 nats per code token (+0.0015 ± 0.0001).
- Pair model, second image of 2,000 same-character pairs from the Omniglot evaluation set: 2.9514 → 2.9532 (+0.0019 ± 0.0002).
- Encoder as float16: 99.5% of codes equal to the fp32 encoder's on 2,000 Omniglot evaluation drawings (99.3% on 2,000
  corpus validation images). An 8-bit encoder changed about a fifth of the codes, which is why it is float16.
- Decoder as 8-bit: decoded pixels differ from the fp32 decoder's by 0.10 of 255 on average (0.15 on corpus images).

The first visit downloads about 110 MB (runtime, pretrained model, autoencoder); opening Variations fetches another 55 MB.

## Running it locally

Any static file server works:

```bash
python3 -m http.server 8765
```

Then open http://localhost:8765.

## Rebuilding the model files

Both scripts need the training code and the trained checkpoints, so they run inside a checkout of the
[code repository](https://github.com/N8python/omniglot-sketch-lm) at `~/omniglotProject`, with this repository cloned into it as
`webdemo/`, in a Python environment that has the training dependencies plus `onnx` and `onnxruntime`:

```bash
python export_web.py            # fp32 graphs of the pretrained model and the autoencoder -> models_fp32/
python export_web.py --pairs    # fp32 graph of the pair fine-tuned model
python quantize_web.py --f16 encoder --eval    # -> models/, test_vectors*.json, and the measurements above
```

## License

MIT, see `LICENSE`. The files in `vendor/` are from ONNX Runtime and carry their own MIT license.
