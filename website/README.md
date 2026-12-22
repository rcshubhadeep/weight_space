# Weight Space Lab

Run these commands inside `website/` with Node 24. The static build uses relative asset paths. No hosting configuration is needed to preview it.

```sh
npm ci
npm test
npm run build
node node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port 5180
```

For live editing use `npm run dev`. The first command installs local dependencies. Fonts are bundled and inference runs in the browser. The animated landscape is illustrative.

## Reproduce the data

Run `python -m website.export` at the repository root in its Python environment with the local SMS dataset available. This regenerates `src/data.json` using the saved encoder, written weights, a seed-0 AdamW refit, and archived run metrics. The exporter checks split hashes and both prediction sets before writing. The site includes projected test vectors and labels, excluding raw test texts.

The playground measures the selected network on 256 messages after each edit. Repeated editing against this score turns the split into development data. The results section always shows archived runs, including the ten-seed AdamW mean. Qwen uses a separate sample. Optional live inference is described below.

`npm test` compares browser inference against Python logits for seven inputs and checks 512 held-out predictions.

## Experiment library

Run `node catalog.mjs` from this folder after editing the research catalog. The dev and build commands also regenerate the index. The first six sections of `docs/EXPERIMENT_CATALOG.md` supply table rows, and the script adds summaries for longer studies and newer replays. It checks that source paths exist locally before writing the static index. The source links point to GitHub and require those files to be published there.

## Library demos

Live models accept new inputs. The grid demo evaluates a sparse 3×3 convolution, ReLU and 1×1 readout using the actual writer files for all 13 networks. The playground uses the original SMS network. The paddle is the two-score linear policy. The spurious-feature probe uses both trained checkpoints.

Replays use saved examples. For SMS and AG News, the offline export captures hidden states, applies FP16 output row corrections at 13 strengths, and saves only predicted and gold class IDs. Treat interactive test selection as exploratory. The class comparison and Firefox timeline use archived predictions.

Refresh small network exports with `python -m website.small` from the repo root using the local spurious-feature artifacts. Refresh answer-row sweeps with `python -m website.sweep` using local Qwen, test splits and CUDA. Run `node catalog.mjs` from the website folder for the remaining replays and result tables. Keep the short takeaways in `outcomes.json` keyed by the corresponding catalog title.

## Optional Qwen inference

Open the playground’s Qwen section on localhost or HTTPS. The saved examples and 256-message replay require no checkpoint. For new texts, select the original model.safetensors from the linked Qwen revision. Keep it under artifacts/ at the repo root or outside the repo. Never copy it into public/. The browser checks the file in 32 MiB chunks and reads matrices on demand in a WebAssembly SIMD worker. No SMS or file is uploaded. The prompt and SMS together must fit 192 tokens.

The CPU implementation shares one forward pass between both output heads. Its rounding can differ from the GPU benchmark. The 92.57 score belongs to the archived GPU run. To check the two sample predictions locally, run from website/

~~~sh
node qwen/test.mjs ../artifacts/qwen2.5-1.5b-instruct/model.safetensors
~~~

Use npm run build:kernel to rebuild the SIMD kernel and python -m website.qwen_assets from the repository root to regenerate the tokenizer, verification data and two pairs of output rows with the local research environment. Ordinary builds use the small prebuilt assets.
