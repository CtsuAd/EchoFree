# EchoFree

**Acoustic Echo Cancellation Lab**

[Open the interactive demo](https://ctsuad.github.io/EchoFree/) · [Technical report](docs/REPORT.md) · [中文学习指南](docs/GUIDE.zh-CN.md)

Play one sentence and switch filters while both readers are talking. Listen for the room echo that disappears and the quieter words that disappear with it.

![EchoFree listening room, captured from the static build](docs/images/studio.png)

## Listen first

On Windows, double-click [Start.bat](Start.bat). It serves only the site on a loopback address and opens the player. Use [Stop.bat](Stop.bat) when done. The launcher checks the project environment, the per-user Python install and the Windows Python launcher. Any server that can serve static ES modules will also work.

```sh
python -m http.server 8080 --bind 127.0.0.1 --directory site
```

Open [the local player](http://127.0.0.1:8080/). No build step, account, microphone or external API is required.

1. In **Double talk**, click the **Double talk** chapter to loop **7.20–12.45 s**. Keep the woman asking about Bartley. Press **1**, **3**, **4**, then **5** for the microphone, frequency-domain filter, hybrid and clean near voice.
2. In **Quiet voice**, loop **Cold start**. Compare the near reference and Hybrid. Listen for the first words of “The room was empty.”
3. Try **Blind test** for a randomized local preference check. In **Signal lab**, change the delay from 32 to 89 ms and process the clip. The short adaptive filter now has less memory than the propagation delay.

Space toggles playback, arrow keys seek, L toggles the loop and a drag selects a range. Use Enter to activate a focused control. The listening tracks share one clock, a common scene gain and a 19 ms crossfade. The main comparisons use precomputed files. Signal lab remixes two dry tracks and runs NLMS in a Web Worker.

[Mic input](site/audio/conversation/mic.wav) · [NLMS](site/audio/conversation/nlms.wav) · [Frequency-domain](site/audio/conversation/mdf.wav) · [Hybrid](site/audio/conversation/hybrid.wav) · [Near reference](site/audio/conversation/near.wav) · [Far reference](site/audio/conversation/far.wav)

## What changed

The two observed channels feed a delay estimator and either a short NLMS filter or a partitioned frequency-domain filter. Hybrid adds a trained, two-layer causal GRU with 181,969 parameters. It estimates 40 band gains from the residual and related signals.

![Architecture and observation boundary](docs/images/architecture.svg)

Each controlled condition contains 20 disjoint held-out reader pairs. Values are group means in dB. The speech rows report SI-SDR improvement over the same microphone. Far-only ERLE also reflects suppression of noise.

| Condition | NLMS | Frequency-domain | Hybrid |
|---|---:|---:|---:|
| Far only, ERLE | 13.27 | 11.59 | 45.70 |
| Equal-level double talk | 1.94 | 8.81 | 12.49 |
| Long reverb | −0.50 | 4.66 | 9.07 |
| Measured room responses | 0.69 | 6.01 | 9.87 |

Hybrid gained 3.68 dB over the protected frequency-domain baseline in equal-level double talk, with a paired 95% interval of 3.08 to 4.39 dB. Projected near level fell 0.33 dB relative to the clean voice. The separate [quiet example](site/audio/soft/hybrid.wav) lost 7.31 dB across the opening 3.2 seconds. For a weak local speaker, compare the linear output before choosing a filter.

A CPU stream processed 300 s of audio with RTF 0.054 on an i9-13900H. No measured Hybrid block exceeded 10 ms. File buffering and overlap together add 20 ms. This is a streaming file experiment. Live calls, physical phone playback and end-to-end device latency have not been validated. Real device captures have no isolated target and support output-level diagnostics only. No official challenge score is claimed.

[Technical report](docs/REPORT.md) · [中文学习指南](docs/GUIDE.zh-CN.md) · [Uncertainty and ablations](results/test/summary.csv) · [Reproducibility checks](docs/VERIFICATION.md)

## Reproduce

The listening site stands alone. The following commands are for the research code. Use a clean Python 3.12 environment. The examples use Windows PowerShell. On other systems replace the interpreter path with the Python executable in your virtual environment.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\Quick.bat
```

For the original GPU configuration use the `cu128` wheel index in place of `cpu`. The full installed environment is recorded in [requirements-win.lock](requirements-win.lock), including the GPU build. Quick mode reruns the distributed 16-bit microphone and far-end files in irregular 701-sample chunks. Its outputs are in `work/quick/`. The full study operates on floating-point mixtures.

### Process a paired recording

Supply two synchronized, equal-length, 16 kHz mono files. The CLI writes float WAV and does not normalize the output.

```powershell
& $py -m echofree.infer site/audio/conversation/far.wav site/audio/conversation/mic.wav work/output.wav --method hybrid --block 701
```

### Run all six experiments

Review [data rights and access](docs/DATA.md) first. Raw datasets are excluded. Allow several GB of working space in addition to the Python environment. Downloads may be resumed by rerunning the adapter, which checks complete files. Git LFS media and HTTP range access must be reachable for data preparation.

```powershell
& $py -m echofree.fetch dev-clean test-clean rir ms
.\Reproduce.bat
```

The batch file checks raw hashes and the [frozen implementation](configs/frozen.json), evaluates all 160 controlled trials and 24 device pairs, audits the output, compares four CSVs and benchmarks single-stream inference. It writes to `work/reproduction` and `work/audit_test`. From another shell use `python -m echofree.replay --full`. The [trial](results/test/trials.csv), [time-window](results/test/windows.csv), [summary](results/test/summary.csv) and [device](results/test/devices.csv) tables remain untouched. New hardware can change timing and floating-point rounding.

### Train a new model

```powershell
& $py -m echofree.prepare --workers 4
& $py -m echofree.train smoke_new --count 12 --batch 12 --epochs 36 --smoke
& $py -m echofree.train candidate --local --voice 2
& $py -m echofree.evaluate val runs/candidate/best.pt work/candidate_val
```

Append `--resume` to the identical training command to resume after an interrupted epoch. If memory is limited use a new run name and a smaller `--batch`. The original [run configurations and histories](runs/) separate the smoke check, global, local, voice-weighted, balanced and compact experiments. Only [the selected inference weights](weights/echofree.pt) are needed for replay. Use validation data for new choices. The locked study deliberately rejects a different checkpoint or protocol.

### Tests and publication

The numerical suite uses Node.js for JS parity. Browser checks use Playwright with installed Chrome. The raw-source reconstruction test runs when dev-clean is present.

```powershell
& $py -m pytest -q
& $py qa/browser.py --out work/browser-check
& $py qa/layout.py
```

Deploy the **contents** of [site/](site/) at a static root or project subpath. The `gh-pages` branch contains only the static player. [Portfolio integration](portfolio/INTEGRATION.md) includes the card, screenshot and update steps.

## Sources and credits

Demo recordings adapt [LibriSpeech](https://www.openslr.org/12/) by Vassil Panayotov and collaborators, read by John Rose and E. Tavano, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The clips were edited, mixed with simulated rooms and filtered. Keep [the complete attribution](site/credits.txt) with the site. [OpenSLR 28](https://www.openslr.org/28/) and [Microsoft AEC Challenge](https://github.com/microsoft/AEC-Challenge) supplied evaluation material only. See [data notes](docs/DATA.md) for terms and scope.

Methods draw on [Knapp and Carter on generalized correlation](https://doi.org/10.1109/TASSP.1976.1162830), [Soo and Pang on multidelay filtering](https://doi.org/10.1109/29.103078) and [Le Roux et al. on SI-SDR](https://arxiv.org/abs/1811.02508).

Developed with AI assistance.
