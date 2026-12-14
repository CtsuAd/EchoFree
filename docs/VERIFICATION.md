# Verification record

Local Windows build, 14 December 2026. Python 3.12.14, PyTorch 2.8.0 with CUDA 12.8, NVIDIA RTX 4060 Laptop GPU, Intel Core i9-13900H. The [lock file](../requirements-win.lock) captures the research environment.

| Check | Evidence |
|---|---|
| Controlled signal tests | Known FIR versus direct convolution, projected gradient support, known lags through 4,000 samples, silent reference, double talk, relock, tail padding, reset, finite output, chunk invariance and future-sample perturbation |
| Neural streaming | Full-sequence and per-frame features match. Unity masking reconstructs the input. The first hybrid block is retained for overlap and the last block drains without shifting the file. |
| JavaScript parity | Worker NLMS and the Python kernel used identical float inputs, 1,024 taps, step 0.28 and regularizer 0.002. Maximum absolute difference was 0.0000000074 after float32 output rounding. |
| Separation | 80 reader IDs, held-out chapters, original and decoded hashes, distinct room seeds, 20 measured responses isolated from training. See [source notes](DATA.md). |
| Export | Four scenes, six equal-length mono tracks each. All 24 PCM files were rebuilt and compared at every sample within one quantization step. Independent dry-voice cross-correlation peaked at zero lag except the Quiet voice NLMS output, where it peaked one sample early. The known-impulse check and samplewise reconstruction verify no fixed shift. |
| Model and method freeze | [Hash manifest](../configs/frozen.json) fixes the chosen model, study, data manifests, DSP, feature extraction and scoring before held-out processing. |
| Checkpoint recovery | [CPU recovery test](../qa/resume.py) simulated a stop after epoch two of four. Continued training matched uninterrupted training exactly in parameters and both loss histories. This check needs the prepared feature cache. |
| Independent scoring | [Separate script](../qa/verify.py) uses a least-squares fit with intercept. It checked 1,120 outputs and 2,400 numerical comparisons with maximum disagreement below 0.000000001 dB. It also verified recovery counts, nonempty ERLE entries from 11,200 windows, paired key intervals and 90 demo sections. [Audit](../results/audit.json) |
| Second complete run | [Reproduce.bat](../Reproduce.bat) matched the four published CSVs with zero numerical difference. The repeat Hybrid RTF was 0.0568 with zero late blocks. [Replay hashes](../results/reproduction.json) and [repeat timing](../results/repeat_benchmark.csv) are recorded. Timing varies with load. |
| Browser | Chrome 158, 1440 × 946 desktop and 390 × 844 mobile emulation. Both `/` and `/EchoFree/` served all four scenes and the worker with no network failures, third-party requests or console errors. An analyser verified nonzero samples on the page output bus without recording any devices. [Evidence](images/browser.json) |
| Layout and controls | 48 width and mode combinations from 320 to 1366 pixels. Play, pause, shortcuts, switching, seeking, custom and chapter loops, volume, mute, blind reveal, reset, parameter changes and local processing were exercised. [Desktop](images/studio.png) · [Mobile](images/studio-mobile.png) · [Blind](images/blind.png) · [Worker](images/lab.png) |
| Local launch | The Windows start helper, HTTP response, stop helper and repeat stop were checked with automatic browser opening disabled. Interactive checks ran in the browser harness. |

## Recheck from the research root

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q -s
& $py qa/layout.py
& $py qa/browser.py --out work/browser-check
& $py qa/portfolio.py
& $py -m echofree.diagnostics
& $py qa/verify.py
```

The last two commands need the local research data and the full evaluation cache. Reproduce the study before running them in a new checkout. The full local suite included 22 tests. A checkout without the raw demo sources skips the samplewise re-render test.

## What the checks exclude

This local test run excluded the public Pages deployment. The study did not involve microphone or system loopback capture, a physical phone, a browser compatibility study, networked calls, a double-blind panel, official challenge evaluation or independent human review. File processing speed does not determine live end-to-end latency. The local preference interaction records no population statistics.
