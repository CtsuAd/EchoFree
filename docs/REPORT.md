# EchoFree · Acoustic Echo Cancellation Lab

**A small causal mask removes more echo, at a cost to quiet speech.** Across 20 unseen speaker pairs at equal near and echo levels, the hybrid improved SI-SDR by 12.49 dB over the microphone. Its advantage over the protected frequency-domain filter was 3.68 dB with a paired 95% interval of 3.08 to 4.39 dB. The near voice lost 0.33 dB of projected level on average. When a quiet reader began speaking over a loud echo without a warm-up, the loss reached 7.31 dB across the opening section of a separate demonstration.

[Listen to the input](../site/audio/conversation/mic.wav) and [the hybrid](../site/audio/conversation/hybrid.wav) from 7.20 to 12.45 seconds. Then compare the [quiet target](../site/audio/soft/near.wav) and [its processed version](../site/audio/soft/hybrid.wav) from the start.

## What the filter can know

![Two observation channels, three output paths and offline supervision](images/architecture.svg)

Let $x$ be the original loudspeaker feed, $s$ the local reading, $v$ additive noise and $h_n$ a possibly changing room response. The generator can apply a small clock offset and a soft loudspeaker nonlinearity $f$ before propagation.

$$
d[n]=s[n]+\underbrace{\sum_k h_n[k]\, f(x[n-\tau-k])}_{\text{echo}}+v[n].
$$

At inference only $x$, $d$ and state derived from them enter the processor. Simulation levels, dry speech, impulse responses and change times never enter inference. Each file starts from reset. Outputs retain the original sample grid after the final block is drained.

**Linear paths.** At 16 kHz, each update block contains 160 samples. Regularized [generalized cross-correlation](https://doi.org/10.1109/TASSP.1976.1162830) probes lags from 0 to 250 ms every 60 ms, using 300 ms of microphone history and 600 ms of reference history. Confidence and lag hysteresis limit false relocks. The alignment leaves a 40-sample lead when possible. A relock clears the filter. A regularized transfer estimate from the previous 160 ms of available samples can initialize the frequency-domain coefficients if its fit passes an energy check.

The 768-tap normalized LMS baseline covers 48 ms after alignment. For delayed reference vector $\mathbf x_n$ and a controlled step $\mu_n$ it implements

$$
e_n=d_n-\mathbf w_n^\top\mathbf x_n,\qquad
\mathbf w_{n+1}=\mathbf w_n+\frac{\mu_n e_n}{0.002+\|\mathbf x_n\|_2^2}\mathbf x_n.
$$

The [multidelay frequency-domain filter](https://doi.org/10.1109/29.103078) uses 16 partitions and a 320-point transform. It discards the first half of each overlap-save prediction. Each normalized spectral update is transformed back, zeroed in its second half and transformed again to constrain linear convolution. A decaying partition weight favors early energy. Low reference power freezes updates. A power-ratio and confidence heuristic reduces updates during suspected double talk. The frequency-domain path also checks residual power against predicted echo and bypasses an unusually harmful stale prediction. The unprotected ablation disables double-talk step control, retaining silence, delay and output safety checks.

**Residual mask.** A sine-window STFT with a 10 ms hop groups 161 bins into 40 bands. Nine features per band describe log power of four observable channels, their relative levels, smoothed complex coherence and a smoothed power ratio. A frame-local encoder, two 96-unit GRU layers and a shared band decoder predict bounded gains. No future frames or whole-file normalization are used. Weighted overlap-add emits one hop behind the latest input. The model bypasses masking after 30 hops of reference inactivity.

For band RMS values $S$ of the target, $E$ of the linear residual and $I$ of their difference, a predicted gain $m$ incurs the following energy-weighted cost. The utterance score averages over time and bands. The first three terms expand complex squared error. The last discourages removal of target speech.

$$
\mathcal L=10\,\operatorname{mean}\left[
\frac{\max\{0,m^2E^2+S^2-m(E^2+S^2-I^2)\}+(\lambda-1)(1-m)^2 S^2}
{(S^2+I^2+0.003)^{0.62}}\right],\qquad 0.008\le m\le 1.
$$

## Selection before testing

[Source and split ledger](DATA.md) · [Filter pilot](../results/dsp_pilot.csv) · [Training ledger](../results/training.csv) · [Freeze record](../configs/frozen.json)

The first uniform filter relearned slowly after a delay change. Giving early partitions more weight alone reduced the first second's mean error improvement from 2.22 to 1.80 dB on four validation pairs. Warm initialization raised it to 2.77 dB and the stale-prediction check to 3.79 dB. NLMS reached 8.76 dB. The combined filter was retained for its stronger equal-level double-talk result, 9.80 versus 6.98 dB for the original filter in scale-sensitive error improvement. These pilot values describe validation only.

The training pool contains 30 readers. A 12-example check reduced training loss from 0.577 to 0.185 over 36 updates. Each full run used the same 2,400 six-second examples, 24 epochs, AdamW, batch 24, seed 413 and a cosine schedule starting at 0.0025. Every checkpoint was compared on 160 clips from eight other readers with a common validation weight of 1.5. The four ten-second validation pairs provided a separate listening-oriented comparison using the same validation reader pool.

| Model | Parameters | Best epoch | Common loss | Mean SI-SDR gain | Short-window fifth percentile |
|---|---:|---:|---:|---:|---:|
| Global decoder | 150,472 | 22 | 0.1720 | 13.51 dB | −3.91 dB |
| Local decoder | 181,969 | 18 | 0.1626 | 13.86 dB | −3.74 dB |
| Local, weight 1.5 | 181,969 | 22 | 0.1591 | 13.75 dB | −3.06 dB |
| **Local, weight 2** | **181,969** | **24** | **0.1632** | **13.49 dB** | **−2.56 dB** |
| Compact, weight 1.5 | 97,009 | 22 | 0.1622 | 13.63 dB | −2.98 dB |

The gain column averages three double-talk levels and long reverb. The last column describes the near coefficient from a joint least-squares fit of dry voice and echo to the output over 436 active quarter-second windows. These repeated windows are diagnostic only. The selected model gave up 0.37 dB of mean improvement against the unweighted local decoder while reducing windows below −6 dB from five to one. Its timed epochs totaled 54.52 s including validation, with 52.36 s in training. Peak allocated CUDA tensor memory was 394 MiB on an RTX 4060 Laptop GPU. Timing uses warm-up and synchronization and excludes setup, preprocessing and checkpoint writes.

![Common validation losses and the retention trade-off](images/validation.png)

[Training and validation histories](images/learning.png) use each run's own training objective. Compare models using the common validation loss and signal metrics.

## Six experiments

The protocol fixes 20 disjoint pairs of 40 held-out readers. Each pair contributes once per condition. All methods receive identical signals. The controlled cases use real readings mixed with procedural rooms or measured responses, noise, varying delays, soft saturation and occasional clock drift. Noise is 38 to 54 dB below the nominal source level. A whole mixture shares any safety scaling. Test evaluation used floating point. No per-method gain or delay optimization was applied.

For valid far-only speech, reported ERLE includes microphone noise and any postfilter suppression of that noise. It measures output reduction, so a large value alone does not establish good speech preservation.

$$
\mathrm{ERLE}=10\log_{10}\frac{\sum_n d[n]^2}{\sum_n y[n]^2}.
$$

For non-silent speech, the centered target and output define [SI-SDR](https://arxiv.org/abs/1811.02508) and projected near level. The gain subtracts the microphone SI-SDR. Scale-sensitive error improvement additionally uses uncentered audio.

$$
\alpha=\frac{\langle y,s\rangle}{\lVert s\rVert^2},\qquad
\mathrm{SI\!-\!SDR}=10\log_{10}\frac{\lVert\alpha s\rVert^2}{\lVert y-\alpha s\rVert^2},\qquad
L_s=20\log_{10}|\alpha|,\qquad
G_e=10\log_{10}\frac{\lVert d-s\rVert^2}{\lVert y-s\rVert^2}.
$$

Undefined entries are blank. The fixed half-amplitude control shows 6.02 dB far-only reduction but zero SI-SDR improvement and a 6.02 dB drop relative to the mic's projected speech. A muted output has no usable speech score. Intervals use 10,000 percentile bootstrap draws of paired group differences with seed 27182. Repeated conditions and frames are never counted as additional independent pairs.

**1 · Far end only.** Mean full-clip ERLE was 13.27 dB for NLMS, 11.59 dB for the frequency-domain filter and 45.70 dB for Hybrid. Hybrid's across-pair SD was 7.63 dB. Mean first-second values were 12.23, 5.96 and 42.34 dB. The corresponding last-two-second values were 14.16, 18.37 and 58.00 dB. The mean within-recording SD across eligible windows in the second half was 3.95, 4.43 and 5.36 dB. Deep suppression can leave a fluctuating noise floor.

**2 · Near end only.** With a silent far reference, all three processors passed the noisy microphone within numerical precision. Mean SI-SDR change was 0.00 dB. This checks unwarranted attenuation after reset. It does not cover the 300 ms mask hangover immediately after a far speaker stops.

**3 · Double talk.** The near voice enters after two seconds of far speech. The identical underlying pair and path are reused for each relative level. Results below score the last eight seconds. The last two columns are the paired Hybrid advantage over the protected frequency-domain filter and the absolute projected level for Hybrid.

| Near versus echo | NLMS gain | Frequency-domain gain | Hybrid gain ± SD | Paired difference [95% CI] | Near level |
|---|---:|---:|---:|---:|---:|
| −6 dB | 3.75 | 9.71 | 14.36 ± 2.06 | 4.65 [3.94, 5.41] | −0.72 |
| 0 dB | 1.94 | 8.81 | 12.49 ± 1.86 | 3.68 [3.08, 4.39] | −0.33 |
| +6 dB | −0.08 | 8.74 | 11.64 ± 2.12 | 2.90 [2.41, 3.47] | −0.13 |
| Long reverb | −0.50 | 4.66 | 9.07 ± 1.33 | 4.41 [3.80, 5.06] | −0.85 |
| Measured AIR | 0.69 | 6.01 | 9.87 ± 3.82 | 3.85 [3.19, 4.55] | −0.70 |

All entries are in dB. At equal levels, scale-sensitive error improvements were 3.62, 8.85 and 12.71 dB. Hybrid's total output level was only 0.07 dB below the target, partially hiding its projected loss of 0.33 dB.

![Per-condition means and 95 percent bootstrap intervals](images/quality.png)

**4 · Path change.** At five seconds the simulated room and propagation delay change. Mean five-second post-change ERLE was 9.91, 8.85 and 41.78 dB. The output recovery criterion requires two consecutive non-overlapping 250 ms windows at or above 10 dB, with echo power above the absolute floor and ten times noise power. The minimum measurable time is 0.50 s. A miss contributes the five-second cap.

| Output | Initial convergence | Recovery after change | Recovered by 5 s |
|---|---:|---:|---:|
| NLMS | 1.30 s | 1.69 s | 18/20 |
| Frequency-domain | 2.35 s | 2.23 s | 20/20 |
| Hybrid | 0.73 s | 0.53 s | 20/20 |

The hybrid mask can hide a transient before the linear model has identified the new room. The recovery figure measures output suppression. The dotted line is the threshold and each point represents the median of eligible recordings in a time window.

![Single-talk convergence and recovery after a path change](images/recovery.png)

**5 · Generalization.** The measured-room set spans 20 responses across six settings, conditional on the chosen positions. The weakest Hybrid improvement was 3.07 dB in the fourth Aula Carolina example. About 20% of its response energy arrived beyond 160 ms from the main peak. Residual tail energy beyond the modeled span is a plausible contributor. The descriptive correlation between late energy fraction and SI-SDR improvement was −0.72 across these 20 examples. Room and reader effects are confounded.

In [24 real-device pairs](../results/test/devices.csv) from eight Microsoft IDs, the average Hybrid output change was −12.53 dB for far-only playback, −10.52 dB with movement and −1.91 dB for double talk. Stationary results ranged from −46.63 to −1.08 dB. A strong correlation peak for the weakest reduction still fell inside the search range. Delay range alone cannot explain this spread. Device processing and unmodeled noise are possibilities. Without isolated targets, output change cannot distinguish reduced echo from damaged speech. These are local diagnostics with no official challenge score.

**6 · Ablations and cost.** Removing double-talk adaptation control reduced equal-level gain from 8.81 to 0.69 dB. One unprotected +6 dB example reached a floating peak of 1.031, retained unclipped in the evaluation. Adding the GRU improved SI-SDR while shifting mean projected near level from −0.03 to −0.33 dB. The linear path is useful when avoiding voice loss takes precedence.

On an i9-13900H with one CPU stream and single-thread tensor operations, each method processed 30,000 consecutive blocks from repeated demo audio after 150 warm-up blocks. Timing includes block ingestion, alignment and synthesis. The real-time factor also includes drain time. Sampled peak working set includes the interpreter, imported libraries and model. It is not an isolated allocation measurement.

| Method | Buffer | Overlap | Mean / p95 / max per block | RTF | Over 10 ms | Peak RSS |
|---|---:|---:|---|---:|---:|---:|
| NLMS | 10 ms | 0 ms | 0.186 / 0.485 / 1.373 ms | 0.0186 | 0/30,000 | 520 MiB |
| Frequency-domain | 10 ms | 0 ms | 0.137 / 0.427 / 1.466 ms | 0.0137 | 0/30,000 | 520 MiB |
| Hybrid | 10 ms | 10 ms | 0.544 / 0.947 / 3.969 ms | 0.0544 | 0/30,000 | 522 MiB |

This establishes throughput for streaming file processing. Device buffers, input and output scheduling, long-term clock drift and a live call remain untested.

## A failure worth hearing

The held-out double-talk protocol includes a warm-up. The separate Quiet voice scene deliberately starts with overlapping readers and a loud echo. In the first 3.2 s the hybrid reduced total target error while losing 7.31 dB of projected speech. A joint fit to the target and interference in the highlighted 0.75–1.20 s interval estimates losses of 11.89 dB for Hybrid and 0.07 dB for the linear filter. The nonlinear output makes this projection a diagnostic proxy. Listen for the beginning of “The room was empty.” At startup the adaptive estimate is uncertain and the learned mask can classify weak speech as interference.

![Identical vertical scale for near target and two processed waveforms](images/failure.png)

[Reproduction commands](../README.md#reproduce) · [Trial rows](../results/test/trials.csv) · [Window data](../results/test/windows.csv) · [Intervals](../results/test/summary.csv) · [Independent audit](../results/audit.json) · [Limitations and source rights](DATA.md)
