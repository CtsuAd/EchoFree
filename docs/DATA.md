# Sources, rights and separation

## What ships

| Material | Research use in this build | Included in the static site or source release |
|---|---|---|
| [LibriSpeech ASR corpus](https://www.openslr.org/12/) | Two small archives for human readings, with independent AEC partitions | The site carries edited excerpts and processed variants from two readers. The research package includes a checkpoint trained on other readers. |
| [OpenSLR 28](https://www.openslr.org/28/) | Twenty measured Aachen room responses for held-out rendering only | Index, file hashes and numerical results only |
| [Microsoft AEC Challenge](https://github.com/microsoft/AEC-Challenge) | Local file integrity checks and an external device diagnostic | Filenames, hashes, adapter and numerical results only |
| Procedural rooms and noise | Training, validation, test and demonstration mixtures | Generator and demo renders |

**LibriSpeech (c) 2014 by Vassil Panayotov.** The corpus is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [license](https://creativecommons.org/licenses/by/4.0/legalcode.en) permits adaptation and sharing with attribution, a license link and a description of changes. The recordings originate in LibriVox. The corpus paper is V. Panayotov, G. Chen, D. Povey and S. Khudanpur, *LibriSpeech, an ASR corpus based on public domain audio books*, ICASSP 2015. Keep [the clip credits](../site/credits.txt) and the per-scene lists with the audio. These edited recordings are shared under CC BY 4.0. No endorsement is implied.

The demo uses the voices of John Rose and E. Tavano. Both read unrelated passages. They did not participate in a call. Source files were DC-corrected, faded, adjusted to controlled input levels, sequenced, convolved with synthetic rooms, mixed with procedural noise and processed. All tracks for a scene use a common output gain. Exact placement, room and gain data appear under [conversation](../site/audio/conversation/source.json), [hall](../site/audio/hall/source.json), [move](../site/audio/move/source.json) and [soft](../site/audio/soft/source.json).

OpenSLR labels SLR28 Apache 2.0. This study uses only the first channel of selected measured AIR responses from that collection. The adapter fetches the ZIP directory and about 7 MB of local records via HTTP byte ranges. It checks member CRCs during extraction. The version-specific offsets are in [rooms.py](../echofree/rooms.py). The experiment consumes the first two seconds, trims to 64 samples before the largest peak where possible, and adds the specified propagation delay. No measured response is used to create the public audio or to fit the model. See T. Ko, V. Peddinti, D. Povey, M. L. Seltzer and S. Khudanpur, *A study on data augmentation of reverberant speech for robust speech recognition*, ICASSP 2017.

## Microsoft inspection

The [official readme](https://github.com/microsoft/AEC-Challenge#dataset-licenses) identifies separate original terms for LibriVox and Edinburgh speech, AudioSet, CC0 Freesound selections and DEMAND noise. The repository's MIT code license does not grant uniform redistribution rights to those recordings. The project describes public AEC research use. We limited these files to local inspection and external evaluation. There is no claim of blanket republication rights for device recordings. No Microsoft code, audio, raw metadata or derived listening files ship with EchoFree. See [Sridhar et al., ICASSP 2021](https://arxiv.org/abs/2009.04972) and [Cutler et al., ICASSP 2023](https://arxiv.org/abs/2309.12553).

The official [dataset guide](https://github.com/microsoft/AEC-Challenge/blob/main/datasets/README.md) describes loopback and microphone pairs, single and repeated playback, movement, near-only captures and sweeps. The [synthetic guide](https://github.com/microsoft/AEC-Challenge/blob/main/datasets/synthetic/README.md) describes 10,000 four-file examples. The sampled directories are `datasets/synthetic` and `datasets/real`. The tree also lists `real_doubled`, full-band and mobile directories and separate test sets. No blind challenge set or evaluation service was used.

* The recommended full download uses Git LFS. [fetch.py](../echofree/fetch.py) instead retrieves individual LFS pointers and matching media for a fixed list. It verifies SHA-256 before decoding. Missing or corrupt files stop the corresponding check. The publicly shipped [external inventory](../configs/external.csv) pins 56 distinct nonzero, mono 16 kHz files.
* Synthetic training IDs 507 and 509 were selected for clean-source integrity checks only. Their metadata includes source paths, reader IDs, split, SER, nonlinear and noise flags, file ID and near-end scale. Each has 159,999 samples per signal. Applying the near scale before adding the echo gives microphone reconstruction RMSE of 0.0000266 and 0.0000121. See [integrity results](../results/synthetic_check.csv).
* For the eight real recording IDs the adapter pairs `_lpb.wav` with `_mic.wav` for far-end single talk, moving far-end single talk and double talk. It trims only unmatched trailing samples, at most 911 samples. [Descriptive lag checks](../results/device_checks.csv) retain both original lengths. A correlation peak can reflect room or device processing and is not an oracle alignment. These records do not provide an isolated target. They never enter fitting, model choice or public playback. A recording ID cannot certify distinct human identities, rooms or hardware across all captures.

## Data partitions

The [file index](../configs/sources.csv) records encoded and decoded SHA-256 hashes, chapter, reader, relative path and sample count. No overlap was found across partitions by reader ID, chapter ID or either hash. A second check found 69,716 distinct non-silent one-second PCM windows with a half-second stride. An identical waveform shifted off that grid could evade the window check. Chapters are the original recording units available here. Book texts can recur across readers.

| EchoFree partition | Original archive | Readers | Source clips | Purpose |
|---|---|---:|---:|---|
| Train | dev-clean | 30 | 1,999 | 2,400 six-second examples |
| Validate | dev-clean | 8 | 537 | 160 loss examples and four evaluation pairs |
| Demo | dev-clean | 2 | 167 available | Only listed excerpts rendered |
| Test | test-clean | 40 | 2,620 | 20 disjoint pairs, 8 conditions each |

The LibriSpeech split names refer to ASR. This is a new AEC study with a reader split inside dev-clean. The held-out test-clean partition supplied no fitting data. [Validation](../configs/val.json) and [test](../configs/test.json) recipes identify exact source intervals, room seeds, levels, delays and noise. End indices are exclusive. Training may deliberately reuse utterances within its own split, as may the matched SER conditions within one test pair. A separate seed range identifies each procedural room family. Measured responses occur only on the held-out side. The 20 responses span six AIR settings with repeated positions or settings, so generalization across independent buildings cannot be inferred.

Download integrity is anchored by the [OpenSLR archive checksums](https://www.openslr.org/resources/12/md5sum.txt) and individual SHA-256 hashes in the manifests. The observed archive SHA-256 values were

| Archive | SHA-256 |
|---|---|
| dev-clean.tar.gz | `76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3` |
| test-clean.tar.gz | `39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23` |

The released model learned from LibriSpeech training readers, procedural rooms and synthetic noise only. The selected best state is exported without optimizer state and loaded with tensor-only deserialization. The static page runs without this file. The source archives, full local experiment cache, training resume states and device WAVs remain outside the release.
