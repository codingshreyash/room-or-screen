# How I built the telephone test

## Audio pairs

1. Take two seconds of speech. Take two seconds from a recording labeled gunshot or scream.
2. Apply one measured room response to the background sound.
3. Copy the background. Apply a TV filter to the copy.
4. Set each background to 6 dB below the speech. Add each one to the same speech.
5. Pass both mixes through the same telephone channel. Score each mix on its own.

I call the mix without the TV filter the *reference* and the filtered mix the *replay*. The classifier, or probe, scores each mix independently. A higher score means it’s more likely to classify the mix as a replay.

I applied the room response only to the background. I kept the voice and the background level the same in both mixes so the probe couldn’t use either to guess the label. In one group in the additional check, I reduced the gain on every mix to prevent clipping. A real microphone can also pick up echoes of the voice. Some source clips may already contain broadcast audio.

## Training and test sets

| Set | Gunshots | Screams | Room responses | Foreground speakers |
|---|---:|---:|---:|---:|
| Training | 60 | 60 | 90 | 24 |
| Original test | 40 | 40 | 30 | 16 |
| Fresh clips | 30 | 30 | Same 30 | Same 16 |
| Additional check | 160 | 160 | 32 others | Same 16 |

Each row has distinct event files and speech excerpts. One gunshot and one scream share each speech excerpt. The training speakers never appear in a test. A room ID identifies one response file. Two files can come from the same building.

I used three rooms per event for training. Each event and room give one reference and four replays. This makes 360 references and 1,440 replays per fit. One replay always uses the AVS325KS. I picked the other three from three different groups of brands.

I split 33 TV profiles from 19 brands into four groups and fit one probe per group. I excluded every TV in the test group from training and cutoff selection. Each probe sees 23 to 27 training profiles, including the common AVS325KS. That common TV never appears in the test.

Each test event uses one room. Score its 33 replays with the appropriate held-out probes. Score its reference with the same probes. Average rates over TV profiles. Each profile has equal weight. The same reference score repeats within a group. For example, the original test has 40 distinct gunshot references, even though it has 1,320 gunshot replays.

## Telephone channels

| File label | Signal sent to the encoder | Rate | Use |
|---|---|---:|---|
| `clean` | Original 16 kHz mix | — | Training |
| `band` | 300–3,400 Hz filter at 16 kHz | — | Reproduce the original test |
| `mulaw` | Same filter, then G.711 µ-law at 8 kHz | 64 kbit/s | Training and test |
| `g722` | G.722 at 16 kHz | 64 kbit/s | Training and test |
| `opus` | Opus voice mode at 16 kHz, 20 ms frames | 16 kbit/s | Training and test |
| `amr` | Same narrowband filter, then AMR-NB at 8 kHz | 12.2 kbit/s | Test only |

Each coded path starts with a new encoder and decoder. Add 100 ms of silence on each side. After decoding, remove the padding and compensate for codec delay. Return two seconds of mono audio at 16 kHz. The tests check the delay by cross-correlation. Opus uses a constant bit rate. AMR-NB uses MR122 with discontinuous transmission off.

[PyAV](https://pyav.org/) runs the G.711, G.722 and Opus codecs. [OpenCORE](https://sourceforge.net/projects/opencore-amr/) runs AMR-NB. See the format descriptions for [G.711 and G.722](https://www.rfc-editor.org/rfc/rfc3551.html), [Opus](https://www.rfc-editor.org/rfc/rfc7587.html) and [AMR](https://www.rfc-editor.org/rfc/rfc4867.html). The test omits packet loss, phone microphones, automatic gain control and noise suppression.

## Classifiers

I froze [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) and took the mean and standard deviation of each layer 7 feature over valid frames. That gave me 2,048 numbers per mix. I fit one logistic regression for both sounds, with standardized inputs, balanced classes and C = 0.01.

The clean probe uses uncoded mixes. The mixed probe uses four paths in equal numbers. Each training event gets three different paths across its three rooms. The reference and all replays for a room use the same path. The specialist uses one channel for every mix. Only the filter specialist trains on `band`. On AMR-NB, use the G.711 specialist without fitting to AMR-NB.

The [test plan](protocol.md) defines the main comparison and cutoff rules. For the two calibrated rules, score each training speaker with a probe that excluded that speaker. Choose one cutoff per channel and outer fold across both sounds. The clean and mixed probes use G.711 calibration for the filter and AMR-NB. Each specialist uses its own training path. A score must exceed the cutoff to count as a replay.

## Metrics and uncertainty

A false alarm means a reference got a replay label. Detection is the fraction of simulated replays that got that label. AUROC measures how often a replay ranks above a reference for the same TV and sound type. Ties count as half. Average AUROC across TVs.

For the equal-detection comparison, pool the held-out scores for one sound and channel. Find the highest cutoff that detects as many replays as the clean probe at zero. Count scores at or above this point. This uses the test labels. It describes the ranking and cannot set a cutoff for a new call.

For uncertainty, resample foreground speakers and TV brands with replacement 4,000 times. Use the same draws for both probes. Report the middle 95% of the paired changes. These intervals treat the fitted probes as fixed. They omit uncertainty from training, hardware and the choice of room measurements.

## Sources

- [AudioSet-Strong-10](https://huggingface.co/datasets/LakoreAI/AudioSet-Strong-10) supplies event labels and files. [LibriSpeech](https://www.openslr.org/12) supplies speech. [Source IDs and offsets](../data/sources.csv) define the exact clips. The additional check uses unused files from the dataset's training partition. These files never enter probe training.
- [Traer and McDermott](https://mcdermottlab.mit.edu/Reverb/IR_Survey.html) supply the [measured room responses](../data/rooms.csv).
- The [TV table](../data/profiles.csv) lists the iXBT review for each trace. The 31 review charts include two repeated comparison models. Use the median trace for each repeated model. [AVIS](https://aviselectronics.tech/frequency-response-of-avel-tvs/) supplies the [training anchor](../data/anchor.csv).
- The TV traces approximate magnitude in dB. Convert each to a 1,025-tap linear-phase filter and remove its 512-sample delay. These traces omit measured phase and speaker distortion. They may include the reviewer's room response.

The repository stores assignments and measurements. The [downloader](../room_or_screen/fetch.py) checks file hashes. Model weights, audio and third-party code stay outside Git. Refer to the source pages for their terms.
