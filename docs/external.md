# What happens with new recordings?

I found recordings of live gunfire and human screams. I could not verify a public recording of the same event played through a physical TV. **Detection on real TVs is still unknown.**

## How often did the classifier report TV playback?

I mixed each new sound with speech and passed it through a telephone codec. No TV filter was present in this test. A TV decision here is a false alarm.

| Codec | Live-fire clips | Human scream clips |
|---|---:|---:|
| G.711 µ-law | 33/61 (54.1%) | 26/51 (51.0%) |
| AMR-NB | 11/61 (18.0%) | 22/51 (43.1%) |

I kept the [separate cutoffs](thresholds.md) and all model weights fixed. The main run used seed 347. Two more runs on G.711 gave 32 and 33 gunshot false alarms, and 25 and 24 scream false alarms. The main result gives each recording one vote. I subtracted the selected cutoff from each of the four model scores, averaged the differences and reported TV playback if the average was positive.

The choice of model mattered. On G.711, the four individual fits labeled between 15 and 41 of the same 61 gunshot clips as TV playback. The test cannot separate microphone, source and environment effects. The clips share recording sessions and some share speakers.

## Where the recordings came from

- [Kabealo et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10114508/) recorded gunshots at an outdoor range. I used all 61 clips from a single phone, the Galaxy S9 Evans, across 34 recording IDs. The [manifest](../data/range.csv) gives the file names, byte ranges in the [Zenodo archive](https://zenodo.org/records/7004819), first shot positions at 16 kHz and checksums. The stop byte is exclusive.
- [Deeply](https://www.openslr.org/99/) provides a public sample of human vocalizations. I used all 51 clips labeled screaming from 31 contributors. These are crowdsourced vocalizations. I have no evidence that they came from emergencies. The sample has a CC BY-NC-ND 4.0 license. The audio stays on the local machine.
- [LibriSpeech](https://www.openslr.org/12) supplied 112 different speech excerpts from the earlier check set. The training speakers never appear in this set.

I centered two seconds on the first labeled shot or the middle of the scream. I padded short ends with silence. I set the background 6 dB below the speech. I added no room response. These are constructed telephone mixes.

I checked public data repositories and papers for a source recording, its matching microphone capture and a documented TV playback path. [MIVIA](https://mivia.unisa.it/datasets/audio-analysis/mivia-audio-events/) lists both event types. I found no documented TV pairs there. [ReMASC](https://www.isca-archive.org/interspeech_2019/gong19_interspeech.html) and [ReplayDF](https://huggingface.co/datasets/mueller91/ReplayDF) have physical replays of speech. [EnvSDD](https://envsdd.github.io/) includes generated versions of environmental sounds. None established the pairing needed for this test.

## Separate check with simulated TVs

I applied each of the 33 [TV filters](method.md) to each background and kept the voice fixed. Each comparison uses the same model on both sides. That model excluded the TV brand during training and calibration. Each reference repeats across TV profiles, so the percentages differ from the one-vote results above.

| Codec and event | Comparisons | Reference called TV | Simulation called TV | Simulation scored higher |
|---|---:|---:|---:|---:|
| G.711 gunshot | 2,013 | 50.4% | 86.5% | 96.4% |
| G.711 scream | 1,683 | 54.0% | 61.1% | 76.6% |
| AMR-NB gunshot | 2,013 | 22.5% | 70.5% | 94.9% |
| AMR-NB scream | 1,683 | 43.5% | 51.5% | 67.4% |

The model often gave the filtered gunshot a higher score. It still called many direct clips TV playback. A classifier that can rank the two members of a pair can make poor decisions when it hears only one clip.

## Repeat the test

Run `make external` after `make setup`. This builds the earlier model inputs and adds about 2.5 GB of cached external audio and frames. With those files and cutoffs cached, use `make external-score`. A second implementation checks all 7,616 mixes with PyTorch.

[Plan](external-plan.md) · [All counts and rates](../results/external.csv) · [Audio input to Decision](audio-decision.md)

## Score documented physical pairs

After `make external`, put the recordings and a CSV in a local folder. Keep the audio outside Git. Use one row for each event and TV. The fields are shown below.

```csv
pair,event,direct,replay,brand,model,provenance
```

Use a unique pair ID and either `Gunshot` or `Screaming`. Give paths relative to the CSV. Supply a source or recording log that ties the direct recording to the same event played through the named TV. Verify that link before running the test. Use aligned background-only files with the same event at the center. The program adds the same speech to both. It cannot authenticate the source or align the pair for you.

Run `make physical-pairs PAIRS=/path/to/pairs.csv`. Use the brand spelling in [profiles.csv](../data/profiles.csv) for a known brand. The scorer uses that brand's held-out fit. For a new brand it averages the four margins. It writes per-pair decisions, scores relative to the threshold and ranking to `cache/physical/physical_pairs.csv`. No physical results are included in this report.
