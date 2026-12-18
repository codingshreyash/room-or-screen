# Can a small neural network reduce false alarms?

**It reduced false alarms on G.711, but it missed more scream replays on both large tests.** I repeated the training twice with different random seeds. The same tradeoff appeared each time.

A false alarm means the model labeled a clip as a TV replay when I had added no TV filter. Detection measures how often it recognized a simulated replay. I wanted fewer false alarms for both sounds while keeping at least as many detections for each.

## G.711 µ-law

I compared the network with layer 7 and with the earlier linear classifier on layers 2, 3 and 6. Both three-layer classifiers used the same rule to choose their cutoffs from training data. The arrows go from layer 7 to the network.

| Recordings per sound | Sound | False alarms | Replay detection |
|---|---|---:|---:|
| 192 | Gunshot | 54.1% → 49.7% | 80.4% → 83.1% |
| 192 | Scream | 55.6% → 47.2% | 74.4% → 73.0% |
| 128 | Gunshot | 61.2% → 50.8% | 84.0% → 84.9% |
| 128 | Scream | 64.0% → 57.8% | 81.1% → 77.1% |
| 40 new | Gunshot | 59.3% → 54.1% | 85.6% → 86.0% |
| 40 new | Scream | 50.5% → 48.9% | 72.7% → 79.8% |

The network caught 88 fewer scream replays than layer 7 on the first set and 170 fewer on the second. On the second set, scream detection fell in all four groups of held-out TV brands.

The main run met all four goals on the 80 new recordings. Neither repeat did. On the new screams, the repeats gave false alarm rates of 54.6% and 52.7%, both above layer 7 at 50.5%.

### Did the hidden layer help?

This comparison changes the classifier while keeping the same inputs. Each cell gives the rate for the combined linear classifier followed by the rate for the network.

| Recordings per sound | Sound | False alarms | Replay detection |
|---|---|---:|---:|
| 192 | Gunshot | 54.1% → 49.7% | 84.2% → 83.1% |
| 192 | Scream | 53.6% → 47.2% | 75.8% → 73.0% |
| 128 | Gunshot | 58.0% → 50.8% | 86.7% → 84.9% |
| 128 | Scream | 60.1% → 57.8% | 80.8% → 77.1% |
| 40 new | Gunshot | 58.3% → 54.1% | 87.7% → 86.0% |
| 40 new | Scream | 62.8% → 48.9% | 82.5% → 79.8% |

The network made fewer false alarms and caught fewer replays in every row. It did rank scream replays above reference clips more often. On the largest set, scream AUROC rose from 0.686 to 0.703. That improvement did not carry through to the number of replays caught at the fixed cutoff.

### How certain are the differences?

I resampled speakers and TV brands together 4,000 times, keeping each comparison paired. These are 95% intervals for the change in scream detection, in percentage points. They cover variation in the evaluation sample for the main run. They do not include variation from training.

| Recordings per sound | Against layer 7 | Against the combined linear classifier |
|---|---:|---:|
| 192 | −1.4 (−5.3 to +2.7) | −2.7 (−5.4 to −0.2) |
| 128 | −4.0 (−7.9 to +0.2) | −3.7 (−8.0 to −0.1) |
| 40 new | +7.0 (−2.4 to +17.1) | −2.7 (−7.2 to +1.0) |

On the 80 new recordings all four intervals against layer 7 include zero. The observed gain on that set is too uncertain to establish that it will hold up.

### Could one cutoff change fix it?

I checked this after scoring, using the test labels. On the first set I had to shift the cutoffs by more than −0.2934 to keep gunshot false alarms below layer 7. On the second set the shift had to be at most −0.3504 to keep as many scream detections as layer 7. No single shift met both requirements. This check concerns the main network and the same shift applied to all four cutoffs.

## What happened on another codec?

I passed the same clips through AMR-NB and left the G.711 weights and cutoffs unchanged. On the first set the network met all four goals against layer 7. On the 80 new recordings it caught more replays but gunshot false alarms rose from 30.6% to 41.2% and scream false alarms rose from 37.2% to 46.4%.

## What I tested

- I kept the [encoder and audio simulation](method.md) fixed. The network took 6,144 features from layers 2, 3 and 6. It had one hidden layer with 32 ReLU units, 20% dropout during training and one output. A single cutoff per group served both sounds.
- I used 33 simulated profiles from 19 brands. For each fit I excluded the entire test group of brands from training, epoch selection and calibration. I reused the profiles from the linear experiment. These are simulated TV responses, with no physical TV or phone recordings.
- The first two sets came from the [linear test](fusion.md). The [80 additional event recordings](../data/reserve/sources.csv) and speech excerpts were new. I reused the 40 evaluation speakers and 40 room responses. Each event produced one reference and 33 simulated replays. The same reference gets one score per fit. Rates give each TV profile equal weight.
- I fixed the [test plan](nonlinear-plan.md) before fitting. Seed 347 is the main run. Seeds 348 and 349 check how much the result depends on training randomness. The main fits used 8, 16, 8 and 8 passes through their training data.
- The tables use the lower cutoff from the second linear test, called `conservative` in the files. For the linear classifier on the first set, this is a retrospective comparison. The earlier linear report used the original cutoff on that set. The files include both rules.

## Repeat the test

Run `make setup` and then `make nonlinear` on a Mac. It reuses cached encoder features and linear fits when available. Run `make nonlinear-score` to score and verify the saved weights again.

[All rates](../results/nonlinear.csv) · [Paired changes and intervals](../results/nonlinear_changes.csv) · [Counts by brand group](../results/nonlinear_folds.csv) · [Training scores](../results/nonlinear_training.csv) · [Cutoff check using test labels](../results/nonlinear_diagnostic.csv)
