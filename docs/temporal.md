# Can frame order help detect TV replays?

I trained a small convolutional neural network (CNN) to compare neighboring frames. At the main cutoff, all three G.711 runs produced fewer false alarms for both sounds. All three missed more scream replays. One run caught more gunshot replays.

## Main results

A false alarm means the model reported TV playback on a reference clip with no added TV filter. I used seed 347 and the cutoff rule called `preserve`. The baseline used the same encoder layers and training losses as the CNN. It summarized each clip before learning to detect replays.

| Channel | Sound | False alarms, baseline | False alarms, CNN | Replays caught, baseline | Replays caught, CNN |
|---|---|---:|---:|---:|---:|
| G.711 | Gunshot | 48.7% | 44.1% | 82.4% | 82.1% |
| G.711 | Scream | 54.7% | 46.9% | 77.5% | 71.3% |
| AMR-NB | Gunshot | 41.6% | 27.0% | 77.1% | 65.0% |
| AMR-NB | Scream | 54.5% | 33.7% | 75.7% | 57.1% |

I required fewer false alarms for both sounds and at least as many detections for each. None of the six combinations of seed and cutoff rule passed on pooled G.711 audio. None passed on AMR-NB.

The same test failed on all 42 individual G.711 comparisons and all 30 AMR-NB comparisons against the baseline. These comparisons reuse models and clips. On the pooled data, no run met all four conditions against the [previous adversarial model](separate.md) or the one-frame control either.

In the main run, the CNN missed 78 more gunshot replays and 1,449 more scream replays out of 23,166 G.711 comparisons per sound. It caught fewer scream replays on all 19 brands. The repeats showed a loss on 17 and 14 brands.

The table gives G.711 changes in percentage points, calculated before rounding. Parentheses show 95% intervals for the main run.

| Seed | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| 347 | −4.6 (−8.1 to −1.4) | −0.3 (−2.5 to +1.6) | −7.8 (−10.6 to −5.1) | −6.3 (−7.9 to −4.6) |
| 348 | −7.1 | −2.1 | −3.8 | −3.2 |
| 349 | −2.1 | +1.4 | −3.0 | −3.3 |

## What if I require the same replay detection?

I used the G.711 test labels to find the highest cutoff adjustment that would keep both detection rates. In the main run, gunshot false alarms rose from 48.7% to 52.0% and scream false alarms rose from 54.7% to 55.0%. Neither repeat reduced both rates.

I then gave each sound its own adjustment. This let me match the baseline’s exact number of detections for each sound. Here are the resulting false alarm rates.

| Seed | Gunshot baseline | Gunshot CNN | Scream baseline | Scream CNN |
|---|---:|---:|---:|---:|
| 347 | 48.7% | 44.6% | 54.7% | 55.0% |
| 348 | 49.7% | 46.4% | 53.7% | 54.3% |
| 349 | 47.2% | 42.8% | 52.0% | 53.8% |

Gunshot false alarms fell in every run. Scream false alarms rose in every run. These cutoffs require the true sound and replay labels. I used them only to check how well the scores separated the clips.

## Did the order of the frames matter?

When I shuffled the frames in the main G.711 run, the CNN changed its decision on 2.5% of gunshot references and 2.4% of scream references. It changed its decision on 1.8% of replays for each sound.

At matched gunshot detection, the network that processed each frame separately also made fewer false alarms than the baseline in all three runs. In the main run, its false alarm rate was 44.4%, compared with 44.6% for the CNN and 48.7% for the baseline. The improvement on gunshots did not require the replay classifier to combine neighboring frames.

I also checked how often a replay scored above a reference for the same TV. This measure, AUROC, uses all score cutoffs. The one-frame model scored slightly higher than the CNN for both sounds in all three runs on both codecs. The table shows the main G.711 run.

| Model | Gunshot AUROC | Scream AUROC |
|---|---:|---:|
| Clip summaries | 0.770 | 0.688 |
| Temporal CNN | 0.780 | 0.687 |
| Same CNN after shuffling | 0.780 | 0.688 |
| One-frame control | 0.786 | 0.695 |

## What changed

The [earlier network](contrastive.md) saw a mean and standard deviation for each encoder feature. This time I kept the 26 valid frames from each two-second clip. Each frame contains 1,024 values from each of layers 2, 3 and 6 of the frozen Nemotron ASR encoder. I checked that the frame means and standard deviations reproduced the earlier inputs.

I reduced each frame to 32 channels. Two one-dimensional convolutions each looked at three consecutive frames. With both layers, a unit can use up to five neighboring encoder frames. I added the projected input back to the second convolution and applied ReLU. I then took the mean and standard deviation over time. A final linear layer gave one replay score. The CNN has 104,609 trainable parameters.

I kept the same [matched pair loss](contrastive.md), training data and cutoff rules. I fitted the feature scales on training frames only. For each group of held-out brands, I selected the epoch and cutoff using four groups of training speakers. Both sounds shared one cutoff. Each model heard one clip at a time. I scored AMR-NB with the G.711 models and cutoffs.

I used two controls to test the role of timing.

- I trained a second network with one-frame kernels. It can learn which frames matter but cannot use their order.
- I shuffled the encoded frames of each event and ran the original CNN again with unchanged weights and cutoffs. I used the same permutation for the reference and all its TV variants. The frozen ASR encoder had already processed the audio in order.

## Scope

I reused the [seven G.711 sets and five AMR-NB sets](separate.md). Each sound had 702 G.711 recordings and 414 AMR-NB recordings. Each recording had a reference with no added TV filter and 33 simulated replays. The 33 TV profiles came from 19 brands. Each fit excluded all brands in its test group from training and calibration.

Each profile had equal weight. Each reference score repeats for all profiles in the same group. The 23,166 G.711 replays per sound share 702 source recordings. I used 4,000 paired resamples of speakers and TV brands for the 95% intervals. These describe variation for the fitted models.

This is an exploratory comparison. I’ve used the recordings and TV profiles in earlier tests. The [simulation](method.md) uses measured TV frequency responses. It cannot establish how the network would perform with a physical TV or a live call.

## Reproduce the experiment

After `make setup`, run `make temporal`. It stores about 23 GiB of frame data in `cache/temporal/` in addition to the earlier inputs and model files. To score and verify cached models, use `make temporal-score`.

The files call the original model `contrastive`, the new CNN `temporal` and the one-frame control `pointwise`. The `shuffled` rows use the CNN after a frame shuffle. The `g50s10` rows use the earlier network with separate recording penalties. The pooled changes are relative to the contrastive network at the same seed and cutoff rule.

[Test plan](temporal-plan.md) · [Pooled rates and intervals](../results/temporal_pooled.csv) · [Rates by set](../results/temporal.csv) · [Rates by brand](../results/temporal_brands.csv) · [Counts by group](../results/temporal_folds.csv) · [Shared cutoff check](../results/temporal_diagnostic.csv) · [Separate cutoff check](../results/temporal_sound_limits.csv)
