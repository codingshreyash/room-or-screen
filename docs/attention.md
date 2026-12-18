# Does attention help detect TV replay?

The model learned to give some frames more weight. On G.711 this reduced false alarms for both sounds in all three main runs. Each run also missed more replays of at least one sound. I would keep the simpler equal-weight model for the next comparison.

## What changed?

I used all 26 frames from layers 2, 3 and 6 of the frozen Nemotron ASR encoder. The [previous one-frame network](temporal.md) learns 32 features for each frame. It gives each frame equal weight when it calculates the mean and standard deviation of each feature.

I added a small network with 16 hidden units. It scores each frame. A softmax across the 26 frames converts the scores to weights that sum to one. I used the weights for both the mean and standard deviation. I tested two versions.

- **Shared attention** gives each frame one weight for all 32 features.
- **Per-feature attention** lets each feature use its own set of frame weights.

Both started with equal weights. I kept the original initialization of the other layers, the training pairs and the loss. Each classifier scores a single clip.

## Main results

A false alarm means the classifier called an unfiltered reference a TV replay. The [test plan](attention-plan.md) required fewer false alarms for **both** sounds and at least as many replays caught for **each** sound. I used seed 347 and the training cutoff rule called `preserve` for the main comparison.

| Channel | Model | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---|---:|---:|---:|---:|
| G.711 | Equal weights | 42.29% | 81.19% | 47.36% | 72.40% |
| G.711 | Shared attention | 40.88% | 80.00% | 44.49% | 70.81% |
| G.711 | Per-feature attention | 40.81% | 79.78% | 44.35% | 70.74% |
| AMR-NB | Equal weights | 24.30% | 60.90% | 29.70% | 54.80% |
| AMR-NB | Shared attention | 24.88% | 62.72% | 30.65% | 56.51% |
| AMR-NB | Per-feature attention | 24.61% | 62.20% | 30.04% | 55.88% |

On G.711, shared attention made 326 fewer gunshot false alarms and 666 fewer scream false alarms. It missed 276 more gunshot replays and 368 more scream replays. Detection fell for 11 of 19 brands for gunshots and 17 of 19 for screams.

The previous temporal CNN caught 82.07% of gunshot replays and 71.27% of scream replays on G.711. Shared attention made fewer false alarms than that CNN for both sounds, but also caught fewer replays of each.

## How consistent was the result?

These are changes in percentage points from equal weights to shared attention on G.711. Parentheses give 95% intervals for the main run.

| Seed | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| 347 | −1.41 (−2.76 to +0.11) | −1.19 (−2.31 to +0.11) | −2.87 (−4.53 to −1.13) | −1.59 (−2.70 to −0.40) |
| 348 | −0.28 | +0.16 | −3.51 | −2.16 |
| 349 | −1.75 | −1.55 | −1.03 | +0.42 |

I tested two attention models, three seeds and two cutoff rules. None of the 12 combinations met all four conditions on the pooled recordings for either codec. The same conclusion held against the temporal CNN and the earlier classifier trained on clip summaries.

I also checked each set separately against equal weights. None of 84 comparisons passed on G.711. Four of 60 passed on AMR-NB. All four used seed 347 and the second cutoff rule. These comparisons reuse clips and models.

## What if detection must stay the same?

I used the G.711 test labels to find the highest common cutoff adjustment that kept both detection rates at or above the equal-weight model’s rates. In the main run, shared attention raised gunshot false alarms from 42.29% to 42.46% and lowered scream false alarms from 47.36% to 46.90%. Neither attention model reduced both rates in any of the three runs.

I then let each sound have its own adjustment. This matched the exact number of detections for each sound. The table shows false alarms for shared attention.

| Seed | Gunshots, equal | Gunshots, attention | Screams, equal | Screams, attention |
|---|---:|---:|---:|---:|
| 347 | 42.29% | 42.46% | 47.36% | 46.90% |
| 348 | 40.99% | 40.53% | 47.85% | 47.14% |
| 349 | 40.38% | 40.91% | 46.22% | 44.76% |

Scream false alarms fell in all six runs across both attention models. Gunshot false alarms fell in only one. Both checks use answers from the test set. They show what the scores can separate. They cannot tell us which cutoffs to use on new calls.

## Did the weights change decisions?

With equal weights each frame gets 3.85%. In the main G.711 run, the largest shared weight averaged 8.5% to 8.9% across the four groups of clips. The effective number of frames averaged 19.4 to 20.7 out of 26. I calculated it as one divided by the sum of the squared weights.

I replaced the learned weights with equal weights after training and left the cutoff unchanged. The decision changed for 3.3% of gunshot references and 3.6% of scream references. It changed for 2.1% of gunshot replays and 2.7% of scream replays. The weights affected the scores. This test cannot tell us which sound the model used.

## Test conditions

I trained on G.711 µ-law. I chose the training duration and one cutoff for both sounds using held-out training speakers. The `preserve` rule checks each sound against layer 7 on those speakers. It cannot guarantee the same detection rates on the test set. I used the same models and cutoffs for AMR-NB.

The seven G.711 sets contain 702 recordings per sound. Five sets also have AMR-NB audio, with 414 recordings per sound. I tested each recording against 33 simulated TV profiles from 19 brands. For each of four groups I excluded its brands from training, normalization and cutoff selection.

Each recording and profile has equal weight. The same reference score repeats across the profiles in its group. The 23,166 G.711 comparisons per sound therefore share recordings. I used 4,000 paired resamples of speakers and brands to calculate the intervals for the fitted models.

I reused this benchmark from earlier experiments. The [simulation](method.md) uses measured TV frequency responses. I have no paired recordings from physical TVs or real emergency calls in this test.

## Reproduce the experiment

Run `make attention` after `make setup`. The frame cache uses about 23 GiB in addition to earlier inputs. With the inputs and control models cached, run `make attention-fit attention-score`. To score saved models and verify the results independently with PyTorch, run `make attention-score`.

The tables call equal weights `pointwise`, shared attention `attention` and per-feature attention `channelwise`. The suffix `_equal` marks a model trained with attention and tested with equal weights. The pooled changes use `pointwise` at the same seed and cutoff rule. The brand tables show how often the decision changed when I disabled shared attention.

[Pooled rates and intervals](../results/attention_pooled.csv) · [Rates by set](../results/attention.csv) · [Rates by brand](../results/attention_brands.csv) · [Counts by group](../results/attention_folds.csv) · [Frame weights](../results/attention_weights.csv) · [Shared cutoff check](../results/attention_diagnostic.csv) · [Separate cutoff check](../results/attention_sound_limits.csv)
