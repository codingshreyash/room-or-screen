# Do layers 2, 3 and 6 work better together?

**They reduced false alarms for both sounds on G.711. They also missed more scream replays.** I tried a second cutoff on new clips. That narrowed the gap to 14 fewer scream detections out of 4,224 comparisons.

I counted a false alarm when the classifier called a clip a TV replay even though I had added no TV filter. I counted a detection when it caught a simulated replay. The goal was to reduce false alarms for each sound while catching at least as many replays of each sound as layer 7.

## First test on G.711 µ-law

I kept the [test plan](fusion-plan.md) fixed for 192 new gunshots and 192 new screams. I mixed the sounds with speech from 32 new speakers and used 32 new room responses. Each row compares the two classifiers on the same audio.

| Sound | False alarms, layer 7 | False alarms, combined | Detection, layer 7 | Detection, combined |
|---|---:|---:|---:|---:|
| Gunshot | 54.1% | 47.0% | 80.4% | 80.8% |
| Scream | 55.6% | 47.2% | 74.4% | 71.4% |

False alarms fell for both sounds in all four groups of held-out brands. Scream detection also fell in all four. The group with LG and Samsung accounted for 150 of the 193 fewer detections. In that group the classifier caught 1,273 of 2,112 scream replays, down from 1,423.

I resampled speakers and brands together 4,000 times. The table gives the change from layer 7 in percentage points and the middle 95% of those estimates. The fitted models stayed fixed.

| Sound | Change in false alarms | Change in detection |
|---|---:|---:|
| Gunshot | −7.1 (−13.5 to −0.7) | +0.4 (−3.9 to +4.6) |
| Scream | −8.4 (−13.8 to −2.9) | −3.0 (−7.0 to +1.6) |

I also averaged the scores of three separate classifiers. This reduced false alarms to 47.4% for gunshots and 46.5% for screams. It caught 80.7% of gunshot replays and 71.1% of scream replays.

## Second test on G.711

After the first test, I chose a rule that made it easier to label a clip as a replay. I set the new cutoff from training speakers before scoring another 128 gunshots and 128 screams. This set used eight other speakers and eight other room responses. The baseline changed because the clips changed.

| Sound | Classifier | False alarms | Detection |
|---|---|---:|---:|
| Gunshot | Layer 7 | 61.2% | 84.0% |
| Gunshot | Combined, first cutoff | 49.9% | 83.2% |
| Gunshot | Combined, lower cutoff | 58.0% | 86.7% |
| Scream | Layer 7 | 64.0% | 81.1% |
| Scream | Combined, first cutoff | 54.9% | 77.2% |
| Scream | Combined, lower cutoff | 60.1% | 80.8% |

At the lower cutoff the classifier caught 3,411 scream replays. Layer 7 caught 3,425. The estimated change was −0.33 percentage points. The 95% interval went from −6.1 to +5.2 points. All four intervals for the lower cutoff include zero. I can't conclude that it will preserve detection on new clips.

## How much does the cutoff matter?

After scoring, I used the answers to find one adjustment per test set that kept at least as many replay detections as layer 7 for **both** sounds. I applied the same adjustment to every group of brands and both sounds within a set.

| Set | Gunshot false alarms | Gunshot detection | Scream false alarms | Scream detection |
|---|---:|---:|---:|---:|
| First | 50.7% | 83.2% | 51.4% | 74.4% |
| Second | 59.3% | 87.1% | 60.3% | 81.1% |

**No single adjustment worked on both sets.** To reduce gunshot false alarms on the first set, the score adjustment had to be greater than −0.4141. To retain scream detections on the second set, it had to be at most −0.4705. These ranges do not overlap. This rules out one uniform shift to the original cutoffs for these clips. Other ways to calibrate the scores remain open.

## Other channels

I used the first set of clips for these checks.

- **AMR-NB** was absent from training. I used the G.711 models and cutoffs unchanged. Gunshot false alarms fell from 39.9% to 34.4% and detection rose from 63.5% to 69.9%. Scream false alarms barely changed, from 39.9% to 39.8%, and detection rose from 60.0% to 63.5%.
- **Filter only** reproduces the 300–3,400 Hz channel from the earlier 82.1% result. That earlier result used 40 gunshots and a classifier trained on uncoded audio. Here I compared two classifiers trained with a mix of codecs. Gunshot false alarms rose from 56.9% to 59.1% and detection rose from 78.5% to 85.2%. Scream false alarms fell from 59.9% to 54.9% and detection stayed near 76.5%.

## How I ran it

I kept the Nemotron ASR encoder fixed. I joined the 2,048 features from each layer and fit one logistic regression to all 6,144 features. I standardized the inputs on the training set and used balanced class weights. I divided the original regularization parameter C of 0.01 by three because the input width tripled.

I reused the [33 simulated TV profiles](../data/profiles.csv) from the earlier layer tests. For each of four fits, I excluded a whole group of brands from fitting and cutoff selection. Each profile has equal weight. Each reference clip has one score per fit, repeated for each TV in that group. The 4,224 comparisons per sound in the second test come from 128 events times 33 profiles. They share the same 128 reference clips.

I scored each training speaker with a classifier that had excluded that speaker. I used those scores to set one cutoff per group of brands, shared by both sounds. I chose the cutoff that retained at least the layer 7 count for each sound on these training scores. For the lower cutoff I resampled training speakers 4,000 times and took the 10th percentile of the resulting cutoffs.

The [first](../data/confirm/) and [second](../data/second/) sets use different event files, speech excerpts, speakers and room responses. Several room responses can come from the same building. See the [method and sources](method.md) for the audio and TV simulation. The experiment cannot establish whether a real emergency sound came from a TV.

## Repeat the test

Run `make setup` and then `make fusion` on a Mac. Allow 22 GB of free space for a fresh run. With the trained models and features in the cache, run `make fusion-score` to recalculate and verify the tables.

- [All comparisons](../results/fusion.csv) include single layers, joint fits and score averages. Filter for `confirm`, `mulaw`, `specialist` and `joint` with `preserve` for the main result. The earlier sets helped select the layers. The two columns starting with `fp_at_` use test labels separately for each sound.
- [First test changes](../results/fusion_changes.csv) and [counts by brand group](../results/fusion_folds.csv) give the intervals and counts.
- [Second test changes](../results/fusion_second.csv) and [counts by brand group](../results/fusion_second_folds.csv) compare both cutoffs.
- [Retrospective adjustments](../results/fusion_diagnostic.csv) use test labels. They have no effect on the fixed results.
