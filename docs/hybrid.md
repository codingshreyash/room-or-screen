# Does it help to use different pooling rules for gunshots and screams?

I used attention for screams. For gunshots I gave more weight to frames where the model’s features rose sharply. On G.711 the main model caught more scream replays and fewer gunshot replays. False alarms barely changed for either sound.

## Main comparison

A false alarm means the classifier marked a clip with no added TV filter as a replay. I required **fewer false alarms for both sounds and at least as many replay detections for each**. I compared each model with a network that gave all 26 frames equal weight. The [test plan](hybrid-plan.md) fixed the main run at seed 347 with the `preserve` cutoff rule.

| Codec | Pooling | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---|---:|---:|---:|---:|
| G.711 | Equal weights | 42.29% | 81.19% | 47.36% | 72.40% |
| G.711 | Attention for both | 40.88% | 80.00% | 44.49% | 70.81% |
| G.711 | Transients for gunshots, attention for screams | 42.48% | 80.49% | 47.37% | 73.53% |
| AMR-NB | Equal weights | 24.30% | 60.90% | 29.70% | 54.80% |
| AMR-NB | Attention for both | 24.88% | 62.72% | 30.65% | 56.51% |
| AMR-NB | Transients for gunshots, attention for screams | 26.39% | 65.92% | 34.21% | 60.28% |

On G.711, the main model made 44 more gunshot false alarms and one more scream false alarm than equal weighting. It missed 161 more gunshot replays and caught 263 more scream replays. These are differences across 23,166 comparisons per sound.

On AMR-NB it caught 686 more gunshot replays and 749 more scream replays. It made 286 more gunshot false alarms and 617 more scream false alarms across 13,662 comparisons per sound.

I tested two strengths of transient pooling, three seeds and two cutoff rules. **None of the 12 combinations passed on the pooled recordings for either codec.** None passed against the previous attention model or temporal CNN either. Giving gunshots equal weights and screams attention also failed all six pooled comparisons on each codec.

Against equal weighting, neither transient model passed on any single set. That covers 84 comparisons on G.711 and 60 on AMR-NB. These comparisons reuse clips and models.

## Did stronger transient weighting help?

I kept attention for screams and varied the share of gunshot weight assigned to sudden increases. These are the G.711 results for seed 347. Each row comes from a separate training run.

| Gunshot weight on increases | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| None | 41.29% | 79.94% | 44.15% | 70.96% |
| Half | 42.48% | 80.49% | 47.37% | 73.53% |
| All | 44.35% | 81.25% | 49.25% | 74.90% |

Putting all the gunshot weight on sudden increases raised all four rates compared with equal weighting. The two paths share most of their network and one cutoff. Changing the gunshot rule can change the result for screams too.

I repeated the main comparison with two more seeds. The table gives changes from equal weighting for both sounds in percentage points. Parentheses give 95% intervals for the first run. All four intervals include zero.

| Seed | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| 347 | +0.19 (−2.05 to +2.70) | −0.69 (−1.92 to +0.60) | +0.004 (−3.05 to +3.52) | +1.14 (−1.20 to +4.18) |
| 348 | +6.02 | +2.63 | +5.17 | +5.04 |
| 349 | −2.31 | −3.32 | +2.55 | +2.76 |

## What if we keep replay detection fixed?

I used the G.711 test labels to find the highest common adjustment to the replay cutoff that kept both detection rates at or above the equal-weight model’s rates. In the main run, false alarms rose to 43.78% for gunshots and 48.69% for screams.

Then I gave each sound its own adjustment. This let me match the number of replays caught for each sound exactly. These are the resulting G.711 false alarm rates. The half-weight model assigns half the gunshot weight to sudden increases.

| Seed | Gunshots, equal | Gunshots, half | Screams, equal | Screams, half |
|---|---:|---:|---:|---:|
| 347 | 42.29% | 43.78% | 47.36% | 45.42% |
| 348 | 40.99% | 42.37% | 47.85% | 44.25% |
| 349 | 40.38% | 42.77% | 46.22% | 45.58% |

The same pattern held for all three versions and all three seeds. Scream false alarms fell in all nine comparisons. Gunshot false alarms rose in all nine. At matched detection, emphasizing sudden increases made gunshot false alarms worse than giving gunshots equal weights in all six direct comparisons.

As an additional check, I tried separate adjustments on AMR-NB. In the main run, keeping all the extra replays caught left no room to reduce false alarms. When I required only the original detection counts, gunshot false alarms fell from 24.30% to 22.27% and scream false alarms fell from 29.70% to 29.56%. Both rates fell in two of the three runs with half the weight on increases.

All these adjustments use test labels. They show what was possible on these particular recordings. They do not give us a cutoff we can select ahead of time.

## How often did the model choose the correct sound?

The sound classifier had two choices. Every clip contained a gunshot or a scream mixed with speech. The table shows how often it selected the intended pooling rule.

| Codec | Sound | References | Replays |
|---|---|---:|---:|
| G.711 | Gunshot | 93.52% | 93.72% |
| G.711 | Scream | 91.42% | 89.35% |
| AMR-NB | Gunshot | 95.90% | 96.92% |
| AMR-NB | Scream | 84.65% | 80.89% |

I repeated the test with the correct sound type and the same replay cutoff. In the main G.711 run this changed the decision for 0.46% of gunshot references and 0.58% of scream references. It changed the decision for 0.30% of gunshot replays and 0.35% of scream replays. Gunshot false alarms went from 42.48% to 42.62% and scream false alarms went from 47.37% to 47.44%. None of the pooled runs passed on either codec even with the correct sound type.

## Did the scores separate the two kinds of clips?

I checked how often the model gave a higher replay score to a simulated replay than to a randomly chosen reference. I calculated the area under the ROC curve for each TV profile and averaged over profiles. For G.711 gunshots in the first run, this fell from 0.788 with no transient weighting to 0.777 with half and 0.768 with all. The order was the same in both repeats. I would keep equal weights for gunshots in the next experiment.

## How I chose the pooling rule

I used layers 2, 3 and 6 of the frozen Nemotron ASR encoder. Each two-second clip produced 26 frames. A small neural network reduced each frame to 32 features.

- For a scream, the network learned one [attention weight](attention.md) per frame.
- For a gunshot, I looked for sudden increases in the features. I ignored decreases, squared the increases and summed them across features. I gave the first frame no increase because it had no preceding frame. If no feature increased, I gave all frames equal weight.

In the main model I assigned half the total gunshot weight in proportion to these increases. I spread the other half evenly over all 26 frames. I also trained versions that assigned all or none of the weight to increases. All three versions used the same rule for screams.

During training I used the known sound type. During validation and testing a logistic regression classifier chose the rule for each clip. Its inputs were the means and standard deviations of all three ASR layers. I trained it on the same subset of speakers and TV profiles as the replay network. Each clip had to be classified on its own. A reference and its replay could go through different rules.

I used the resulting weights to calculate the mean and standard deviation of the 32 features. One shared output layer produced a replay score. For each fit I selected the training duration and one replay cutoff for both sounds using held-out training speakers. The main cutoff rule, `preserve`, aims to retain the layer 7 detection counts on those speakers.

## What the test covers

The seven G.711 µ-law sets contain 702 recordings of each sound. Five sets also have AMR-NB versions, with 414 recordings per sound. I used the G.711 models and cutoffs on both codecs. For each recording I compared one reference with 33 simulated TV replays from 19 brands. I divided the brands into four groups. For each group I excluded all its brands from training, scaling and cutoff selection.

Each recording and profile had equal weight. A reference score repeats for all profiles in the same group. The 23,166 G.711 comparisons and 13,662 AMR-NB comparisons per sound share recordings. I used 4,000 paired resamples of speakers and brands for the 95% intervals. They describe variation for these fitted models.

I reused the benchmark from earlier experiments. The [TV filters](method.md) use measured frequency responses. A sudden change could come from the voice in the clip. I have no timing labels to confirm which frames contain the gunshot. This experiment covers two sound types and simulated playback. It cannot establish performance on physical TVs or emergency calls.

## Reproduce the experiment

After `make setup`, run `make hybrid`. It reuses the same 23 GiB frame cache as the earlier experiments. With the inputs and controls cached, run `make hybrid-fit hybrid-score`. To score and verify saved models, run `make hybrid-score`.

The files use `hybrid` for half the gunshot weight assigned to increases, `onset` for all and `flat_gun` for none. Each uses attention for screams. A `_known` suffix marks a diagnostic that supplies the true sound type. Pooled changes use equal weighting for both sounds (`pointwise`) as the baseline at the same seed and cutoff rule. The brand tables show how often the main model changed its replay decision when given the correct sound type.

[Test plan](hybrid-plan.md) · [Pooled rates and intervals](../results/hybrid_pooled.csv) · [Rates by set](../results/hybrid.csv) · [Rates by brand](../results/hybrid_brands.csv) · [Counts by group](../results/hybrid_folds.csv) · [Sound classification](../results/hybrid_routing.csv) · [Shared cutoff check](../results/hybrid_diagnostic.csv) · [Separate cutoffs on G.711](../results/hybrid_sound_limits.csv) · [Separate cutoffs on AMR-NB](../results/hybrid_amr_sound_limits.csv)
