# Do separate replay thresholds help?

I kept the [frequency model](frequency.md) fixed and changed the score needed to report TV playback. Separate cutoffs reduced false alarms for both sounds on G.711. The model also missed more replays of both sounds.

## What changed on G.711?

A false alarm means the model reported TV playback on a clip with no added TV filter. Each row uses the same 702 recordings per sound and 33 simulated TV profiles. That gives 23,166 comparisons per sound. The same reference clip counts once for each profile.

| Cutoff rule, seed 347 | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| One shared cutoff | 42.47% | 81.74% | 46.42% | 72.71% |
| Separate cutoffs | 42.39% | 81.65% | 44.46% | 71.37% |
| Two cutoffs chosen together | 42.43% | 81.69% | 44.46% | 71.38% |

Compared with one shared cutoff, separate cutoffs prevented 455 scream false alarms and missed 312 more scream replays. Scream detection fell on 18 of the 19 held-out brands.

The model made 19 fewer gunshot false alarms and missed 22 more gunshot replays. **The gunshot cutoff stayed the same in all 12 fits.** The sound classifier labeled all 41 of those cases as screams, so the higher scream cutoff changed the decision.

| Change from the shared cutoff | False alarms in percentage points (95% interval) | Detection in percentage points (95% interval) |
|---|---:|---:|
| Gunshots | −0.08 (−0.25 to 0.00) | −0.09 (−0.18 to −0.02) |
| Screams | −1.96 (−2.82 to −1.21) | −1.35 (−1.83 to −0.73) |

I used 4,000 paired resamples of speakers and TV brands. The intervals hold the fitted models fixed.

## How I chose the cutoffs

I used the same 26 frames from layers 2, 3 and 6. The model uses four frequency bands for gunshots and attention for screams. It predicts the sound separately for each clip. That prediction selects both the frame weights and the cutoff.

I split the 24 training speakers into four groups. Each speaker supplied calibration scores from a model trained without that group. I used G.711 only. For each of four groups of test brands, I excluded all brands in that group from training and calibration. I fixed the cutoffs before scoring the test clips.

The [test plan](thresholds-plan.md) required fewer false alarms for both sounds and at least as many replay detections for each as a network that weighted every frame equally. Its training detection counts set the two targets.

- I chose **separate cutoffs** for gunshots and screams. For each labeled training sound, I took the highest midpoint between replay scores that kept its target. The shared rule used the lower of these two cutoffs.
- I also tried **joint selection** to account for sound classification errors. I required both detection targets and minimized the larger increase in false alarms across the two sounds.

With predicted sound types, separate cutoffs met both training targets in 8 of 12 fits. Joint selection met them in all 12. Neither method met all four test goals in any run. In the main run the separate rule made 23 more gunshot false alarms and missed 239 more scream replays than the equal-weight network.

## Did the result repeat?

I tested seeds 347, 348 and 349 on seven G.711 sets and kept the same models and cutoffs for five AMR-NB sets. Compared with one shared cutoff, both methods caught fewer scream replays in every run on each codec. On AMR-NB, separate cutoffs prevented 233 scream false alarms and missed 201 more scream replays in the main run, across 13,662 comparisons.

These [TV simulations](method.md) reuse recordings and profiles from earlier experiments. The results cannot establish performance on physical TVs or emergency calls.

## Reproduce the test

Run `make thresholds` after `make setup`. The frame cache uses about 23 GiB. With cached models and scores, run `make thresholds-fit thresholds-report`. To recompute and verify the scores first, include `thresholds-score` between those two targets.

In the tables, `equal` is the equal-weight network. The frequency model uses either the original layer 7 target (`original`) or the equal-weight targets (`shared`, `separate` and `joint`).

[Training cutoffs](../results/thresholds_training.csv) · [Combined results](../results/thresholds_pooled.csv) · [Paired changes](../results/thresholds_changes.csv) · [By set](../results/thresholds.csv) · [By brand](../results/thresholds_brands.csv)
