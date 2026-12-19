# Can frequency bands help detect gunshot replays?

I used four frequency bands to weight gunshot frames and learned attention to weight scream frames. In the main G.711 run, the model made fewer false alarms for both sounds. It also missed more replays of both. The improvement in false alarms did not repeat consistently.

## Main results

A false alarm means the model reported TV playback on a reference clip with no added TV filter. I required fewer false alarms for both sounds and at least as many replay detections for each. The [test plan](frequency-plan.md) specified seed 347, G.711 and the original cutoff rule called `preserve`.

The first row gives all frames equal weight. Every other row uses attention for screams. In the main model, half the gunshot weight comes from the spectral amplitude of each frequency band over time. The other half is spread evenly across the clip.

| Model | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| Equal weights for both sounds | 42.29% | 81.19% | 47.36% | 72.40% |
| Transient pooling for gunshots | 42.48% | 80.49% | 47.37% | 73.53% |
| Equal weights for gunshots | 41.29% | 79.94% | 44.15% | 70.96% |
| One band, half weight | 40.59% | 79.55% | 45.14% | 71.75% |
| Four bands, half weight | 41.41% | 80.73% | 45.42% | 71.92% |
| Four bands, full weight | 43.51% | 81.08% | 48.63% | 74.34% |

Compared with equal weighting for both sounds, the four-band model made 202 fewer gunshot false alarms and 450 fewer scream false alarms. It missed 107 more gunshot replays and 111 more scream replays across 23,166 comparisons per sound. Replay detection fell for gunshots on 5 of 19 brands and for screams on 9 of 19.

**Did the frequency split help?** Compared with one band at the same weighting strength, four bands caught more replays and made more false alarms for both sounds. This happened in all three G.711 runs with the main cutoff rule.

## Did the result repeat?

I tested two strengths of four-band pooling, three seeds and two cutoff rules. None of the 12 combinations met all four goals on the pooled sets for either codec. This held against each of the four comparison models in the table. Using the correct sound type to choose the pooling rule also failed to meet all four goals against equal weighting.

Against equal weighting, the four-band models passed on 0 of 84 individual G.711 comparisons and 1 of 60 AMR-NB comparisons. These comparisons reuse clips and models.

The table gives changes in percentage points for the half-weight model relative to equal weights on G.711. Parentheses give 95% intervals for the main run. Both detection intervals include zero, so the data are consistent with a small loss or gain.

| Seed | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| 347 | −0.87 (−2.26 to +0.64) | −0.46 (−1.97 to +1.38) | −1.94 (−3.57 to −0.21) | −0.48 (−1.55 to +0.82) |
| 348 | +1.77 | +1.04 | +1.67 | +1.99 |
| 349 | −1.17 | −0.91 | +2.14 | +3.21 |

## AMR-NB

I kept the G.711 models and cutoffs. On the main run, the four-band model caught 435 more gunshot replays and 475 more scream replays than equal weighting. It made 193 more gunshot false alarms and 380 more scream false alarms across 13,662 comparisons per sound.

| Model | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| Equal weights for both sounds | 24.30% | 60.90% | 29.70% | 54.80% |
| Transient pooling for gunshots | 26.39% | 65.92% | 34.21% | 60.28% |
| Equal weights for gunshots | 25.33% | 62.78% | 30.11% | 56.35% |
| One band, half weight | 22.68% | 61.56% | 30.53% | 56.15% |
| Four bands, half weight | 25.71% | 64.08% | 32.48% | 58.28% |
| Four bands, full weight | 25.96% | 65.26% | 35.27% | 61.31% |

## Can a different cutoff preserve detection?

I used G.711 test labels to find the highest common cutoff adjustment that kept both detection rates. The main run passed. Gunshot false alarms fell from 42.29% to 42.20% and scream false alarms fell from 47.36% to 46.13%. The classifier caught four more gunshot replays and the same number of scream replays. Neither repeat passed.

I also adjusted the cutoff separately for each sound to match both detection counts exactly. The half-weight model lowered both false alarm rates in two of three G.711 runs and one of three AMR-NB runs. These checks used the test labels. They show what the scores could separate when the answers were already available.

## Can we choose that cutoff using training data?

I added one check after seeing the main results. The original cutoff rule uses the training replay counts from layer 7. For this check I used the counts from the equal-weight network instead. For each group of TV brands I used predictions on held-out training speakers to choose the highest common cutoff that kept both counts. I applied that cutoff to both codecs.

| Main G.711 run | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| Equal weights | 42.29% | 81.19% | 47.36% | 72.40% |
| Four bands, revised cutoff | 42.47% | 81.74% | 46.42% | 72.71% |

The revised cutoff caught more replays of both sounds in all three seeds on both codecs. Gunshot false alarms rose in every run. In the main G.711 run that meant 42 more gunshot false alarms and 218 fewer scream false alarms across 23,166 comparisons per sound.

[Training cutoffs](../results/frequency_cutoffs.csv) · [Results with the revised cutoff](../results/frequency_calibration.csv)

## How I used frequency

I used the [same sound classifier](hybrid.md) and the same 26 frames from layers 2, 3 and 6 of the frozen Nemotron ASR encoder. I measured frequency on the decoded telephone mix. The encoder’s hidden features have no frequency labels.

For each frame I took an 80 ms window of the mix. I centered the windows 80 ms apart, reflected the signal at the ends and applied a Hann window. I measured the square root of the summed spectral power in each band.

| Band | Frequency range |
|---|---:|
| 1 | 300 to 700 Hz |
| 2 | 700 to 1,300 Hz |
| 3 | 1,300 to 2,100 Hz |
| 4 | 2,100 to 3,400 Hz |

Each band includes its lower limit and excludes its upper limit. For each band I divided each frame’s value by the sum over all 26 frames. A silent band got equal weights. This measures when each band is loud within the clip. It discards the overall level of that band.

The network learns 32 features per frame. For gunshots, I gave each band a group of eight features. Each group used its band’s weights to calculate the mean and standard deviation across frames. In the main model, half the weight came from the band and half was spread equally over the clip. I also trained a version with all the weight from the band. The broadband control used one set of weights from the full telephone band, mixed equally with uniform weights.

For screams I kept learned attention. I trained with the known sound type. At validation and test time the classifier chose the pooling rule for each clip independently. Both paths shared one replay classifier and one cutoff per fit. Changes to the gunshot path can therefore affect scream scores.

## Test conditions

I trained on G.711 µ-law. I used held-out training speakers to select the training duration and replay cutoff. I tested each recording with 33 simulated TV profiles from 19 brands. I split the brands into four groups and excluded each test group from training, normalization and cutoff selection for its fit. I used the same models and cutoffs on AMR-NB.

The seven G.711 sets contain 702 recordings per sound. Five sets also have AMR-NB versions, with 414 recordings per sound. Each recording and TV profile had equal weight. Each reference score repeats for all profiles in its group. I estimated 95% intervals from 4,000 paired resamples of speakers and brands.

I reused the recordings and [TV simulations](method.md) from earlier experiments. Speech and background sounds share the same frequency bands. A high weight can come from either. This test cannot establish performance on physical TVs or live calls.

## Reproduce the experiment

Run `make frequency` after `make setup`. It uses the existing 23 GiB frame cache and adds about 31 MiB for the frequency measurements. With the inputs and controls cached, use `make frequency-fit frequency-score`. To verify the saved models and regenerate the tables, run `make frequency-score frequency-calibration`.

I rebuilt the first, middle and last group of clips from each set and codec. For these 1,242 clips, I checked the frequency measurements with an independent PyTorch transform and reran the ASR encoder to check the cached frames. Run `make frequency-check` to repeat that check.

The tables use `frequency` for half weight from four bands, `full_band` for full weight from four bands and `broadband` for the single-band control. The `_known` rows give the model the correct sound type. Changes in the pooled table use equal weights for both sounds (`pointwise`) as the baseline. The other comparisons name the baseline in each row.

[Test plan](frequency-plan.md) · [Pooled rates and intervals](../results/frequency_pooled.csv) · [Control comparisons](../results/frequency_comparisons.csv) · [Rates by set](../results/frequency.csv) · [Rates by brand](../results/frequency_brands.csv) · [Counts by group](../results/frequency_folds.csv) · [Sound classification](../results/frequency_routing.csv) · [Shared cutoff check](../results/frequency_diagnostic.csv) · [Separate cutoffs on G.711](../results/frequency_sound_limits.csv) · [Separate cutoffs on AMR-NB](../results/frequency_amr_sound_limits.csv)
