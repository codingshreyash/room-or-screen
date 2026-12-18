# Does each sound need a different recording penalty?

I used a stronger penalty for identifying a gunshot recording and a weaker one for identifying a scream recording. I got fewer false alarms for both sounds. I also missed more TV replays of both sounds. This happened in all three runs on G.711.

## G.711 results

The first table uses the main run and cutoff from the [test plan](separate-plan.md). A false alarm means the network reported TV playback when the clip had no added TV filter.

| Gunshot penalty | Scream penalty | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 48.7% | 82.4% | 54.7% | 77.5% |
| 0.1 | 0.1 | 48.3% | 81.8% | 51.1% | 75.7% |
| 0.5 | 0.5 | 42.6% | 78.4% | 47.0% | 71.8% |
| **0.5** | **0.1** | **43.9%** | **78.9%** | **45.6%** | **71.2%** |

The main setting missed 811 more gunshot replays and 1,465 more scream replays than the network with no recording penalty. Both false alarms and replay detection fell in each of the four groups of held-out TV brands.

The next table shows changes in percentage points against the network with no penalty. Negative values mean fewer false alarms or fewer replays caught. The range in parentheses is the 95% interval for the main run.

| Seed | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| 347 | −4.7 (−6.9 to −2.7) | −3.5 (−5.6 to −1.2) | −9.1 (−11.1 to −7.0) | −6.3 (−8.6 to −3.7) |
| 348 | −5.2 | −2.8 | −5.8 | −3.5 |
| 349 | −0.1 | −0.8 | −2.3 | −1.8 |

## Did any setting meet the goal?

I tried six unequal penalty pairs, three seeds and two rules for choosing the cutoff. In each comparison I required fewer false alarms and at least as many replay detections for each sound.

None of the 36 settings passed on the pooled G.711 recordings. None passed on AMR-NB either. I also compared each setting with each of the two equal penalties. No setting passed against either one on the pooled data.

On individual sets, three of 252 G.711 comparisons passed against the network with no penalty. All three were on the same 44 clips. Two of 180 AMR-NB comparisons passed. No result repeated across all three seeds. These comparisons share clips and models.

## Did the network still recognize individual recordings?

I changed the foreground speaker and room, then tried to match the same recording using the network’s hidden activations. With penalties of 0.5 and 0.1, gunshots were harder to match in all nine comparisons across three sets and three seeds. Screams were harder to match in four of nine.

On the largest swap test, I had 60 candidates of the same sound. In the main run, gunshot matches fell from 7.4% to 5.7% and scream matches fell from 9.3% to 7.2%. Yet when I swapped just the scream for another scream, the replay decision changed more often, up from 38.2% to 41.3%. Making the recording harder to identify did not reliably make the replay decision less sensitive to it.

## Could changing the cutoff recover the missed replays?

I used the G.711 test labels to find the highest common cutoff adjustment that would preserve both detection rates. None of the 18 combinations of penalties and seeds also lowered both false alarm rates.

I then let the cutoff depend on the true sound. In the main run, at the original replay detection rates, gunshot false alarms rose from 48.7% to 50.2% and scream false alarms fell from 54.7% to 53.9%.

Only one of 18 combinations reduced both rates in this [extra check](../results/separate_sound_limits.csv). With no gunshot penalty and a scream penalty of 0.5, seed 348 reduced false alarms by 0.35 points for gunshots and 0.06 points for screams. Neither repeat did this. I needed the true sound and replay labels to choose these cutoffs.

## How I ran the test

I kept the [matched pair network](contrastive.md) and the outputs of layers 2, 3 and 6 of the frozen Nemotron ASR encoder. I used 60 training recordings of each sound. I mixed each one with speech in three rooms. Each mix had a reference without a TV filter and four simulated replays.

The [previous recording classifier](adversarial.md) already limited each guess to recordings of the same sound. This time I gave each sound a separate classifier, optimizer and penalty. I trained each classifier to identify the recording, then reversed its gradient into the 32 shared hidden units. A strength of zero turned off that penalty. Both sounds still contributed to the replay task. At test time I discarded the two recording classifiers. The replay network scored a single clip with no sound label.

I grouped 33 TV profiles from 19 brands into four groups. For each group, I excluded all its brands from fitting and cutoff selection. I used held-out training speakers to select the epoch and one cutoff for both sounds. I used the same models and cutoffs on AMR-NB.

The [test plan](separate-plan.md) sets the main comparison before training. I reused seven G.711 sets with 702 different recordings per sound and 56 foreground speakers. Five sets also had AMR-NB audio, with 414 recordings per sound. Each TV profile and recording had equal weight. The same reference score repeats for all profiles within a group. The 23,166 G.711 replay comparisons per sound share 702 recordings.

I used 4,000 paired resamples of speakers and TV brands for the 95% intervals. These intervals apply to the fitted models. I evaluated the same recordings in earlier studies, so the results are exploratory. All TV profiles are [simulations based on measured frequency responses](method.md).

## Repeat the experiment

After `make setup`, run `make separate` on a Mac. To score and verify saved models, run `make separate-score`. In the files, `g50s10` means a gunshot penalty of 0.5 and a scream penalty of 0.1. The two equal penalties are `adv10` and `adv50`. The `contrastive` model has no recording penalty. All changes in the pooled table are relative to that model with the same seed and cutoff rule.

[Pooled results and intervals](../results/separate_pooled.csv) · [Results by set](../results/separate.csv) · [Counts by TV group](../results/separate_folds.csv) · [Recording matches and swaps](../results/separate_swaps.csv) · [Cutoff check using test labels](../results/separate_diagnostic.csv)
