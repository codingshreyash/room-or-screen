# Does training on matched pairs help?

**It depended on the cutoff and the recordings.** One cutoff reduced false alarms and preserved replay detection for both sounds on 240 new recordings compared with layer 7. All three runs did that. The same cutoff missed the goal on each earlier G.711 set.

The more direct comparison is with the same network trained without the extra loss. Across all the tests, neither cutoff let the contrastive network beat that network on all four measures at once.

## New G.711 recordings

I wanted fewer false alarms for each sound and at least as many detections for each. A false alarm means the classifier labeled a clip as TV playback when I had added no TV filter. Detection is the share of simulated replays it caught.

I set both cutoffs on training speakers before scoring the test clips. The main cutoff favors catching replays. The second cutoff is the original rule from the [linear experiment](fusion-plan.md). The table shows the first run, seed 347.

| Classifier | Gunshot false alarms | Gunshot detection | Scream false alarms | Scream detection |
|---|---:|---:|---:|---:|
| Layer 7 | 52.1% | 81.2% | 54.7% | 72.4% |
| Contrastive, main cutoff | 49.9% | 84.4% | 55.3% | 76.5% |
| Contrastive, original cutoff | 45.2% | 82.7% | 49.7% | 73.7% |
| Ordinary network, original cutoff | 46.8% | 82.2% | 45.2% | 71.0% |
| Linear, original cutoff | 49.1% | 83.0% | 50.3% | 73.6% |

The main run missed the goal at the main cutoff. Scream false alarms rose by 0.6 percentage points compared with layer 7.

With the original cutoff, the contrastive network caught 59 more gunshot replays and 49 more scream replays than layer 7. It reduced false alarms for both sounds in all four groups of held-out brands. Detection improved for both sounds in two groups. In the LG and Samsung group it caught six fewer scream replays. In another group it caught six fewer gunshot replays and 20 fewer scream replays.

The sample is small enough that the direction could change. Here are the changes from layer 7 with the original cutoff, in percentage points. I resampled speakers and brands together 4,000 times. Each interval covers the middle 95% of the estimates with the fitted weights held fixed.

| Sound | Change in false alarms | Change in detection |
|---|---:|---:|
| Gunshot | −6.9 (−14.5 to +0.7) | +1.5 (−2.9 to +6.0) |
| Scream | −5.0 (−12.5 to +2.5) | +1.2 (−4.3 to +6.7) |

## Did the change in training help?

I compared the same network with and without contrastive training at the original cutoff rule. The contrastive network caught 2.7 percentage points more scream replays. It also labeled 4.5 points more reference screams as replays. This tradeoff matters because a false alarm could lead someone to discount a real sound.

I also checked how often the replay got a higher score than its matching reference. The contrastive network put 94.3% of gunshot pairs and 94.4% of scream pairs in the right order. The ordinary network got 95.3% and 96.0%. A classifier can rank a pair correctly and still label both clips as TV playback. On a single call it gets only one clip.

## Does it hold up on other recordings?

Each cell counts how many of the three training runs beat layer 7 on all four measures. I used the same trained models and cutoffs across all sets, including AMR-NB. The three runs use the same clips.

| Test set | Recordings per sound | Main cutoff | Original cutoff |
|---|---:|---:|---:|
| G.711, new | 120 | 1 of 3 | 3 of 3 |
| G.711, first | 192 | 3 of 3 | 0 of 3 |
| G.711, second | 128 | 0 of 3 | 0 of 3 |
| G.711, reserve | 40 | 0 of 3 | 0 of 3 |
| AMR-NB, new | 120 | 0 of 3 | 1 of 3 |
| AMR-NB, first | 192 | 0 of 3 | 1 of 3 |
| AMR-NB, reserve | 40 | 0 of 3 | 0 of 3 |

I also tried training the network to score each replay higher than its reference. With the original cutoff, this met all four goals against layer 7 on the new AMR-NB clips in all three runs. On the new G.711 clips only one run did. Neither method met the goals consistently across recordings and codecs.

## How I ran it

I kept the [encoder, telephone simulation and TV profiles](method.md) fixed. I used the outputs of layers 2, 3 and 6 as inputs to the [same small network](nonlinear.md). During training I grouped each reference with four versions of the same clip filtered through different TV profiles. Each group had the same speech, event, room and volume.

For contrastive training, I picked one replay and asked the network to make its hidden features more similar to another replay than to the reference. I repeated this for all 12 ordered choices of two different replays. The [plan](contrastive-plan.md) gives the loss and training settings. I reran the ordinary network and reproduced its saved weights for all three seeds.

I excluded each test brand from the corresponding fit and cutoff selection. I reused 33 simulated TV profiles from 19 brands. I have no physical TV recordings for this comparison.

I selected [120 new gunshots and 120 new screams](../data/paired/sources.csv) and new speech excerpts. Each two-second window contained the target label and no overlapping label from another class in the annotation table. Some source files had other labels outside that window. I reused 40 evaluation speakers and [40 room responses](../data/paired/rooms.csv). Each sound has 120 distinct references and 3,960 simulated replays. Profiles get equal weight. References repeat within each group of brands.

## Reproduce the results

Run `make setup` and then `make contrastive` on a Mac. To score the saved models and verify the counts again, run `make contrastive-score`.

The new recordings use `paired` in the tables. The main cutoff is `conservative` and the original cutoff is `preserve`. The [rates](../results/contrastive.csv), [changes and intervals](../results/contrastive_changes.csv) and [counts by brand group](../results/contrastive_folds.csv) cover both training methods. Training scores are separate for [contrastive learning](../results/contrastive_training.csv) and [score ranking](../results/ranking_training.csv).
