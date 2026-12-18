# Can an earlier layer reduce false alarms?

**Layer 2 is worth testing again for gunshots.** On the larger check it reduced false alarms and caught slightly more simulated gunshot replays than layer 7. It missed more scream replays. No layer from 1 to 6 improved both sounds at the fixed cutoffs in either of the two main comparisons on that set.

We trained the same classifiers at each of the 24 layers of the frozen Nemotron ASR encoder. We kept whole TV brands out of each fit. The check used 160 gunshots and 160 screams in 32 additional rooms. Every TV replay was simulated.

## What happened on the larger check?

These are **fixed cutoffs**. Neither model used labels from the check to adjust its cutoff. Compare rows with the same training and test channel.

| Training and test | Sound | Layer 7 false alarms | Layer 2 false alarms | Layer 7 detection | Layer 2 detection |
|---|---|---:|---:|---:|---:|
| Mixed, filter only | Gunshot | 66.8% | 56.7% | 83.8% | 85.7% |
| Mixed, filter only | Scream | 66.6% | 55.3% | 82.4% | 78.2% |
| G.711, G.711 | Gunshot | 62.6% | 56.0% | 83.8% | 85.0% |
| G.711, G.711 | Scream | 66.7% | 56.2% | 82.5% | 79.3% |

We noticed layer 2 after comparing results on this set. Its gunshot gain is exploratory. On the original 40 G.711 gunshots, layer 2 detected 80.6% of replays and layer 7 detected 85.7%. On 30 fresh G.711 gunshots, layer 2 detected 83.6% and layer 7 detected 84.3%. The direction of that change reversed on the larger set.

On the filter check, layer 2 improved both gunshot metrics in all four held-out brand groups. False alarms fell by 10.2 percentage points. The paired 95% interval for that reduction was 3.8 to 17.1 points. Replay detection rose by 2.0 points. Its interval ran from a loss of 4.4 points to a gain of 7.6 points.

On the larger G.711 check, three of four held-out brand groups improved on both gunshot metrics at layer 2. The estimated reduction in false alarms was 6.6 percentage points. Its 95% interval ran from a reduction of 14.9 points to an increase of 1.5 points. The detection change ranged from a loss of 4.0 points to a gain of 6.4 points. We cannot rule out a loss in detection.

## Did the layers selected on the original test hold up?

We selected layer 3 for the filter test and layer 6 for G.711. We used the original gunshots to find the lowest false alarm rate at equal detection among layers 1 to 6.

| Gunshot comparison | Clips | Detection target | Layer 7 false alarms | Earlier layer false alarms |
|---|---:|---:|---:|---:|
| Filter only, mixed training | 40 | 94.3% | 81.5% | 73.7% at layer 3 |
| Filter only, mixed training | 160 | 95.3% | 89.2% | 85.4% at layer 3 |
| G.711, single-channel training | 40 | 85.7% | 59.2% | 51.3% at layer 6 |
| G.711, single-channel training | 160 | 83.8% | 62.6% | 60.4% at layer 6 |

**This table uses test labels to match detection.** For the filter, the target comes from the clean layer 7 probe. It produced the original 82.1% false alarm rate. Both columns in the table use mixed training for the filter. For G.711, the target comes from layer 7 trained on G.711.

Both equal-detection gains were smaller on the additional recordings. For G.711 layer 6, the estimated change in false alarms was −2.2 percentage points. The paired 95% interval ranged from −5.9 to +2.7 points.

At the fixed cutoffs, both selected layers caught more gunshot replays on the larger check. Both also raised false alarms.

- Mixed layer 3 gave 70.0% false alarms and 89.0% detection. Mixed layer 7 gave 66.8% and 83.8%.
- G.711 layer 6 gave 63.8% false alarms and 86.1% detection. G.711 layer 7 gave 62.6% and 83.8%.

On the smaller set of 30 fresh gunshots, G.711 layer 6 reduced false alarms from 68.6% to 66.2% and increased detection from 84.3% to 90.2%. This is why we report the sets separately.

We also set cutoffs to match the clean layer 7 replay count on training speakers. On the larger filter check, mixed layer 3 detected 91.9% of gunshot replays. The clean probe detected 95.3%. On G.711, layer 6 detected 81.5% and the clean probe detected 88.9%. Neither cutoff preserved the clean probe's detection rate.

## Did any layer improve both sounds?

On the original test with mixed training, layer 1 did so on G.722. Layers 4 and 6 did so on Opus. For example, Opus layer 4 reduced gunshot false alarms from 27.0% to 20.8% and raised detection from 62.0% to 66.4%. It reduced scream false alarms from 40.3% to 27.0% and raised detection from 63.7% to 68.6%. We did not test these channels on the larger set.

With G.711-only training, layers 4 and 5 met both conditions for both sounds on the original test. Only layer 6 did so on the 30 fresh clips per sound. No early layer did so on the larger G.711 check.

One control did improve both sounds on the larger set. Layer 5 trained and tested on the frequency filter alone reduced gunshot false alarms from 59.5% to 57.9% and raised detection from 82.1% to 85.4%. It reduced scream false alarms from 62.0% to 59.7% and raised detection from 78.9% to 80.9%. This control used no telephone codec. Its gain on both sounds did not repeat on the original set.

## How to read the comparison

A false alarm means the probe marked an audio mix as TV replay when we did not add a TV filter. Detection means it caught an added TV filter. We do not know how the source itself was recorded.

The [test plan](layer-plan.md) sets two questions. Can a mixed probe reduce false alarms at the high detection rate of the original filter test? Can a G.711 probe beat the previous G.711 probe on the same codec? For each question, we chose one earlier layer on the original 40 gunshots. We kept it for both sounds. We [recorded the choices](../results/layer_selection.csv) before scoring the 320 additional clips.

Each fit excludes all TVs from one group of brands. The same room response, voice and background sound appear on both sides of a pair. We kept the [original data splits and codec settings](method.md). The additional clips use different events, speech excerpts and room responses. They reuse the 16 test speakers and 33 TV profiles. The classifier sees one mix at a time.

### Three ways to compare layers

- **Fixed cutoff.** Use zero for the clean and mixed probes. For the single-channel probe, set the cutoff to keep about 80% of simulated replays from training speakers. The cutoff stays fixed for all test sets and both sounds.
- **Match on training audio.** Count the replays the original clean layer 7 probe detects on validation speakers for that channel. Set the candidate cutoff to reproduce that count. Each validation score comes from a fit that excluded that speaker. This rule can miss the target on a new speaker.
- **Match on test audio.** Move the cutoff until the probe detects the same number of replays as the reference probe. This measures ranking at a specific detection rate. It uses test labels. It cannot tell us which cutoff to use on a new call.

For the last comparison, the clean layer 7 target uses pooled scores as in the previous experiment. For a target from the same training method, first subtract each fold's own cutoff. Then move all four cutoffs by the same amount. Use the highest cutoff that achieves the target. A gap between consecutive replay scores can shift a few false alarms even for layer 7 itself.

### What the files contain

- The [full table](../results/layers.csv) gives one row per set, channel, sound, training method and layer. Rates are fractions. The columns `false_alarm` and `detection` use the fixed cutoff. The columns `fp_at_clean7` and `fp_at_same7` use the test labels. The last two columns use the training match rule for the two main comparisons. Empty cells mean the rule was not tested.
- The [paired comparison](../results/layer_changes.csv) gives the earlier layer minus layer 7. Negative is better for false alarms. Positive is better for detection. The intervals resample speakers and TV brands together across probes in 4,000 draws. They hold the fitted models fixed. They do not cover model selection, different recording equipment or physical TVs.
- The [early layer table](../results/early_layers.csv) compares layers 1 through 6 with layer 7 at the fixed cutoffs. The last column counts the brand groups with fewer false alarms and at least as many replay detections. The intervals are exploratory. We did not adjust them for screening multiple layers.
- The [group breakdown](../results/layer_folds.csv) shows how the fixed and training match rules vary across groups. All references in a group use the same fitted probe. A clip repeated across TV profiles still counts as one source recording.

### Reproduce the sweep

Follow the [setup instructions](../README.md#run-on-a-mac). From the repository directory, run `make layers`. Allow 18 GB of free space for a new checkout with downloads, features and temporary audio. The Mac run used 32 or 48 clips per batch. We reused the filter-only test features from the earlier run after matching each source, room and TV. A new checkout regenerates them.

The sweep fits six probes per layer in each of four brand groups. These are the clean probe, the mixed probe, and one probe each for G.711, G.722, Opus and the filter. AMR-NB stays out of training. The G.711 probe serves as its single-channel comparison.

The feature and fit commands reuse completed files in `cache/layers/`. After changing the input tables, model or fit code, move that directory aside before running again. Use `make layer-results` to score existing fits. The verifier recomputes rates and ranking from the fitted weights. It checks layer 7 against the [previous experiment](results.md).
