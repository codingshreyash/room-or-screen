# Can the network ignore which recording it heard?

I tried to make it harder for the network to identify individual gunshots and screams. I wanted fewer false alarms for both sounds while catching at least as many TV replays of each. None of the G.711 tests met all four conditions against the same network trained without the recording penalty.

## Results on 44 new recordings

These are the main run and cutoff from the [test plan](adversarial-plan.md). A false alarm means the network labeled a clip as TV playback when I hadn’t added a TV filter.

| Recording penalty | Gunshot false alarms | Gunshot replays caught | Scream false alarms | Scream replays caught |
|---|---:|---:|---:|---:|
| None | 48.3% | 78.2% | 49.4% | 74.5% |
| 0.1 | 49.2% | 78.8% | 46.6% | 74.2% |
| 0.5 | 42.0% | 76.2% | 44.9% | 70.7% |

At 0.1, the network made fewer false alarms on screams and more on gunshots. At 0.5, it made fewer false alarms on both. It also missed 15 more gunshot replays and 28 more scream replays out of 726 per sound.

The estimates are uncertain. At 0.5, the change in gunshot false alarms was −6.3 percentage points, with a 95% interval from −14.6 to +0.5 points. For screams it was −4.5 points, with an interval from −16.9 to +7.1. All eight intervals for changes in this table include zero. I used 4,000 paired resamples of speakers and TV brands.

## Could I still identify the recording?

I changed the foreground voice and the room. I then used the network’s hidden activations to find the same background recording among 11 candidates of the same sound. Random guessing would get 9.1% right. I also checked how often the replay decision changed when I replaced only the background recording. None of these clips had a TV filter.

| Recording penalty | Gunshots matched | Screams matched | Gunshot decisions changed | Scream decisions changed |
|---|---:|---:|---:|---:|
| None | 22.4% | 23.9% | 41.7% | 48.9% |
| 0.1 | 18.7% | 23.6% | 41.0% | 45.9% |
| 0.5 | 12.3% | 33.4% | 42.8% | 42.1% |

At 0.5, gunshots were harder to match and screams were easier to match on the new recordings. Both repeats showed the same pattern. Even when gunshots became harder to match, swapping one gunshot for another still changed about two in five decisions.

## Did the result hold up?

I tested two strengths, three random seeds and two cutoff rules on each set. I compared each run with the contrastive network at the same seed and cutoff rule.

- On G.711, none of 72 comparisons across six sets met all four conditions.
- On AMR-NB, two of 60 comparisons passed. Both used strength 0.1 and seed 348 on the [earlier set of 240 events](contrastive.md). The two cutoff rules agreed. Neither of the other seeds repeated it.

Those comparisons share clips and models. They count settings, not independent trials.

I also used the G.711 test labels to find the highest common cutoff adjustment that would preserve replay detection for both sounds. This reduced both false alarm rates in four of 36 cases, all on earlier sets. I kept this check separate because it requires knowing which clips are replays.

## How I tested it

I kept the [contrastive network](contrastive.md) and its inputs from layers 2, 3 and 6 of the frozen ASR encoder. During training I added a classifier that tried to identify the recording from the 32 hidden activations. For each gunshot it could choose only among gunshots. I applied the same rule to screams.

I gave each training clip a counterpart with the same speech, room, TV and codec but a different recording of the same sound. I included both versions in the recording task. The replay task used the original clips. I trained the recording classifier twice per batch. Then I reversed its gradient into the replay network. This rewarded the replay network for making the recording harder to identify. I removed the recording classifier before testing.

I chose the [test plan](adversarial-plan.md) before training. Seed 347 is the main run. Seeds 348 and 349 are repeats. The main cutoff rule, called `preserve` in the tables, uses held-out training speakers. The second rule, `conservative`, favors catching more replays. Each fit uses one cutoff for both sounds. I never used a test brand to train or calibrate its classifier.

The [44 new events](../data/adversarial/sources.csv) and speech excerpts were unused. I reused 22 evaluation speakers and 22 [room responses](../data/adversarial/rooms.csv). Each sound had 22 reference clips and 726 simulated replays, one per clip and TV profile. I weighted all 33 profiles equally. The same reference score repeats within each of the four groups of brands. The 726 replays share just 22 event recordings.

I tested the same models on five earlier G.711 sets. I also tested them without any changes on five sets encoded with AMR-NB. All TVs were simulated from measured frequency responses. See the [audio method](method.md) for details.

## Repeat the experiment

After `make setup`, run `make adversarial` on a Mac. Use `make adversarial-score` to repeat scoring and verification with the cached models. The files use `adv10` for strength 0.1, `adv50` for 0.5 and `adversarial` for the new set.

[Replay rates](../results/adversarial.csv) · [Recording matches and swaps](../results/adversarial_swaps.csv) · [Paired changes](../results/adversarial_changes.csv) · [Counts by TV group](../results/adversarial_folds.csv) · [Cutoff check using test labels](../results/adversarial_diagnostic.csv)
