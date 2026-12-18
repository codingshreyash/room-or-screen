# Does the recording affect the replay score?

**Yes. Changing just the background recording often changed the decision. Removing cues associated with that recording reduced false alarms, but the classifier also missed more replays.**

I started with the [contrastive network](contrastive.md) on layers 2, 3 and 6. I tested two questions separately. Could I recognize a particular recording from the network’s hidden features? Would the replay decision change if I replaced that recording with another one of the same sound?

## Change one thing at a time

I used 40 new gunshots and 40 new screams. For each sound, I made 20 pairs of recordings. Each pair had two speech excerpts from different speakers and two room responses. I tested all eight combinations over G.711 µ-law. None had a TV filter.

The table shows how often the decision changed when I swapped one input and kept the other two fixed. A flip can go in either direction.

| Input I changed | Gunshot | Scream |
|---|---:|---:|
| Background recording | 34.8% | 52.3% |
| Speech excerpt and speaker | 23.6% | 29.4% |
| Room response | 18.9% | 19.4% |

I also tried to match each background recording to itself after changing both speech and room. I compared the 32 hidden activations by cosine similarity. Each search had 20 candidates of the same sound. Random guessing would give 5%. The network’s features matched 16.9% of gunshots and 16.1% of screams.

I repeated this check on the earlier 240 recordings, with 60 candidates per search. The match rates were 7.4% for gunshots and 9.3% for screams, against 1.7% by chance. The classifier had never trained on these recordings. It retained some details that distinguished them. This does not establish that it memorized training files.

## Remove cues learned from training recordings

I made a second version of each of the 360 training references. I replaced the background recording with another gunshot or another scream. I kept the speech excerpt and the room response fixed.

I found the 32 directions in the encoder features that accounted for the largest changes across these swaps. I removed those directions from every input and retrained the same network. I also tried removing the entire set of directions spanned by the training differences. In both cases I estimated the directions separately inside each training fold. The model still heard one clip at a time.

After removing 32 directions, the match rate on the new recordings fell from 16.9% to 10.5% for gunshots and from 16.1% to 9.7% for screams. Changing the scream recording now flipped 37.7% of decisions, down from 52.3%.

## Test on held-out TV brands

I used all 33 simulated TV profiles from 19 brands. I excluded the test brands from each fit and cutoff selection. Each sound had 40 distinct reference clips and 1,320 simulated replays. A false alarm means the classifier labeled a reference as TV playback. The results below use seed 347 and the cutoff rule chosen in the [test plan](cue-plan.md).

| Classifier | Gunshot false alarms | Gunshot detection | Scream false alarms | Scream detection |
|---|---:|---:|---:|---:|
| Original contrastive network | 47.0% | 81.7% | 52.1% | 82.5% |
| Removed 32 directions | 42.5% | 79.1% | 36.1% | 69.0% |
| Removed the full training span | 45.5% | 77.9% | 31.5% | 68.6% |

Removing 32 directions cost 34 gunshot detections and 178 scream detections. Detection fell for both sounds in all four groups of held-out brands. For screams the false alarm rate fell by 16.0 percentage points and detection fell by 13.5 points. The middle 95% of 4,000 paired resamples of speakers and brands put those changes at −26.0 to −6.4 and −21.7 to −6.1 points, respectively. Both intervals for gunshots included zero.

I checked both removal strengths, both cutoff rules and three seeds on five G.711 sets and four AMR-NB sets. No combination reduced false alarms for both sounds while preserving both detection rates compared with the unchanged contrastive network.

## Can a lower cutoff recover the lost detections?

After scoring, I used the test labels to find the highest common adjustment to the four cutoffs that kept at least as many detections of each sound as the original network. After removing 32 directions, that adjustment raised gunshot false alarms to 57.2% and scream false alarms to 53.3%. Both exceeded the original rates.

This result rules out one uniform cutoff adjustment for this model and sample. Some of the features I removed may also carry useful playback information. The test cannot tell which acoustic properties caused the change. The TV filters simulate playback. I still need physical recordings to test whether these findings carry over.

## Repeat the experiment

Run `make setup` and then `make cues` on a Mac. To score and verify saved models, run `make cue-score`. The [new files](../data/cues/sources.csv) use new events and speech excerpts with 40 evaluation speakers and 40 previously used room responses. The [method](method.md) describes the telephone channels and TV profiles.

In the tables, `cues` is the new set. The main cutoff rule is `preserve`. The other rule, `conservative`, favors catching replays.

[Controlled swaps](../results/cue_swaps.csv) · [Replay results](../results/cues.csv) · [Paired changes](../results/cue_changes.csv) · [Counts by group](../results/cue_folds.csv) · [Retrospective cutoff check](../results/cue_diagnostic.csv)
