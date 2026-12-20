# Does a larger audio connector help?

The new connector beat the [earlier classifier](audio-decision.md) by four clips on the original set. On a second set, it finished nine clips behind. Retraining the small linear classifier with more data gave the highest accuracy on both sets.

| Method | Original external clips | Second test |
|---|---:|---:|
| Original linear classifier | 144/163 (88.3%) | 165/180 (91.7%) |
| Expanded linear classifier | 162/163 (99.4%) | 168/180 (93.3%) |
| Expanded with extra features | 160/163 (98.2%) | 167/180 (92.8%) |
| Acoustic networks alone | 153/163 (93.9%) | 166/180 (92.2%) |
| Decision before question training | 147/163 (90.2%) | Not run |
| Decision after question training | 148/163 (90.8%) | 156/180 (86.7%) |

## Which answers changed?

On the original 163 clips, Decision corrected 12 errors from the old classifier and made eight new ones. The gain was 2.5 percentage points. A two-sided paired sign test gave p = 0.50. The second test showed four corrections and 13 new errors.

I also tested the same connector before and after training it on questions. On the original set, question training corrected one missed scream and introduced no new errors. Before this step the connector already led the original classifier by three clips.

The expanded linear classifier got every clip right that the new connector got right. It also caught seven more gunshots and seven more screams on the original set, and six more of each on the second set.

The original classifier, expanded classifier and new connector recognized every speech-only control. Excluding those controls, the connector got 97 of 112 event mixes right on the original set and 96 of 120 on the second set.

## Does the model recognize a scream when asked directly?

I asked “Is a person screaming in the audio?” This wording was absent from the new training prompts. The training prompts did include two questions with the same meaning.

| Model | Screams caught | Screams missed | False alarms on 112 clips without screams |
|---|---:|---:|---:|
| Earlier projection | 17/51 | 34 | 1 |
| New connector | 42/51 | 9 | 0 |

For the three-way question, the same new connector identified 44 screams. Changing the question can change the answer. The training data, network and question schedule all changed since the earlier experiment. The 25 additional detections cannot be attributed to wording alone.

## What changed in training?

I took 2,680 distinct source videos from the training split of [AudioSet Strong 10](https://huggingface.co/datasets/LakoreAI/AudioSet-Strong-10). I selected videos with one annotated class among the ten and centered two seconds on the longest labeled event where possible. A video can contain other sounds. The [manifest](../data/diverse.csv) lists source IDs, offsets in 16 kHz samples and file hashes.

| Source | Distinct events | Training mixes |
|---|---:|---:|
| Gunshots | 540 | 1,080 |
| Screams | 540 | 1,080 |
| Eight other sounds | 1,600 | 3,200 |
| Speech alone | 1,080 excerpts | 1,080 |
| Total | 2,680 background events plus speech | 6,440 |

The other sounds were alarms, barking, coughing, explosions, laughter, vehicle horns, whistling and whispering. I used 200 events of each type. I mixed each event with two different [LibriSpeech](https://www.openslr.org/12) excerpts, adding a room response to one copy. The background was 3, 6 or 9 dB below the voice. I used 56 foreground speakers and passed each mix through G.711 µ-law.

## How the connector learns

I kept Nemotron ASR and the [4-bit Decision model](audio-decision.md) frozen. The acoustic networks use layers 2, 3 and 6. For each feature they measure its mean, standard deviation, largest absolute deviation from the mean, and the standard deviation of changes between frames.

I trained three small networks for 20 epochs each on the 6,440 individual clips. They distinguish eleven classes, including speech alone. I used the average logits to blend two-token descriptions of the sounds. I then trained a linear map from the combined hidden features to a correction for the two input vectors. At inference the model uses no transcript or event label.

I used six three-way questions, each with a different option order. I also used two yes/no templates for each of the eleven classes. This gave 28 distinct prompts. The [question list](../results/diverse_training.csv) is fixed. I reserved the original three-way and scream questions for evaluation.

To fit the Mac, I used **28 updates on class averages**, then **12 updates on individual examples**. During the first pass, I grouped the features by the known training label before running Decision. Each yes/no step used one positive and one negative class. The second pass used a total of 30 individual example presentations. Every evaluation clip went through the model independently. The 8B model never saw all 6,440 individual clips during training. MLX reported peak memory of 7.87 GB in this stage and 5.42 GB during scoring.

## What the controls show

- **Original** repeats the earlier linear classifier on 420 training mixes.
- **Expanded** fits the same classifier on the 3,240 new gunshot, scream and speech mixes. It uses the same 6,144 features as the original. The number of sources, speakers, levels and room conditions all changed.
- **Expanded with extra features** fits that classifier on all 12,288 features of the same 3,240 mixes.
- **Acoustic networks** uses the largest of the three relevant averaged logits. The networks trained on all eleven classes.
- **Before question training** uses the new acoustic networks and Decision with the correction set to zero.
- **Connector** includes the trained correction and the 8B model.

## Test sets and limits

The [external set](external.md) has 61 gunshot mixtures, 51 scream mixtures and 51 speech controls. It is the earlier 163-clip benchmark. All gunshots came from one phone. All screams came from a different collection. Some clips share a speaker or recording session. This set is familiar from previous experiments.

The second set has 60 gunshot sources and 60 scream sources from the AudioSet evaluation split. I set each event 6 dB below the voice and added 60 speech-only controls to the test set. Its eight foreground speakers were absent from training. Of these 120 event sources, 72 appeared in earlier replay tests. No model in this comparison trained on these test events. Separate source IDs cannot rule out duplicate uploads.

I kept both sets out of training, normalization and model selection. I compared improvements and regressions on the same clips. The paired sign test treats disagreements as independent, so use its p-value as a descriptive check. These are forced choices on constructed telephone mixes. This experiment cannot establish whether a sound came from a TV or how a call should be prioritized.

## Run on Apple silicon

Run `make setup` and then `make diverse`. This downloads and verifies the inputs and fits the networks locally. The model, audio and fitted weights stay under `cache/`. With saved models and feature arrays, run `make diverse-score diverse-report`. To repeat the checks on cached scores, run `make diverse-report`.

Use a local audio file with the event centered. The reader uses the center two seconds and applies G.711. These commands run the connector, ask the scream question, and run the expanded linear classifier.

```sh
make diverse-clip CLIP=/path/to/mix.wav
make diverse-clip CLIP=/path/to/mix.wav QUESTION=scream
make diverse-linear-clip CLIP=/path/to/mix.wav
```

[Plan](diverse-plan.md) · [Counts by sound](../results/diverse.csv) · [Paired changes](../results/diverse_paired.csv) · [Yes/no results](../results/diverse_scream.csv) · [Clip decisions](../results/diverse_clips.csv)
