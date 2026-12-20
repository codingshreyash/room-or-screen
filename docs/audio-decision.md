# Can Nemotron Decision use sound?

I connected a frozen [Nemotron 3.5 ASR encoder](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) to a frozen [Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) model. The connector turns two seconds of audio into two vectors. Decision reads them in the same pass as the question. There is no transcript.

The test covers speech with a gunshot, speech with a scream and speech alone. The replay classifier is a separate experiment. The connector has no training target for TV playback or call priority.

## What did the model get right?

I asked the trained model “Is a person screaming in the audio?” **It missed 34 of 51 screams.** It caught the other 17 and gave one false alarm in 112 clips without screams. The false alarm came from a gunshot mix. I had used only the three-way question during training.

| Method | Gunshot (61) | Scream (51) | Speech alone (51) | Overall (163) |
|---|---:|---:|---:|---:|
| Same input every time | 61 | 0 | 0 | 61 (37.4%) |
| Small audio classifier alone | 49 | 44 | 51 | 144 (88.3%) |
| Decision with blended descriptions | 49 | 43 | 51 | 143 (87.7%) |
| Same blend with options reversed | 49 | 43 | 51 | 143 (87.7%) |
| Direct projection before training through Decision | 46 | 41 | 51 | 138 (84.7%) |
| Direct projection after training through Decision | 54 | 23 | 48 | 125 (76.7%) |

The three-way question was “Which sound is present in this clip?” The small classifier had the most correct answers. After training through Decision, the direct projection recognized eight more gunshot mixes, 18 fewer scream mixes and three fewer speech-only clips. The net loss was 13 correct answers.

## How it works

1. Pass a two-second mono mix through G.711 µ-law. Keep 26 frames from ASR layers 2, 3 and 6.
2. Take the mean and standard deviation over time. This gives 6,144 numbers per clip.
3. Standardize each feature and keep 128 principal components. Fit both steps on training clips only.
4. Map the components to two 4,096-dimensional vectors with a linear layer and a bias. I initialized the layer by fitting it to the token embeddings of three short descriptions. The final layer learns from Decision's answer to the three-way question.
5. Place the two vectors in the state before the first transformer layer. Run all 34 layers with bidirectional attention. Read the candidate scores at the final mask token. Apply a softmax across the available choices.

I used a [community 4-bit MLX conversion](https://huggingface.co/pratikgx/NVIDIA-Nemotron-3.5-Decision-8B-mlx-4bit) on an M1 Pro with 16 GB. The [stock scoring function](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/blob/main/modeling_nemotron_decision.py) accepts token IDs and rejects supplied embeddings for decision scoring. The local reader inserts the vectors directly. It uses the NVIDIA decision template, state boundary, option codes and readout token. The code loads weights from safetensors and runs no model repository Python code.

[Gemini Decision 2](https://aistudio.google.com/docs/models/gemini-decision-2) accepts audio directly and supports many questions over one input. This local prototype handles one question per pass. It has only been tested on the sounds below. It does not provide general audio understanding, streaming decisions or calibrated probabilities.

## Training and test clips

I trained on 180 gunshot mixes and 180 scream mixes. Each sound had 60 source recordings and three room responses. I added 60 speech-only excerpts. These 420 mixes use 24 foreground speakers. I kept all test speakers and external event files out of training.

I used the [external recordings](external.md) with no added TV filter for the 112 event mixes. For the 51 speech-only controls, I reused the voice tracks of the first 51 gunshot mixes. The 163 test clips share some voices and recording conditions. All gunshots came from one phone at a range, and all screams came from a different dataset. The model could use recording conditions as clues.

## What the controls measure

I first fit a three-way audio classifier. Its three scores determine a blend of the embeddings for “gunshot”, “scream” and “voice only”. The constant control gives all three descriptions the same weight on every clip. I also reversed the option order while keeping the question and audio unchanged.

The direct connector uses the ASR features at inference. It can produce vectors outside the span of those three descriptions. I trained its 1,056,768 parameters through the frozen 8B model for 32 batches with one example per class. I used Adam and seed 612. MLX reported a peak of 7.75 GB during training. The [plan](external-plan.md) records when I added this follow-up. I had seen the first test results, so the comparison is exploratory.

## Run it on Apple silicon

From the repository directory, run these commands.

```sh
make setup
make audio-decision
```

This downloads the model and public data, fits both connectors and writes the results. The 4-bit Decision weights take 4.78 GB. The local projection stays in `cache/decision/audio.npz`. To reuse the external experiment's cached inputs, run `make decision-setup decision-score`.

Use a local audio file with the sound in the middle. The reader selects the center two seconds and adds silence at short ends. It applies G.711, so use audio before telephone encoding when possible.

```sh
make audio-clip CLIP=/path/to/mix.wav
make audio-clip CLIP=/path/to/mix.wav QUESTION=scream
```

The first command returns one of the three labels. The second asks “Is a person screaming in the audio?” You can also supply a short yes/no question in quotes. Other questions are experimental. The model always selects an option, including when the clip falls outside these categories. Do not use it to set call priority.

[Classifier and mixture controls](../results/audio_decision.csv) · [Direct projection](../results/audio_projection.csv) · [Replay experiment](external.md)
