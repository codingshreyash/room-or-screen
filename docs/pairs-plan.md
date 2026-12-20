# Can Decision learn from individual recordings?

Continue from the [earlier connector](diverse.md). Keep the ASR encoder, acoustic networks, sound descriptions and 4-bit Decision 8B fixed. Update only the map from the 576 acoustic features to the two audio tokens. Do not pass the linear classifier's outputs to Decision.

Use the original training pool. Take at most one mix for each background video. Use different speech excerpts for the speech-only examples. Give each clip its own loss through all 34 layers of Decision. Use 480 batches of three for the three-way questions and 154 batches of four for yes/no questions. This gives 2,056 pairs and 634 updates. Use all six three-way wordings in all six answer orders across batches. Use both yes/no templates for each of eleven classes and vary the negative sounds. Exclude both benchmark prompts.

Use Adam with a fresh optimizer and a learning rate of 0.0006 times the standard deviation of the sound embeddings. Shuffle with seed 3811. Keep the final update. Only resume from an intermediate checkpoint if the job stops. Do not choose parameters, prompts or a checkpoint from test results.

Compare the final model, the starting connector and the expanded linear classifier on the same three-way question. Report three sets separately.

- The original 163 clips need 163 correct to beat the classifier.
- The 180 AudioSet mixes need at least 169 correct to beat it.
- Reserve 36 unused gunshot videos, 36 unused scream videos and 36 speech-only clips before scoring. Use previously unused speech excerpts from the eight held-out speakers, one per clip. Put each background 6 dB below the voice. Compare on identical G.711 mixes. Count paired gains and losses. Some recordings share foreground speakers.

Also repeat the yes/no scream question on the original set. Report hits and false alarms separately. This is a test of event recognition.

## How I reserved the new recordings

I checked the remaining source IDs against earlier event and replay manifests before scoring. The remaining unused scream videos had other labels, so I matched the extra labels between gunshots and screams. Half of each group has no additional annotation inside the two-second window. The other half has one. I will report both groups separately as well as the full set. An annotation in the same window does not mean the two sounds occur at the same instant.

I took the longest target annotation per video, excluded videos with both target labels and selected matched pairs using seed 3811. I used a different foreground excerpt for every clip. Each speaker appears equally often for each answer. The [manifest](../data/pairs.csv) fixes the files, crops and utterances. Also check the held-out scream question here with both connectors.
