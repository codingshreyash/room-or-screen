PY := .venv/bin/python
export HF_HUB_OFFLINE := 1
export AMRNB_LIB := $(CURDIR)/cache/opencore-amr-0.1.6/amrnb/.libs/libopencore-amrnb.dylib

.NOTPARALLEL:
.PHONY: setup inputs test extract score run verify
setup:
	uv venv --python 3.12 --allow-existing .venv
	uv pip install --python $(PY) -r requirements.lock
	sh build-amr.sh

inputs:
	$(PY) -m room_or_screen.fetch

test:
	$(PY) -m unittest discover -s tests -v

extract:
	$(PY) -m room_or_screen.features train,clean,mulaw,g722,opus,band test,band,mulaw,g722,opus,amr fresh,amr,band,mulaw check,mulaw,band

score:
	$(PY) -m room_or_screen.train
	$(PY) -m room_or_screen.evaluate
	$(PY) -m room_or_screen.followup

verify:
	$(PY) -m room_or_screen.verify

run: inputs test extract score verify

.PHONY: layers layer-features layer-fits layer-results
layer-features:
	$(PY) -m room_or_screen.layer_features train,mulaw,clean,g722,opus,band test,mulaw,band,amr,g722,opus check,mulaw,band fresh,mulaw,band,amr

layer-fits:
	$(PY) -m room_or_screen.layer_train
	$(PY) -m room_or_screen.layer_calibration

layer-results:
	$(PY) -m room_or_screen.layer_eval
	$(PY) -m room_or_screen.layer_comparison
	$(PY) -m room_or_screen.layer_verify

layers: inputs test layer-features layer-fits layer-results

.PHONY: fusion fusion-inputs fusion-fit fusion-score
fusion-inputs:
	$(PY) -m room_or_screen.fusion_inputs

fusion-fit:
	$(PY) -m room_or_screen.fusion_train

fusion-score:
	$(PY) -m room_or_screen.fusion_eval
	$(PY) -m room_or_screen.fusion_followup
	$(PY) -m room_or_screen.fusion_verify

fusion: inputs test layer-features layer-fits fusion-inputs fusion-fit fusion-score

.PHONY: nonlinear nonlinear-inputs nonlinear-fit nonlinear-score
nonlinear-inputs:
	$(PY) -m room_or_screen.nonlinear_inputs

nonlinear-fit:
	$(PY) -m room_or_screen.nonlinear_train

nonlinear-score:
	$(PY) -m room_or_screen.nonlinear_eval
	$(PY) -m room_or_screen.nonlinear_verify

nonlinear: inputs test nonlinear-inputs nonlinear-fit nonlinear-score

.PHONY: contrastive contrastive-inputs contrastive-fit contrastive-score
contrastive-inputs:
	$(PY) -m room_or_screen.contrastive_inputs

contrastive-fit:
	$(PY) -m room_or_screen.contrastive_train

contrastive-score:
	$(PY) -m room_or_screen.contrastive_eval
	$(PY) -m room_or_screen.contrastive_verify

contrastive: inputs test contrastive-inputs contrastive-fit contrastive-score

.PHONY: cues cue-inputs cue-fit cue-score
cue-inputs:
	$(PY) -m room_or_screen.cue_inputs

cue-fit:
	$(PY) -m room_or_screen.cue_train

cue-score:
	$(PY) -m room_or_screen.cue_eval
	$(PY) -m room_or_screen.cue_verify

cues: inputs test cue-inputs cue-fit cue-score

.PHONY: adversarial adversarial-inputs adversarial-fit adversarial-score
adversarial-inputs:
	$(PY) -m room_or_screen.adversarial_inputs

adversarial-fit:
	$(PY) -m room_or_screen.adversarial_train

adversarial-score:
	$(PY) -m room_or_screen.adversarial_eval
	$(PY) -m room_or_screen.adversarial_verify

adversarial: inputs test adversarial-inputs adversarial-fit adversarial-score

.PHONY: separate separate-check-set separate-fit separate-score
separate-check-set:
	$(PY) -m room_or_screen.layer_features check,mulaw

separate-fit:
	$(PY) -m room_or_screen.separate_train

separate-score:
	$(PY) -m room_or_screen.separate_eval
	$(PY) -m room_or_screen.separate_verify
	$(PY) -m room_or_screen.separate_limits

separate: inputs test adversarial-inputs separate-check-set adversarial-fit separate-fit separate-score

.PHONY: temporal temporal-inputs temporal-fit temporal-score
temporal-inputs: adversarial-inputs separate-check-set
	$(PY) -m room_or_screen.temporal_inputs

temporal-fit:
	$(PY) -m room_or_screen.temporal_train --baselines
	$(PY) -m room_or_screen.temporal_train

temporal-score:
	$(PY) -m room_or_screen.temporal_eval
	$(PY) -m room_or_screen.temporal_verify

temporal: inputs test temporal-inputs temporal-fit temporal-score

.PHONY: attention attention-controls attention-fit attention-score
attention-controls:
	$(PY) -m room_or_screen.temporal_train --controls

attention-fit:
	$(PY) -m room_or_screen.temporal_train --method attention
	$(PY) -m room_or_screen.temporal_train --method channelwise

attention-score:
	$(PY) -m room_or_screen.attention_verify --score

attention: inputs test temporal-inputs attention-controls attention-fit attention-score

.PHONY: hybrid hybrid-controls hybrid-fit hybrid-score
hybrid-controls:
	$(PY) -m room_or_screen.hybrid_train controls

hybrid-fit:
	$(PY) -m room_or_screen.hybrid_train hybrid
	$(PY) -m room_or_screen.hybrid_train onset
	$(PY) -m room_or_screen.hybrid_train flat_gun

hybrid-score:
	$(PY) -m room_or_screen.hybrid_verify --score

hybrid: inputs test temporal-inputs hybrid-controls hybrid-fit hybrid-score

.PHONY: frequency frequency-inputs frequency-check frequency-controls frequency-fit frequency-score frequency-calibration
frequency-inputs: temporal-inputs
	$(PY) -m room_or_screen.frequency_inputs

frequency-check:
	$(PY) -m room_or_screen.frequency_check

frequency-controls:
	$(PY) -m room_or_screen.frequency_train controls

frequency-fit:
	$(PY) -m room_or_screen.frequency_train frequency
	$(PY) -m room_or_screen.frequency_train full_band
	$(PY) -m room_or_screen.frequency_train broadband

frequency-score:
	$(PY) -m room_or_screen.hybrid_verify --frequency --score

frequency-calibration:
	$(PY) -m room_or_screen.frequency_calibration

frequency: inputs test frequency-inputs frequency-check frequency-controls frequency-fit frequency-score frequency-calibration

.PHONY: thresholds thresholds-models thresholds-fit thresholds-score thresholds-report
thresholds-models:
	@set -e; for seed in 347 348 349; do \
		test -f cache/nonlinear/pointwise-$$seed.npz || { $(PY) -m room_or_screen.temporal_train --method pointwise; break; }; \
	done
	@set -e; for seed in 347 348 349; do \
		test -f cache/nonlinear/frequency-$$seed.npz || { $(PY) -m room_or_screen.frequency_train frequency; break; }; \
	done

thresholds-fit:
	$(PY) -m room_or_screen.sound_thresholds

thresholds-score:
	$(PY) -m room_or_screen.threshold_scores

thresholds-report:
	$(PY) -m room_or_screen.threshold_eval
	$(PY) -m room_or_screen.threshold_verify

thresholds: inputs test frequency-inputs thresholds-models thresholds-fit thresholds-score thresholds-report

.PHONY: external external-training external-inputs external-score physical-pairs decision-setup audio-decision decision-score audio-clip
external-inputs:
	$(PY) -m room_or_screen.external_audio

external-score:
	$(PY) -m room_or_screen.external_eval
	$(PY) -m room_or_screen.external_verify

external-training:
	$(PY) -c 'from room_or_screen.nonlinear_inputs import prepare; prepare({})'
	$(PY) -m room_or_screen.temporal_inputs train
	$(PY) -c 'from room_or_screen.frequency_inputs import OUT, extract; OUT.mkdir(exist_ok=True); extract("train", "mulaw")'

external: inputs test external-training thresholds-models thresholds-fit external-inputs external-score

physical-pairs:
	@test -n "$$PAIRS" || { echo 'Set PAIRS to the path of the physical pair manifest'; exit 1; }
	$(PY) -m room_or_screen.external_eval --pairs "$$PAIRS"

# Pin the optional Apple GPU packages separately from the replay environment.
DECISION_PY := PYTHONPATH=cache/decision/mlx_local VECLIB_MAXIMUM_THREADS=1 $(PY)
decision-setup:
	uv pip install --python $(PY) --target cache/decision/mlx_local --no-deps mlx==0.32.4 mlx-metal==0.32.4 mlx-lm==0.32.2

decision-score:
	$(DECISION_PY) -m room_or_screen.audio_decision
	$(DECISION_PY) -m room_or_screen.audio_projection

audio-decision: inputs test decision-setup
	$(PY) -m room_or_screen.temporal_inputs train
	$(PY) -m room_or_screen.external_audio
	$(MAKE) decision-score

export QUESTION ?= choice
audio-clip:
	@test -n "$$CLIP" || { echo 'Set CLIP to a local audio file'; exit 1; }
	$(DECISION_PY) -m room_or_screen.audio_projection --clip "$$CLIP" --question "$$QUESTION"

.PHONY: diverse diverse-inputs diverse-train diverse-score diverse-report diverse-clip
diverse-inputs:
	$(PY) -m room_or_screen.temporal_inputs train
	@test -f cache/physical/external_mulaw.npy && test -f cache/physical/speech_check.npy && test -f cache/physical/speech_train.npy || $(PY) -m room_or_screen.external_audio
	$(PY) -m room_or_screen.diverse_inputs

diverse-train:
	$(PY) -m room_or_screen.diverse_acoustic
	$(DECISION_PY) -m room_or_screen.diverse_connector

diverse-score:
	$(PY) -m room_or_screen.diverse_eval prepare
	$(DECISION_PY) -m room_or_screen.diverse_eval score

diverse-report:
	$(PY) -m room_or_screen.diverse_eval report
	$(PY) -m room_or_screen.diverse_verify

diverse: inputs test decision-setup diverse-inputs diverse-train diverse-score diverse-report

diverse-clip:
	@test -n "$$CLIP" || { echo 'Set CLIP to a local audio file'; exit 1; }
	$(DECISION_PY) -m room_or_screen.diverse_eval clip --clip "$$CLIP" --question "$$QUESTION"

.PHONY: diverse-linear-clip
diverse-linear-clip:
	@test -n "$$CLIP" || { echo 'Set CLIP to a local audio file'; exit 1; }
	$(PY) -m room_or_screen.diverse_eval clip --clip "$$CLIP" --linear

# Continue from the saved models and features produced by make diverse.
.PHONY: pairs pairs-inputs pairs-train pairs-score pairs-report pairs-clip
pairs-inputs:
	$(PY) -m room_or_screen.pair_inputs

pairs-train:
	$(DECISION_PY) -u -m room_or_screen.pair_train

pairs-score:
	$(DECISION_PY) -u -m room_or_screen.pair_eval score

pairs-report:
	$(PY) -m room_or_screen.pair_eval report
	$(PY) -m room_or_screen.pair_verify

pairs: test pairs-inputs pairs-train pairs-score pairs-report

pairs-clip:
	@test -n "$$CLIP" || { echo 'Set CLIP to a local audio file'; exit 1; }
	$(DECISION_PY) -m room_or_screen.pair_eval clip --clip "$$CLIP" --question "$$QUESTION"
