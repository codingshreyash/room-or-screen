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
