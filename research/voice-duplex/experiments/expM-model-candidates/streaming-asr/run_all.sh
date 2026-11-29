#!/usr/bin/env bash
# Run every candidate sequentially (one process each, so peak RSS and timing are not shared). PY = interpreter with the pinned packages.
PY="${PY:-python}"
cd "$(dirname "$0")"
for c in ${CANDS:-nemotron_speech_stream nemotron_3.5_stream pku_default pku_L5600_C560_R0 pku_L5600_C560_R560 pku_L5600_C160_R0 pku_L5600_C160_R160 pku_L2000_C320_R320 moonshine_tiny moonshine_small moonshine_medium whisper_base_prefix500 whisper_base_prefix1000 parakeet_sherpa_prefix500}; do
  "$PY" stream_sim.py "$c" 2>&1 | grep " ok \| FAILED\|Traceback\|Error"
done
