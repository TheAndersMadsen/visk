#!/usr/bin/env bash
export DANGLISH_ROOT="$HOME/danglish-asr"
export PATH="$DANGLISH_ROOT/bin:$DANGLISH_ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$DANGLISH_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_ENABLE_HF_TRANSFER=1
