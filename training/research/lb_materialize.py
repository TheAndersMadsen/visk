"""Materialise leaderboard test sets (download + transcode to 16 kHz WAV) into the shared cache."""
import os, sys, time
from pathlib import Path
from danish_asr_leaderboard.datasets import DATASETS
cache = Path(os.path.expanduser("~/danglish-asr/research/lb_audio_cache"))
cache.mkdir(parents=True, exist_ok=True)
for name in sys.argv[1:]:
    t0 = time.time()
    try:
        rows = DATASETS[name].loader(cache, 0)
        print(f"MATERIALISED {name} rows={len(rows)} in {time.time()-t0:.0f}s", flush=True)
    except Exception as e:
        print(f"MATERIALISE_FAIL {name} {type(e).__name__} {str(e)[:300]}", flush=True)
