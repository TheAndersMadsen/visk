import os, sys, traceback
from pathlib import Path
from danish_asr_leaderboard.datasets import DATASETS
cache = Path(os.path.expanduser("~/danglish-asr/research/lb_audio_cache_probe"))
cache.mkdir(parents=True, exist_ok=True)
for name in ["fleurs", "coral_read_aloud", "coral_conversation", "ftspeech"]:
    try:
        rows = DATASETS[name].loader(cache, 2)
        print("ACCESS_OK", name, len(rows), rows[0]["reference_text"][:80])
    except Exception as e:
        print("ACCESS_FAIL", name, type(e).__name__, str(e)[:300].replace("\n", " "))
