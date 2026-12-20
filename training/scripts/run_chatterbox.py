#!/usr/bin/env python3
"""
Fast, resumable, QA-verified Chatterbox Multilingual V3 synthesizer on md-dgx GB10.
Runs t3 in bfloat16 (~2.57 GB VRAM/worker) with speaker-grouped prepare_conditionals() caching.
Supports --num-shards N --shard-id K so 2 parallel workers run in ~5.2 GB total VRAM!
"""

import argparse
import gc
import json
import os
import re
import time
import warnings
from collections import defaultdict
from pathlib import Path

os.environ["TQDM_DISABLE"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import scipy.signal
import soundfile as sf
import torch
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

ROOT = Path.home() / "danglish-asr"
SYNTH_DIR = ROOT / "data" / "synthetic"
PLAN_PATH = SYNTH_DIR / "plan_chatterbox.jsonl"

WORD_RE = re.compile(r"[A-Za-zÆØÅæøåÉé0-9]+")

def trim_and_normalize(audio: np.ndarray, orig_sr: int = 24000, target_sr: int = 16000) -> np.ndarray:
    x = scipy.signal.resample_poly(audio.astype(np.float32), target_sr, orig_sr).astype(np.float32)
    idx = np.where(np.abs(x) > 0.006)[0]
    if len(idx) > 0:
        pad = int(0.05 * target_sr)
        x = x[max(0, idx[0] - pad):min(len(x), idx[-1] + pad)]
    # Add clean 40ms silence margins
    margin = np.zeros(int(0.04 * target_sr), dtype=np.float32)
    x = np.concatenate([margin, x, margin])
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.95:
        x = x * (0.95 / peak)
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    if 0.0 < rms < 0.025:
        gain = min(0.06 / rms, 0.92 / max(peak, 1e-6))
        x = x * gain
    return x

def partition_by_speaker(items: list[dict], num_shards: int, shard_id: int) -> list[dict]:
    """Greedy balanced partition of speaker groups across shards so each speaker's
    prepare_conditionals() is computed only ONCE."""
    by_spk = defaultdict(list)
    for it in items:
        by_spk[it["speaker_ref"]].append(it)
    groups = sorted(by_spk.items(), key=lambda kv: -len(kv[1]))
    shard_loads = [0] * num_shards
    shard_items = [[] for _ in range(num_shards)]
    for spk, grp in groups:
        k = min(range(num_shards), key=lambda i: shard_loads[i])
        shard_items[k].extend(grp)
        shard_loads[k] += len(grp)
    return shard_items[shard_id]

def check_existing(out_path: Path, n_words: int):
    if not (out_path.exists() and out_path.stat().st_size > 16000):
        return None
    try:
        info = sf.info(str(out_path))
        data, sr = sf.read(str(out_path), dtype="float32")
        dur = len(data) / sr
        rms = float(np.sqrt(np.mean(data ** 2)))
        wps = n_words / max(dur, 0.1)
        if sr == 16000 and info.channels == 1 and info.subtype == "PCM_16" and rms >= 0.008 and 1.5 <= dur <= 26.0 and 1.0 <= wps <= 4.8:
            return round(dur, 3), round(rms, 6)
    except Exception:
        pass
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--plan", type=str, default=str(PLAN_PATH))
    ap.add_argument("--use-bf16", action="store_true", default=True)
    args = ap.parse_args()

    t0 = time.time()
    all_items = [json.loads(l) for l in Path(args.plan).read_text(encoding="utf-8").splitlines() if l.strip()]
    my_items = partition_by_speaker(all_items, args.num_shards, args.shard_id)
    print(f"[CB shard {args.shard_id}/{args.num_shards}] Assigned {len(my_items)} clips", flush=True)

    # Load model
    model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    if args.use_bf16:
        model.t3.to(dtype=torch.bfloat16)
    torch.cuda.empty_cache()
    print(
        f"[CB shard {args.shard_id}] Loaded in {time.time()-t0:.1f}s | bf16={args.use_bf16} | "
        f"GPU alloc={torch.cuda.memory_allocated()/1e9:.2f}GB",
        flush=True,
    )

    res_path = SYNTH_DIR / f"results_cb_phase2_shard{args.shard_id}.jsonl"
    fail_path = SYNTH_DIR / f"failed_cb_phase2_shard{args.shard_id}.jsonl"

    cur_ref = None
    cur_exag = 0.5
    ok_cnt, fail_cnt, skip_cnt = 0, 0, 0
    tot_dur = 0.0
    t_gen0 = time.time()

    with open(res_path, "w", encoding="utf-8") as rf, open(fail_path, "w", encoding="utf-8") as ff:
        for idx, it in enumerate(my_items, 1):
            out_path = Path(it["audio_path"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            n_words = max(1, len(WORD_RE.findall(it["text"])))

            existing = check_existing(out_path, n_words)
            if existing is not None:
                dur, rms = existing
                skip_cnt += 1
                ok_cnt += 1
                tot_dur += dur
                rf.write(json.dumps({**it, "duration_s": dur, "rms": rms}, ensure_ascii=False) + "\n")
                rf.flush()
                continue

            ref = it["speaker_ref"]
            if ref != cur_ref:
                # Deterministic speaker-level exaggeration in [0.46, 0.54]
                cur_exag = round(0.46 + (hash(ref) % 9) * 0.01, 2)
                model.prepare_conditionals(ref, exaggeration=cur_exag)
                if args.use_bf16:
                    model.conds.t3 = model.conds.t3.to(dtype=torch.bfloat16)
                cur_ref = ref

            # Up to 3 attempts with QA validation
            saved = False
            last_err = ""
            attempts = [
                (it.get("temperature", 0.75), 2.0, 0.5),
                (0.68, 2.2, 0.5),
                (0.62, 2.3, 0.45),
            ]
            for temp, rep_pen, cfg_w in attempts:
                try:
                    with torch.inference_mode():
                        if args.use_bf16:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                wav_t = model.generate(
                                    it["text"],
                                    language_id=it.get("chatterbox_lang", "da"),
                                    audio_prompt_path=None,
                                    exaggeration=cur_exag,
                                    cfg_weight=cfg_w,
                                    temperature=temp,
                                    repetition_penalty=rep_pen,
                                )
                        else:
                            wav_t = model.generate(
                                it["text"],
                                language_id=it.get("chatterbox_lang", "da"),
                                audio_prompt_path=None,
                                exaggeration=cur_exag,
                                cfg_weight=cfg_w,
                                temperature=temp,
                                repetition_penalty=rep_pen,
                            )
                    audio = wav_t.squeeze().detach().cpu().float().numpy()
                    del wav_t
                    x = trim_and_normalize(audio, orig_sr=model.sr, target_sr=16000)
                    dur = len(x) / 16000.0
                    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
                    wps = n_words / max(dur, 0.1)
                    if 1.5 <= dur <= 26.0 and rms >= 0.008 and np.isfinite(rms) and 1.0 <= wps <= 4.8:
                        tmp = out_path.with_suffix(".tmp.wav")
                        sf.write(str(tmp), x, 16000, subtype="PCM_16")
                        tmp.replace(out_path)
                        ok_cnt += 1
                        tot_dur += dur
                        rf.write(json.dumps({**it, "duration_s": round(dur, 3), "rms": round(rms, 6)}, ensure_ascii=False) + "\n")
                        rf.flush()
                        saved = True
                        break
                    else:
                        last_err = f"qa_fail:dur={dur:.2f},rms={rms:.5f},wps={wps:.2f}"
                except Exception as e:
                    last_err = f"{type(e).__name__}: {str(e)[:180]}"

            if not saved:
                fail_cnt += 1
                ff.write(json.dumps({**it, "error": last_err}, ensure_ascii=False) + "\n")
                ff.flush()

            if idx % 25 == 0 or idx == len(my_items):
                gen_done = idx - skip_cnt
                dt = time.time() - t_gen0
                spd = dt / max(gen_done, 1)
                eta = (len(my_items) - idx) * spd
                print(
                    f"[CB shard {args.shard_id}] {idx}/{len(my_items)} | ok={ok_cnt} fail={fail_cnt} | "
                    f"audio={tot_dur/3600:.2f}h | {spd:.2f}s/clip | ETA={eta/60:.1f}m | "
                    f"peakGPU={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[CB shard {args.shard_id}] DONE in {(time.time()-t0)/60:.1f}m | "
        f"ok={ok_cnt} fail={fail_cnt} audio={tot_dur/3600:.2f}h | GPU={torch.cuda.memory_allocated()/1e9:.3f}GB",
        flush=True,
    )

if __name__ == "__main__":
    main()
