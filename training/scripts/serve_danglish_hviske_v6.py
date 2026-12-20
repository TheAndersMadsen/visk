#!/usr/bin/env python3
"""
OpenAI-Compatible Local / Tailscale HTTP Server for `hviske_v6_danglish_v1` (or `syvai/hviske-v6`).

Zero external web-framework dependencies (uses Python stdlib `http.server.ThreadingHTTPServer` +
`email.parser.BytesParser`), runs cleanly inside `~/danglish-asr/.venv/bin/python`!

Endpoints:
  - `POST /v1/audio/transcriptions` : OpenAI Whisper Audio API compatible!
      * Accepts `multipart/form-data` (`file`, `model`, `language`, `prompt`,
        `response_format` in `json|text|verbose_json|srt|vtt`, `temperature`, `cased`, `punctuated`)
      * Also accepts raw audio bodies (`audio/*` or `application/octet-stream`)
      * Decodes WAV/FLAC/OGG via `soundfile` in-memory, and MP3/M4A/WEBM/OPUS via `ffmpeg`/`librosa`
      * Serializes GPU inference cleanly via a thread lock while decoding uploads concurrently
  - `GET  /v1/models`               : OpenAI-compatible model listing
  - `GET  /health`                  : Health, uptime, VRAM, and throughput status

Example (Tailscale / local):
  ~/danglish-asr/.venv/bin/python ~/danglish-asr/scripts/serve_danglish_hviske_v6.py \\
      --model ~/danglish-asr/models/exports/hviske_v6_danglish_v1 \\
      --host 0.0.0.0 --port 8178 --device cuda --dtype bf16

Client curl example:
  curl -X POST http://md-dgx:8178/v1/audio/transcriptions \\
      -F file=@clip.wav -F model=hviske-v6-danglish-v1 -F response_format=json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from email.parser import BytesParser
from email.policy import default as email_policy_default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_hviske_v6_danglish import (  # noqa: E402
    SAMPLE_RATE,
    load_hviske_v6,
    release_cuda,
)


def _find_ffmpeg() -> Optional[str]:
    root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    local_bin = root / "bin" / "ffmpeg"
    if local_bin.exists():
        return str(local_bin)
    return shutil.which("ffmpeg")


def decode_audio_bytes_16k(data: bytes, filename: str = "audio.wav") -> Tuple[np.ndarray, float]:
    """Decode arbitrary audio bytes to mono 16 kHz float32 waveform + duration in seconds."""
    if not data:
        raise ValueError("Empty audio payload.")

    # Fast in-memory path via soundfile (WAV/FLAC/OGG/AIFF)
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
        wav = np.ascontiguousarray(wav, dtype=np.float32)
        return wav, len(wav) / float(SAMPLE_RATE)
    except Exception:
        pass

    suffix = Path(filename or "audio.bin").suffix or ".bin"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp_in:
        tmp_in.write(data)
        tmp_in.flush()

        # Fallback 1: ffmpeg -> 16 kHz mono float32 PCM on stdout
        ffmpeg_bin = _find_ffmpeg()
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                tmp_in.name,
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "pipe:1",
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc.returncode == 0 and proc.stdout:
                wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
                return wav, len(wav) / float(SAMPLE_RATE)

        # Fallback 2: librosa
        import librosa
        wav, _ = librosa.load(tmp_in.name, sr=SAMPLE_RATE, mono=True)
        wav = np.ascontiguousarray(wav, dtype=np.float32)
        return wav, len(wav) / float(SAMPLE_RATE)


def parse_multipart_form(content_type: str, body: bytes) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes]]]:
    """Parse RFC 2046 multipart/form-data without deprecated `cgi`."""
    raw_msg = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    )
    msg = BytesParser(policy=email_policy_default).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise ValueError("Expected multipart/form-data payload.")

    fields: Dict[str, str] = {}
    files: Dict[str, Tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        cd = part.get("Content-Disposition")
        if not cd:
            continue
        name = part.get_param("name", header="Content-Disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[str(name)] = (str(filename), payload)
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[str(name)] = payload.decode(charset, errors="replace")
    return fields, files


def _parse_optional_bool(val: Optional[str], default: Optional[bool]) -> Optional[bool]:
    if val is None or val == "":
        return default
    low = val.strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    if low in ("auto", "none", "null"):
        return None
    return default


def _format_srt_timestamp(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000.0)))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def _format_vtt_timestamp(seconds: float) -> str:
    return _format_srt_timestamp(seconds).replace(",", ".")


class HviskeTranscriber:
    """Thread-safe wrapper around `HviskeASR` with clean lifecycle and stats."""

    def __init__(
        self,
        *,
        model_ref: str,
        lora_dir: Optional[str] = None,
        model_alias: str = "hviske-v6-danglish-v1",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        num_beams: int = 2,
        batch_size: int = 8,
        max_new_tokens: int = 440,
        default_cased: Optional[bool] = True,
        default_punctuated: Optional[bool] = True,
    ):
        self.model_ref = model_ref
        self.lora_dir = lora_dir
        self.model_alias = model_alias
        self.device = device
        self.dtype = dtype
        self.num_beams = int(num_beams)
        self.batch_size = int(batch_size)
        self.max_new_tokens = int(max_new_tokens)
        self.default_cased = default_cased
        self.default_punctuated = default_punctuated

        self._lock = threading.Lock()
        self.started_at = time.time()
        self.requests_served = 0
        self.total_audio_s = 0.0
        self.total_infer_s = 0.0

        print(
            f"[serve] Loading '{model_alias}' from {model_ref}"
            + (f" + lora={lora_dir}" if lora_dir else "")
            + f" (device={device}, dtype={dtype})...",
            flush=True,
        )
        self.model, self.tokenizer, self.snap_dir, self.classes = load_hviske_v6(
            model_ref,
            dtype=dtype,
            device=device,
            lora_dir=lora_dir,
            merge_lora=bool(lora_dir),
        )
        self.model.eval()
        self.asr = self.classes["HviskeASR"](self.model, self.tokenizer, device=device, dtype=dtype)
        print(f"[serve] Model ready! snapshot={self.snap_dir}", flush=True)

    def transcribe_wave(
        self,
        wav: np.ndarray,
        *,
        cased: Optional[bool] = None,
        punctuated: Optional[bool] = None,
        temperature: float = 0.0,
        use_defaults: bool = True,
    ) -> Tuple[str, float]:
        if use_defaults:
            c_flag = self.default_cased if cased is None else cased
            p_flag = self.default_punctuated if punctuated is None else punctuated
        else:
            c_flag = cased
            p_flag = punctuated

        gen_kw: Dict[str, Any] = {"max_new_tokens": self.max_new_tokens}
        if temperature and temperature > 0.0:
            gen_kw["do_sample"] = True
            gen_kw["temperature"] = float(temperature)
            gen_kw["num_beams"] = 1
        else:
            gen_kw["do_sample"] = False
            gen_kw["num_beams"] = self.num_beams

        t0 = time.time()
        with self._lock:
            with torch.inference_mode():
                text = self.asr.transcribe(
                    wav,
                    batch_size=self.batch_size,
                    cased=c_flag,
                    punctuated=p_flag,
                    **gen_kw,
                )
        infer_s = time.time() - t0
        audio_s = len(wav) / float(SAMPLE_RATE)
        self.requests_served += 1
        self.total_audio_s += audio_s
        self.total_infer_s += infer_s
        return str(text or "").strip(), infer_s

    def health_payload(self) -> Dict[str, Any]:
        vram_gb = (
            round(torch.cuda.memory_allocated() / 1e9, 3)
            if (self.device.startswith("cuda") and torch.cuda.is_available())
            else None
        )
        return {
            "status": "ok",
            "ready": True,
            "model": self.model_alias,
            "model_ref": self.model_ref,
            "arch": "WhisperQwenForASR",
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
            "default_cased": self.default_cased,
            "default_punctuated": self.default_punctuated,
            "num_beams": self.num_beams,
            "uptime_s": round(time.time() - self.started_at, 1),
            "requests_served": self.requests_served,
            "avg_rtfx": round(self.total_audio_s / max(self.total_infer_s, 1e-6), 2) if self.requests_served else None,
            "vram_allocated_gb": vram_gb,
        }

    def close(self) -> None:
        release_cuda(self.asr, self.model, self.tokenizer)


def create_server(
    transcriber: HviskeTranscriber,
    *,
    host: str = "127.0.0.1",
    port: int = 8178,
    api_key: Optional[str] = None,
    max_upload_mb: int = 100,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    max_bytes = int(max_upload_mb) * 1024 * 1024

    class HviskeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if not quiet:
                sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
            raw = text.encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            if auth == f"Bearer {api_key}":
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": {"message": "Invalid or missing Bearer token."}})
            return False

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/healthz"):
                self._send_json(HTTPStatus.OK, transcriber.health_payload())
                return
            if path == "/v1/models":
                if not self._check_auth():
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": transcriber.model_alias,
                                "object": "model",
                                "created": int(transcriber.started_at),
                                "owned_by": "danglish-asr",
                            }
                        ],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/audio/transcriptions", "/audio/transcriptions"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {path}"}})
                return
            if not self._check_auth():
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid Content-Length"}})
                return
            if content_len <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Empty request body"}})
                return
            if content_len > max_bytes:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": {"message": f"Upload exceeds {max_upload_mb} MB limit"}},
                )
                return

            body = self.rfile.read(content_len)
            content_type = self.headers.get("Content-Type", "")

            fields: Dict[str, str] = {}
            filename = "audio.wav"
            audio_bytes = b""

            try:
                if "multipart/form-data" in content_type.lower():
                    fields, files = parse_multipart_form(content_type, body)
                    if "file" not in files:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": {"message": "Missing multipart field 'file'"}},
                        )
                        return
                    filename, audio_bytes = files["file"]
                else:
                    audio_bytes = body
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Malformed request: {exc}"}})
                return

            response_format = (fields.get("response_format") or "json").strip().lower()
            if response_format not in ("json", "text", "verbose_json", "srt", "vtt"):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": {"message": f"Unsupported response_format: {response_format}"}},
                )
                return

            try:
                temperature = float(fields.get("temperature") or 0.0)
            except ValueError:
                temperature = 0.0

            has_cased_override = "cased" in fields
            has_punc_override = "punctuated" in fields
            cased_val = _parse_optional_bool(fields.get("cased"), transcriber.default_cased) if has_cased_override else transcriber.default_cased
            punc_val = _parse_optional_bool(fields.get("punctuated"), transcriber.default_punctuated) if has_punc_override else transcriber.default_punctuated

            try:
                wav, dur_s = decode_audio_bytes_16k(audio_bytes, filename=filename)
                text, infer_s = transcriber.transcribe_wave(
                    wav,
                    cased=cased_val,
                    punctuated=punc_val,
                    temperature=temperature,
                    use_defaults=False,
                )
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": {"message": f"Transcription failed: {exc}"}},
                )
                return

            rtfx = round(dur_s / max(infer_s, 1e-6), 2)
            if not quiet:
                preview = text[:90] + ("..." if len(text) > 90 else "")
                print(
                    f"[transcribe] file={filename!r} dur={dur_s:.2f}s infer={infer_s*1000:.1f}ms "
                    f"({rtfx:.1f}x RTFx) fmt={response_format} text={preview!r}",
                    flush=True,
                )

            if response_format == "json":
                self._send_json(HTTPStatus.OK, {"text": text})
            elif response_format == "text":
                self._send_text(HTTPStatus.OK, text + "\n")
            elif response_format == "srt":
                srt = f"1\n{_format_srt_timestamp(0.0)} --> {_format_srt_timestamp(dur_s)}\n{text}\n\n"
                self._send_text(HTTPStatus.OK, srt)
            elif response_format == "vtt":
                vtt = f"WEBVTT\n\n{_format_vtt_timestamp(0.0)} --> {_format_vtt_timestamp(dur_s)}\n{text}\n"
                self._send_text(HTTPStatus.OK, vtt, content_type="text/vtt; charset=utf-8")
            else:
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "task": "transcribe",
                        "language": fields.get("language") or "da",
                        "duration": round(dur_s, 3),
                        "text": text,
                        "segments": [
                            {
                                "id": 0,
                                "seek": 0,
                                "start": 0.0,
                                "end": round(dur_s, 3),
                                "text": text,
                            }
                        ],
                        "model": fields.get("model") or transcriber.model_alias,
                        "inference_ms": round(infer_s * 1000.0, 2),
                        "rtfx": rtfx,
                    },
                )

    class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return _ReusableThreadingHTTPServer((host, int(port)), HviskeHandler)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    p = argparse.ArgumentParser(
        description="OpenAI-compatible /v1/audio/transcriptions HTTP server for hviske_v6_danglish_v1."
    )
    p.add_argument(
        "--model",
        default=str(root / "models/exports/hviske_v6_danglish_v1"),
        help="Path to merged hviske_v6_danglish_v1 dir or HF repo ID (e.g. syvai/hviske-v6)",
    )
    p.add_argument("--lora-dir", default="", help="Optional unmerged PEFT LoRA directory")
    p.add_argument("--model-alias", default="hviske-v6-danglish-v1", help="Model ID reported by /v1/models")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 or Tailscale IP for remote access)")
    p.add_argument("--port", type=int, default=8178, help="Bind port (default: 8178)")
    p.add_argument("--device", default=None, help="Device: cuda or cpu (default: auto)")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Precision (default: bf16)")
    p.add_argument("--num-beams", type=int, default=2, help="Beam size (default: 2)")
    p.add_argument("--batch-size", type=int, default=8, help="Internal chunk batch size for >30s audio (default: 8)")
    p.add_argument("--max-new-tokens", type=int, default=440)
    p.add_argument("--cased", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--punctuated", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--auto-style", action="store_true", help="Disable explicit cased/punctuated tokens (auto style)")
    p.add_argument("--api-key", default=os.environ.get("HVISKE_API_KEY", ""), help="Optional Bearer API key")
    p.add_argument("--max-upload-mb", type=int, default=100)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if device == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    transcriber = HviskeTranscriber(
        model_ref=args.model,
        lora_dir=args.lora_dir or None,
        model_alias=args.model_alias,
        device=device,
        dtype=dtype,
        num_beams=args.num_beams,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        default_cased=None if args.auto_style else args.cased,
        default_punctuated=None if args.auto_style else args.punctuated,
    )
    server = create_server(
        transcriber,
        host=args.host,
        port=args.port,
        api_key=args.api_key or None,
        max_upload_mb=args.max_upload_mb,
    )

    def _shutdown_handler(signum, _frame):
        print(f"\n[serve] Received signal {signum}, shutting down cleanly...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)

    actual_host, actual_port = server.server_address
    print(
        f"[serve] Listening on http://{actual_host}:{actual_port} "
        f"(POST /v1/audio/transcriptions, GET /v1/models, GET /health)",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        transcriber.close()
        print("[serve] Shutdown complete.", flush=True)


if __name__ == "__main__":
    main()
