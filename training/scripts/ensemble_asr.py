#!/usr/bin/env python3
"""
Shared-beam log-linear ensemble of Whisper-family models.

Generalises the Edda v0.2 duo decoder (Apache-2.0, danish-foundation-models/edda-v0.2-duo:
one beam search, every member scores the same beam prefixes, log-probabilities are averaged
before pruning) from two fixed models to N members with arbitrary weights. All members must
share the Whisper large-v3 tokenizer (large-v3, large-v3-turbo and their fine-tunes do).

Used here as (a) the teacher that labels unlabelled Danglish audio for distillation and
(b) a maximum-accuracy offline decoder.

Style-aware members (--plain-members): a member fine-tuned on unpunctuated, lower-cased
transcripts (Edda) would veto every comma, full stop and sentence-initial capital in a plain
log-linear mix. Such a member therefore votes on the words only: it inherits the punctuation
probability mass from the member that runs the beam, and its probability for a word counts for
both capitalisations of that word.

CLI: transcribe a JSONL manifest (clip_id, audio_path[, duration_s, episode_id]) into a
resumable JSONL of hypotheses, each with the joint score of the winning beam (mean mixed
log-probability per generated token). No n-best lists: Whisper's generate() implements
num_return_sequences by repeating the inputs, which only returns the same beam several times.

  ensemble_asr.py --members edda=danish-foundation-models/edda-v0.2:0.4 \
                            ours=/path/to/export:0.4 stock=openai/whisper-large-v3-turbo:0.2 \
                  --manifest clips.jsonl --out hyps.jsonl --num-beams 5 --language da
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import LogitsProcessor, WhisperForConditionalGeneration, WhisperProcessor
from transformers.cache_utils import DynamicLayer

SR = 16_000
WINDOW = 30 * SR
PROMPT_MAX_TOKENS = 223
DEC_MAX_POSITIONS = 448


class JointLogits(LogitsProcessor):
    """Mixes the generating model's log-probs with those of the other members for the same
    prefixes: out = w0 * scores + sum_i w_i * logp_i. Every other member keeps its own KV
    cache, which follows the beams by matching each row's prefix to last step's rows."""

    def __init__(self, others, weights, w_primary, feats, rows_per_input: int, greedy: bool,
                 plain=None, style=None, share_prefix: bool = False):
        self.others, self.weights, self.w0 = others, weights, w_primary
        self.share_prefix = share_prefix and rows_per_input > 1
        self.k, self.greedy = rows_per_input, greedy
        self.plain = list(plain) if plain is not None else [False] * len(others)
        self.style = style            # (punct_mask [V] bool, flip [V] long, has_flip [V] bool)
        self.encs = []
        with torch.no_grad():
            for m in others:
                enc = m.model.encoder(feats.to(m.dtype)).last_hidden_state
                self.encs.append(enc.repeat_interleave(rows_per_input, 0))
        self.caches = [None] * len(others)
        self.prev = None

    @torch.no_grad()
    def __call__(self, input_ids, scores):
        n_rows = input_ids.shape[0]
        assert n_rows == self.encs[0].shape[0] if self.encs else True, (input_ids.shape,)
        # Greedy search hands processors raw logits; beam search hands log-probs.
        base = scores.float().log_softmax(-1) if self.greedy else scores.float()
        mixed = self.w0 * base
        fresh = self.prev is None or input_ids.shape[1] != self.prev.shape[1] + 1
        idx = None
        if not fresh:
            # each row's prefix is one of last step's rows of the same input: find it on the GPU
            k = self.k
            g = n_rows // k
            cur = input_ids[:, :-1].reshape(g, k, 1, -1)
            eq = (cur == self.prev.reshape(g, 1, k, -1)).all(-1)            # [g, k(new), k(prev)]
            if bool(eq.any(-1).all()):
                first = eq.to(torch.int8).argmax(-1)                         # first matching prev row
                idx = (torch.arange(g, device=input_ids.device)[:, None] * k + first).reshape(-1)
            else:  # prefix not seen last step: recompute from scratch
                fresh = True
        for j, m in enumerate(self.others):
            if fresh:
                logits = self._fresh(j, m, input_ids)
            else:
                self.caches[j].reorder_cache(idx)
                out = m(encoder_outputs=(self.encs[j],), decoder_input_ids=input_ids[:, -1:],
                        past_key_values=self.caches[j], use_cache=True)
                self.caches[j] = out.past_key_values
                logits = out.logits[:, -1]
            lp = logits.float().log_softmax(-1)[:, : scores.shape[1]]
            if self.plain[j]:
                lp = self._words_only(lp, base)
            mixed = mixed + self.weights[j] * lp
        self.prev = input_ids
        return mixed.to(scores.dtype)

    def _fresh(self, j, m, input_ids):
        """Member j over the whole prefix. When every beam of an input holds the same prefix (the
        first step), run one row per input and keep the prefix keys/values shared (see
        PrefixSharedLayer); otherwise every row on its own."""
        k = self.k
        if self.share_prefix and input_ids.shape[0] % k == 0:
            ids = input_ids[::k]
            if torch.equal(ids.repeat_interleave(k, 0), input_ids):
                out = m(encoder_outputs=(self.encs[j][::k],), decoder_input_ids=ids, use_cache=True)
                pkv = out.past_key_values
                sa = pkv.self_attention_cache
                sa.layers = [PrefixSharedLayer(l.keys, l.values) for l in sa.layers]
                self.caches[j] = pkv
                return out.logits[:, -1].repeat_interleave(k, 0)
        out = m(encoder_outputs=(self.encs[j],), decoder_input_ids=input_ids, use_cache=True)
        self.caches[j] = out.past_key_values
        return out.logits[:, -1]

    def _words_only(self, lp, base):
        """Member votes on words only: punctuation mass comes from the beam-running member,
        and each word's probability covers both capitalisations of its first letter."""
        punct, flip, has_flip = self.style
        ninf = float("-inf")
        pi = torch.logsumexp(base.masked_fill(~punct, ninf), -1, keepdim=True).exp().clamp(max=1 - 1e-4)
        own = torch.logsumexp(lp.masked_fill(~punct, ninf), -1, keepdim=True).exp().clamp(max=1 - 1e-4)
        folded = torch.where(has_flip, torch.logaddexp(lp, lp[:, flip]), lp)
        words = folded - torch.log1p(-own) + torch.log1p(-pi)
        return torch.where(punct, base, words)


def skip_cross_attention_reorder() -> None:
    """Beam search reorders every layer cache by beam index after each step. In an encoder-decoder
    model the cross-attention keys/values of all beams of one input are identical (one encoder
    output) and beam indices never leave their input, so that reorder is an exact no-op that
    copies beams x batch x frames x layers of keys and values per step (Whisper large-v3 decoders,
    beam 5, batch 16: ~2.5 GB per member per step). Only the self-attention cache is reordered.
    The ensemble's own row matching also stays within each input (see JointLogits)."""
    from transformers.cache_utils import EncoderDecoderCache
    if getattr(EncoderDecoderCache, "_self_attention_only_reorder", False):
        return

    def reorder_cache(self, beam_idx):
        self.self_attention_cache.reorder_cache(beam_idx)

    EncoderDecoderCache.reorder_cache = reorder_cache
    EncoderDecoderCache._self_attention_only_reorder = True


_CROSS_BEAMS = 1                  # beams per input of the generate() call in progress
_GROUP_CHECK: dict = {}


def _beam_group(states: torch.Tensor, k: int) -> int:
    """k when states (encoder output fed to cross-attention) is a beam expansion, i.e. every k
    consecutive rows are copies of one row; else 1 (e.g. Whisper's language detection pass)."""
    if k <= 1 or states.shape[0] % k:
        return 1
    key = (states.data_ptr(), tuple(states.shape), k)
    g = _GROUP_CHECK.get(key)
    if g is None:
        g = k if torch.equal(states[::k].repeat_interleave(k, 0), states) else 1
        _GROUP_CHECK[key] = g
    return g


def share_cross_attention_across_beams() -> None:
    """Decoder cross-attention keys/values are computed once per input instead of once per beam,
    and the beams' queries attend to them together (cross-attention has no mask, so folding the
    beams into the query axis gives the same attention). Beam search then reads each input's
    cross-attention cache once per step instead of num_beams times: for Whisper large-v3 (32
    decoder layers) that is ~245 MB per input instead of ~1.2 GB at beam 5. Requires
    skip_cross_attention_reorder() (the shared cache has one row per input)."""
    import torch.nn.functional as F
    from transformers.cache_utils import EncoderDecoderCache
    from transformers.models.whisper import modeling_whisper as MW
    if getattr(MW.WhisperAttention, "_beam_shared_cross", False):
        return
    orig = MW.WhisperAttention.forward

    def forward(self, hidden_states, key_value_states=None, cache=None, attention_mask=None,
                output_attentions=False, **kwargs):
        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.pop("past_key_values")
        if (key_value_states is None or _CROSS_BEAMS <= 1 or attention_mask is not None
                or output_attentions or self.training):
            return orig(self, hidden_states, key_value_states=key_value_states, cache=cache,
                        attention_mask=attention_mask, output_attentions=output_attentions, **kwargs)
        bq, lq = hidden_states.shape[:2]
        h, d = self.num_heads, self.head_dim
        query = (self.q_proj(hidden_states) * self.scaling).view(bq, lq, h, d).transpose(1, 2)
        cross, is_updated = None, False
        if isinstance(cache, EncoderDecoderCache):
            is_updated = cache.is_updated.get(self.layer_idx)
            cache.is_updated[self.layer_idx] = True
            cross = cache.cross_attention_cache
        if cross is not None and is_updated:
            key = cross.layers[self.layer_idx].keys
            value = cross.layers[self.layer_idx].values
        else:
            g = _beam_group(key_value_states, _CROSS_BEAMS)
            src = key_value_states[::g] if g > 1 else key_value_states
            key = self.k_proj(src).view(src.shape[0], -1, h, d).transpose(1, 2).contiguous()
            value = self.v_proj(src).view(src.shape[0], -1, h, d).transpose(1, 2).contiguous()
            if cross is not None:
                key, value = cross.update(key, value, self.layer_idx)
        bkv = key.shape[0]
        g = bq // bkv
        assert g * bkv == bq, (bq, bkv)
        if g > 1:
            q = query.reshape(bkv, g, h, lq, d).permute(0, 2, 1, 3, 4).reshape(bkv, h, g * lq, d)
        else:
            q = query
        out = F.scaled_dot_product_attention(q, key, value, attn_mask=None, dropout_p=0.0, scale=1.0)
        if g > 1:
            out = out.reshape(bkv, h, g, lq, d).permute(0, 2, 3, 1, 4).reshape(bq, lq, h * d)
        else:
            out = out.transpose(1, 2).reshape(bq, lq, h * d)
        return self.out_proj(out), None

    MW.WhisperAttention.forward = forward
    MW.WhisperAttention._beam_shared_cross = True



class PrefixSharedLayer(DynamicLayer):
    """Self-attention cache of one decoder layer of a JointLogits member whose first P positions
    (previous-text prompt + start tokens) are the same for every beam of one input. Those are
    stored once per input ([inputs, heads, P, dim]); only the generated tokens are kept per beam
    ([inputs*beams, heads, t, dim]), so a beam reorder copies t positions instead of P + t and
    the prompt is read once per input instead of once per beam. Written and read only by the
    attention patch of share_prompt_prefix_across_beams()."""
    is_sliding = False
    is_compileable = False
    is_croppable = False

    def __init__(self, keys, values):
        super().__init__()
        self.prefix_k, self.prefix_v = keys, values
        self.keys = self.values = None
        self.device = keys.device
        self.is_initialized = True

    def get_seq_length(self) -> int:
        return self.prefix_k.shape[-2] + (0 if self.keys is None else self.keys.shape[-2])

    def get_mask_sizes(self, query_length: int):
        return self.get_seq_length() + query_length, 0

    def get_max_length(self) -> int:
        return -1

    def append(self, k_new, v_new):
        if self.keys is None:
            self.keys, self.values = k_new, v_new
        else:
            self.keys = torch.cat([self.keys, k_new], dim=-2)
            self.values = torch.cat([self.values, v_new], dim=-2)
        return self.keys, self.values

    def reorder_cache(self, beam_idx) -> None:
        if self.keys is not None:
            self.keys = self.keys.index_select(0, beam_idx)
            self.values = self.values.index_select(0, beam_idx)

    def update(self, *a, **kw):
        raise RuntimeError("PrefixSharedLayer is written by the prefix-sharing attention patch only")


def share_prompt_prefix_across_beams() -> None:
    """One-token decoder self-attention over a PrefixSharedLayer: scores against the per-input
    prefix (beams folded into the query axis) and against the per-beam generated tokens go
    through one softmax, which is the same attention as over the concatenated keys."""
    from transformers.cache_utils import EncoderDecoderCache
    from transformers.models.whisper import modeling_whisper as MW
    if getattr(MW.WhisperAttention, "_prefix_shared", False):
        return
    prev = MW.WhisperAttention.forward

    def forward(self, hidden_states, key_value_states=None, cache=None, attention_mask=None,
                output_attentions=False, **kwargs):
        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.pop("past_key_values")
        lay = None
        if (key_value_states is None and isinstance(cache, EncoderDecoderCache)
                and hidden_states.shape[1] == 1 and not output_attentions and not self.training):
            layers = getattr(cache.self_attention_cache, "layers", None)
            if layers is not None and self.layer_idx < len(layers) and isinstance(layers[self.layer_idx], PrefixSharedLayer):
                lay = layers[self.layer_idx]
        if lay is None:
            return prev(self, hidden_states, key_value_states=key_value_states, cache=cache,
                        attention_mask=attention_mask, output_attentions=output_attentions, **kwargs)
        bq = hidden_states.shape[0]
        h, d = self.num_heads, self.head_dim
        q = (self.q_proj(hidden_states) * self.scaling).view(bq, 1, h, d).transpose(1, 2)    # [R, h, 1, d]
        kn = self.k_proj(hidden_states).view(bq, 1, h, d).transpose(1, 2).contiguous()
        vn = self.v_proj(hidden_states).view(bq, 1, h, d).transpose(1, 2).contiguous()
        ks, vs = lay.append(kn, vn)                                                           # [R, h, t, d]
        n_in = lay.prefix_k.shape[0]
        k = bq // n_in
        assert k * n_in == bq, (bq, n_in)
        P = lay.prefix_k.shape[-2]
        qg = q.reshape(n_in, k, h, d).transpose(1, 2)                                         # [G, h, k, d]
        sp = torch.matmul(qg, lay.prefix_k.transpose(-1, -2))                                 # [G, h, k, P]
        ss = torch.matmul(q, ks.transpose(-1, -2)).reshape(n_in, k, h, -1).transpose(1, 2)    # [G, h, k, t]
        att = torch.cat([sp, ss], dim=-1).float().softmax(-1).to(q.dtype)
        out_p = torch.matmul(att[..., :P], lay.prefix_v)                                      # [G, h, k, d]
        att_s = att[..., P:].transpose(1, 2).reshape(bq, h, 1, -1)                            # [R, h, 1, t]
        out_s = torch.matmul(att_s, vs)                                                       # [R, h, 1, d]
        out = out_p.transpose(1, 2).reshape(bq, h, d) + out_s.reshape(bq, h, d)
        return self.out_proj(out.reshape(bq, 1, h * d)), None

    MW.WhisperAttention.forward = forward
    MW.WhisperAttention._prefix_shared = True

PUNCT_CHARS = set('.,?!;:…"«»“”')


def style_tables(tok, vocab_size: int, device):
    """punct[t]: token is pure sentence punctuation; flip[t]: the token that differs only in the
    case of its first letter (itself when there is none)."""
    n_text = min(int(tok.eos_token_id), vocab_size)
    texts = [tok.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False) for i in range(n_text)]
    index: dict[str, int] = {}
    for i, t in enumerate(texts):
        index.setdefault(t, i)
    punct = torch.zeros(vocab_size, dtype=torch.bool)
    flip = torch.arange(vocab_size)
    for i, t in enumerate(texts):
        core = t.strip()
        if core and all(c in PUNCT_CHARS for c in core):
            punct[i] = True
            continue
        p = 1 if t[:1] == " " else 0
        if len(t) > p and t[p].isalpha():
            j = index.get(t[:p] + t[p].swapcase() + t[p + 1:])
            if j is not None and j != i:
                flip[i] = j
    has_flip = flip != torch.arange(vocab_size)
    return punct.to(device), flip.to(device), has_flip.to(device)


class WhisperEnsemble:
    def __init__(self, members: list[tuple[str, str, float]], device: str = "cuda",
                 dtype: torch.dtype = torch.float16, plain_members: tuple[str, ...] = (),
                 cross_reorder: bool = False, share_cross: bool = True, share_prefix: bool = True):
        """members: (name, model path or repo id, weight). The first member runs the beam search.
        plain_members: names of members that write without punctuation / sentence casing.
        cross_reorder: keep transformers' (redundant) reorder of the cross-attention cache."""
        assert members, "need at least one member"
        if not cross_reorder:
            skip_cross_attention_reorder()
            if share_cross:
                share_cross_attention_across_beams()
                if share_prefix:
                    share_prompt_prefix_across_beams()
        self.share_prefix = share_prefix and share_cross and not cross_reorder
        tot = sum(w for _, _, w in members)
        self.names = [n for n, _, _ in members]
        self.weights = [w / tot for _, _, w in members]
        self.device, self.dtype = device, dtype
        self.models = []
        for name, ref, _ in members:
            m = WhisperForConditionalGeneration.from_pretrained(ref, dtype=dtype)
            m.config.apply_spec_augment = False
            m.eval().to(device)
            self.models.append(m)
        self.processor = WhisperProcessor.from_pretrained(members[0][1])
        self.tok = self.processor.tokenizer
        self.sot = self.models[0].config.decoder_start_token_id
        self._fe_device = device if str(device).startswith("cuda") else ""
        vocab = {m.config.vocab_size for m in self.models}
        assert len(vocab) == 1, f"members disagree on vocabulary size: {vocab}"
        unknown = set(plain_members) - set(self.names)
        assert not unknown, f"--plain-members not among members: {unknown}"
        self.plain = [n in plain_members for n in self.names]
        assert not self.plain[0], "the first member runs the beam and must be a punctuating model"
        self.style = None
        if any(self.plain):
            self.style = style_tables(self.tok, vocab.pop(), device)
            print(f"[ensemble] style tables: punctuation tokens={int(self.style[0].sum())} "
                  f"case pairs={int(self.style[2].sum())} plain={[n for n, p in zip(self.names, self.plain) if p]}",
                  flush=True)

    def features(self, audios: list[np.ndarray]) -> torch.Tensor:
        """Log-mel features, computed on the model device when the extractor supports it."""
        fe = self.processor.feature_extractor
        if self._fe_device:
            try:
                return fe(audios, sampling_rate=SR, return_tensors="pt", device=self._fe_device).input_features.to(self.device)
            except Exception as e:  # older extractor / unsupported device: fall back for good
                print(f"[ensemble] feature extraction on {self._fe_device} unavailable ({type(e).__name__}: {e}); using CPU", flush=True)
                self._fe_device = ""
        return fe(audios, sampling_rate=SR, return_tensors="pt").input_features.to(self.device)

    @torch.no_grad()
    def generate(self, feats, *, language: str | None, num_beams: int, max_new_tokens: int,
                 prompt_ids=None):
        primary, others = self.models[0], self.models[1:]
        kw = dict(task="transcribe", num_beams=num_beams, max_new_tokens=max_new_tokens,
                  do_sample=False)
        if language:
            kw["language"] = language
        if prompt_ids is not None:
            kw["prompt_ids"] = prompt_ids
        if others:
            kw["logits_processor"] = [JointLogits(others, self.weights[1:], self.weights[0], feats,
                                                  num_beams, greedy=(num_beams == 1),
                                                  plain=self.plain[1:], style=self.style,
                                                  share_prefix=self.share_prefix)]
        if num_beams > 1:
            kw.update(num_return_sequences=1, return_dict_in_generate=True, output_scores=True)
        global _CROSS_BEAMS
        _CROSS_BEAMS = num_beams
        _GROUP_CHECK.clear()
        try:        # one plain generate call (clips are <= 30 s): returns beam scores
            return primary.generate(input_features=feats.to(primary.dtype), force_unique_generate_call=True, **kw)
        except TypeError:
            return primary.generate(input_features=feats.to(primary.dtype), **kw)
        finally:
            _CROSS_BEAMS = 1
            _GROUP_CHECK.clear()

    def _strip_prompt(self, row):
        row = row.tolist() if hasattr(row, "tolist") else list(row)
        if self.sot in row:
            row = row[len(row) - 1 - row[::-1].index(self.sot):]
        return row

    @torch.no_grad()
    def transcribe(self, audios: list[np.ndarray], *, language: str | None = "da", num_beams: int = 5,
                   prompt: str | None = None, tokens_per_s: float = 10.0) -> list[dict]:
        """One result per input: {"text", "score"} for clips <= 30 s (score is None for greedy)."""
        feats = self.features([a[:WINDOW] for a in audios])
        cap = min(440, math.ceil(max(len(a) for a in audios) / SR * tokens_per_s) + 16)
        prompt_ids = None
        if prompt:
            pids = list(self.tok.get_prompt_ids(prompt))
            pids = pids[:1] + pids[1:][-PROMPT_MAX_TOKENS:]
            prompt_ids = torch.as_tensor(pids, device=self.device)
            cap = min(cap, DEC_MAX_POSITIONS - len(pids) - 5)
        out = self.generate(feats, language=language, num_beams=num_beams, max_new_tokens=cap,
                            prompt_ids=prompt_ids)
        if isinstance(out, dict) or hasattr(out, "sequences"):
            seqs = out["sequences"] if isinstance(out, dict) else out.sequences
            sc = out.get("sequences_scores") if isinstance(out, dict) else getattr(out, "sequences_scores", None)
        else:
            seqs, sc = out, None
        rows = [self._strip_prompt(r) for r in seqs]
        texts = self.tok.batch_decode(rows, skip_special_tokens=True)
        scores = sc.float().tolist() if sc is not None else [None] * len(texts)
        assert len(texts) == len(audios), (len(texts), len(audios))
        # A sequence without <|endoftext|> (Whisper pads with it too) ran into the token cap.
        eos = self.tok.eos_token_id
        return [{"text": t.strip(), "score": s, "trunc": eos not in r} for t, s, r in zip(texts, scores, rows)]


def parse_members(specs: list[str]) -> list[tuple[str, str, float]]:
    out = []
    for s in specs:
        name, rest = s.split("=", 1)
        ref, _, w = rest.rpartition(":")
        if not ref or not w.replace(".", "", 1).isdigit():
            ref, w = rest, "1"
        out.append((name, os.path.expanduser(ref), float(w)))
    return out


def load_audio(path: str) -> np.ndarray:
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        import librosa
        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(a, dtype=np.float32)


def load_row_audio(row: dict, audio_key: str) -> np.ndarray:
    """One file, or row["parts"] = [[path, silence_before_s], ...] joined on the fly."""
    parts = row.get("parts")
    if not parts:
        return load_audio(row[audio_key])
    chunks = []
    for path, gap in parts:
        if gap and chunks:
            chunks.append(np.zeros(int(round(float(gap) * SR)), dtype=np.float32))
        chunks.append(load_audio(path))
    return np.concatenate(chunks)


def run_manifest(ens, rows, out_path: Path, lang, args) -> dict | None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for l in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(l)["clip_id"])
            except Exception:
                pass
    todo = [r for r in rows if r["clip_id"] not in done]
    print(f"[ensemble] {out_path.name}: manifest={len(rows)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return None

    # Batches share a prompt and have similar durations (fewer wasted decoder steps).
    def pkey(r):
        return (r.get(args.prompt_field) or "") if args.prompt_field else args.prompt
    # The manifest order is kept at chunk level (so an interrupted run leaves a prefix of it).
    batches = []
    for c0 in range(0, len(todo), args.sort_chunk):
        chunk = sorted(todo[c0:c0 + args.sort_chunk], key=lambda r: (pkey(r), -float(r.get("duration_s") or 0)))
        cur = []
        for r in chunk:
            if cur and (len(cur) >= args.batch_size or pkey(cur[0]) != pkey(r)):
                batches.append(cur); cur = []
            cur.append(r)
        if cur:
            batches.append(cur)

    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=max(1, args.io_threads))
    ahead: deque = deque()

    def fill(upto: int):
        while len(ahead) < 3 and fill.nxt < len(batches) and fill.nxt <= upto + 3:
            b = batches[fill.nxt]
            ahead.append([pool.submit(load_row_audio, r, args.audio_key) for r in b])
            fill.nxt += 1
    fill.nxt = 0

    audio_s, n_done, t_run = 0.0, 0, time.time()
    with open(out_path, "a", encoding="utf-8") as fout:
        for bi, batch in enumerate(batches):
            fill(bi)
            audios = [f.result() for f in ahead.popleft()]
            fill(bi)
            kw = dict(language=lang, num_beams=args.num_beams, prompt=pkey(batch[0]) or None)
            try:
                res = ens.transcribe(audios, **kw)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                res = []
                for a in audios:
                    res += ens.transcribe([a], **kw)
            for r, h in zip(batch, res):
                rec = {"clip_id": r["clip_id"], "text": h["text"], "score": h["score"]}
                if h.get("trunc"):
                    rec["trunc"] = True
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            audio_s += sum(len(a) for a in audios) / SR
            n_done += len(batch)
            if bi % 25 == 0 or bi == len(batches) - 1:
                el = time.time() - t_run
                print(f"[ensemble] {out_path.name}: {n_done}/{len(todo)} clips  {audio_s/3600:.2f}h audio  "
                      f"RTFx={audio_s/max(el,1e-6):.1f}  elapsed={el:.0f}s", flush=True)
    pool.shutdown(wait=False)
    el = time.time() - t_run
    summ = {"members": [(n, round(w, 4)) for n, w in zip(ens.names, ens.weights)],
            "plain_members": [n for n, p in zip(ens.names, ens.plain) if p],
            "clips": n_done, "audio_hours": round(audio_s / 3600, 3), "elapsed_s": round(el, 1),
            "rtfx": round(audio_s / max(el, 1e-6), 1), "num_beams": args.num_beams, "language": lang or "auto",
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if args.device == "cuda" else None}
    Path(str(out_path) + ".summary.json").write_text(json.dumps(summ, indent=1))
    print("[ensemble] DONE", out_path.name, json.dumps(summ), flush=True)
    return summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True, help="name=path_or_repo[:weight]; first runs the beam")
    ap.add_argument("--manifest", nargs="+", required=True,
                    help="one or more JSONL manifests; optionally path@lang (da|en|auto) per manifest")
    ap.add_argument("--out", default="", help="output JSONL (single manifest)")
    ap.add_argument("--out-dir", default="", help="output directory; one <manifest stem>.jsonl per manifest")
    ap.add_argument("--language", default="da", help="default language: da | en | auto")
    ap.add_argument("--num-beams", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="", help="i/n: only rows whose index is i modulo n (parallel workers)")
    ap.add_argument("--plain-members", nargs="*", default=[],
                    help="members that write without punctuation / sentence casing (vote on words only)")
    ap.add_argument("--sort-chunk", type=int, default=2048, help="rows per duration-sorted chunk")
    ap.add_argument("--audio-key", default="audio_path")
    ap.add_argument("--io-threads", type=int, default=4, help="threads that read audio ahead of the decoder")
    ap.add_argument("--prompt", default="", help="fixed previous-text prompt for every clip")
    ap.add_argument("--prompt-field", default="", help="manifest field holding a per-clip prompt")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mem-fraction", type=float, default=0.0, help="cap this process's share of GPU memory")
    ap.add_argument("--cross-reorder", action="store_true",
                    help="keep the redundant per-step reorder of the cross-attention cache (for A/B tests)")
    ap.add_argument("--no-share-prefix", action="store_true",
                    help="A/B: keep a full per-beam self-attention cache in the non-generating members")
    ap.add_argument("--no-share-cross", action="store_true",
                    help="keep one cross-attention cache copy per beam (for A/B tests)")
    args = ap.parse_args()
    assert bool(args.out) != bool(args.out_dir), "give exactly one of --out / --out-dir"
    assert args.out_dir or len(args.manifest) == 1, "--out needs a single manifest"

    if args.device == "cuda":
        assert torch.cuda.is_available(), "GPU is not visible to torch"
        if args.mem_fraction > 0:
            torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    jobs = []
    for spec in args.manifest:
        path, _, lang = spec.partition("@")
        lang = lang or args.language
        rows = [json.loads(l) for l in open(os.path.expanduser(path), encoding="utf-8") if l.strip()]
        if args.limit:
            rows = rows[: args.limit]
        if args.shard:
            si, sn = (int(x) for x in args.shard.split("/"))
            rows = rows[si::sn]
        out = Path(args.out) if args.out else Path(args.out_dir) / (Path(path).stem + ".jsonl")
        jobs.append((rows, out, None if lang == "auto" else lang))
    members = parse_members(args.members)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    t0 = time.time()
    ens = WhisperEnsemble(members, device=args.device, dtype=dtype, plain_members=tuple(args.plain_members),
                          cross_reorder=args.cross_reorder, share_cross=not args.no_share_cross,
                          share_prefix=not args.no_share_prefix)
    print(f"[ensemble] loaded {[(n, round(w, 3)) for n, w in zip(ens.names, ens.weights)]} "
          f"in {time.time()-t0:.1f}s", flush=True)
    for rows, out, lang in jobs:
        run_manifest(ens, rows, out, lang, args)
    print("[ensemble] ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
