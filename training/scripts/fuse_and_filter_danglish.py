#!/usr/bin/env python3
"""
Multi-teacher Danglish scoring, filtering, and local LLM Judge reconciliation pipeline.

Reads `teachers_merged.jsonl` from `run_teachers.py`, computes pairwise teacher WERs (via jiwer)
and rich Danglish code-switching scores, fast-accepts clean 3-teacher consensus clips, and runs a
resumable batched local LLM reconciliation judge (default: `danish-foundation-models/munin-qwen3.5-9B`
or `Qwen/Qwen3-14B-FP8`, <= 25 GB VRAM) on all disagreements and likely-Danglish clips.

Outputs in `--out-dir`:
  - judge_cache.jsonl      : resumable incremental cache of LLM judge decisions keyed by clip_id
  - fused_all.jsonl        : all clips with full diagnostics, scores, and accept/drop decision
  - accepted.jsonl         : clean training-ready clips (accepted_fast + accepted_llm, confidence != low)
  - accepted_danglish.jsonl: clean subset where is_danglish == True
  - fusion_summary.json    : aggregate counts, hours, drop breakdown, and top detected English terms
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import jiwer
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

_PUNCT_SPACE_RE = re.compile(r"[-–—/]+")
_NON_WORD_RE = re.compile(r"[^\w\s']", re.UNICODE)
_DANISH_CHARS_RE = re.compile(r"[æøå]")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# High-frequency Danish function & common words
DANISH_STOPWORDS: Set[str] = {
    "jeg", "du", "han", "hun", "den", "det", "vi", "de", "mig", "dig", "ham", "hende",
    "os", "jer", "dem", "min", "mit", "mine", "din", "dit", "dine", "sin", "sit", "sine",
    "vores", "jeres", "deres", "en", "et", "denne", "dette", "disse", "her", "der", "hvor",
    "hvad", "hvem", "hvilken", "hvilket", "hvilke", "hvorfor", "hvordan", "hvornår", "når",
    "hvis", "fordi", "men", "og", "eller", "så", "at", "om", "som", "til", "fra", "på", "af",
    "med", "ved", "over", "under", "efter", "før", "mellem", "gennem", "mod", "hos", "uden",
    "ind", "ud", "op", "ned", "hen", "hjem", "ikke", "også", "bare", "lige", "kun", "altid",
    "aldrig", "ofte", "meget", "mere", "mest", "lidt", "mange", "flere", "alle", "alt",
    "noget", "nogen", "nogle", "ingen", "intet", "hele", "helt", "selv", "samme", "andre",
    "anden", "andet", "ny", "nyt", "nye", "sidste", "første", "næste", "god", "godt", "gode",
    "stor", "stort", "store", "lille", "små", "er", "var", "være", "været", "bliver", "blev",
    "blive", "blevet", "har", "havde", "have", "haft", "kan", "kunne", "skal", "skulle",
    "vil", "ville", "må", "måtte", "bør", "burde", "gør", "gjorde", "gøre", "gjort", "får",
    "fik", "få", "fået", "går", "gik", "gå", "gået", "kommer", "kom", "komme", "kommet",
    "ser", "se", "set", "siger", "sagde", "sige", "sagt", "vidste", "vide", "tager", "tog",
    "tage", "taget", "giver", "gav", "give", "givet", "finder", "fandt", "finde", "fundet",
    "laver", "lavede", "lave", "lavet", "bruger", "brugte", "bruge", "tænker", "tænkte",
    "tænke", "mener", "mente", "mene", "forstår", "forstod", "forstå", "hedder", "altså",
    "egentlig", "faktisk", "rigtig", "virkelig", "måske", "stadig", "allerede", "endnu",
    "sådan", "ligesom", "jo", "vel", "nok", "både", "enten", "hverken", "selvom", "mens",
    "siden", "indtil", "fordi", "derfor", "nemlig", "desuden", "samtidig", "imidlertid",
    "virksomhed", "virksomheder", "dansk", "danske", "danmark", "mennesker", "arbejde",
    "arbejder", "møde", "mødet", "kunder", "kunderne", "løsning", "løsninger", "udvikling",
}

# Unambiguously English function/conversational words (excluded cognates like "for", "i", "in", "man", "over")
ENGLISH_STOPWORDS: Set[str] = {
    "the", "and", "that", "this", "these", "those", "with", "from", "they", "them", "their",
    "there", "here", "where", "when", "what", "which", "who", "why", "how", "because",
    "about", "into", "through", "between", "without", "before", "after", "during", "while",
    "would", "could", "should", "might", "must", "have", "has", "had", "being", "been",
    "does", "did", "doing", "done", "don't", "doesn't", "didn't", "won't", "can't", "isn't",
    "aren't", "wasn't", "weren't", "it's", "that's", "there's", "we're", "you're", "they're",
    "i'm", "i've", "we've", "you've", "they've", "really", "actually", "basically", "literally",
    "probably", "definitely", "obviously", "especially", "already", "always", "never",
    "something", "anything", "everything", "nothing", "someone", "everyone", "people",
    "think", "thinking", "know", "knowing", "want", "need", "make", "making", "getting",
    "going", "working", "building", "running", "using", "trying", "looking", "saying",
    "different", "important", "interesting", "great", "pretty", "quite", "very", "just",
    "only", "also", "even", "still", "more", "most", "much", "many", "some", "other",
    "another", "such", "same", "each", "every", "both", "either", "neither", "though",
    "although", "however", "therefore", "instead", "otherwise", "meanwhile", "anyway",
    "please", "sorry", "thank", "thanks", "hello", "welcome", "your", "our", "you", "we",
    "my", "his", "her", "its",
}

# Tech, AI, engineering, startup, business & modern Danglish vocabulary
ENGLISH_TECH_BUSINESS_TERMS: Set[str] = {
    # Software & DevOps
    "api", "apis", "app", "apps", "async", "auth", "aws", "azure", "backend", "bash", "benchmark",
    "benchmarks", "binary", "branch", "branches", "browser", "bug", "bugs", "build", "builds",
    "cache", "caching", "ci", "cd", "cli", "cloud", "cluster", "code", "codebase", "coding",
    "commit", "commits", "compiler", "config", "container", "containers", "cpu", "cron", "crud",
    "cursor", "cybersecurity", "dashboard", "dashboards", "data", "database", "databases",
    "debug", "debugger", "debugging", "default", "dependency", "dependencies", "deploy",
    "deployed", "deploying", "deployment", "deployments", "dev", "developer", "developers",
    "devops", "diff", "docker", "dockerfile", "docs", "domain", "downtime", "edge", "endpoint",
    "endpoints", "engine", "engineer", "engineering", "enterprise", "env", "environment", "error",
    "errors", "exception", "feature", "features", "feedback", "firewall", "firmware", "fix",
    "fixes", "flow", "framework", "frameworks", "frontend", "fullstack", "function", "functions",
    "gateway", "git", "github", "gitlab", "golang", "gpu", "gpus", "graphql", "hardware",
    "headless", "helm", "host", "hosting", "hotfix", "html", "http", "https", "ide", "infra",
    "infrastructure", "input", "instance", "integration", "interface", "issue", "issues",
    "javascript", "json", "kafka", "kernel", "kubernetes", "k8s", "lambda", "latency", "layer",
    "legacy", "library", "libraries", "lint", "linter", "linux", "load", "local", "localhost",
    "log", "logging", "logs", "loop", "macos", "main", "markdown", "master", "memory", "merge",
    "merged", "merging", "mesh", "metadata", "metric", "metrics", "microservice", "microservices",
    "middleware", "migration", "mock", "module", "monitoring", "monorepo", "native", "network",
    "nginx", "node", "nodejs", "npm", "oauth", "observability", "offline", "onboarding", "online",
    "opensource", "ops", "output", "package", "packages", "parse", "parser", "patch", "payload",
    "performance", "permission", "pipeline", "pipelines", "platform", "plugin", "plugins", "pod",
    "pods", "postgres", "postgresql", "pr", "prs", "prod", "production", "profiler", "protocol",
    "prototype", "proxy", "pull", "push", "pushed", "pushing", "python", "pytorch", "query",
    "queries", "queue", "queues", "react", "redis", "refactor", "refactored", "refactoring",
    "regex", "registry", "release", "releases", "remote", "render", "repo", "repos", "repository",
    "request", "requests", "response", "rest", "retry", "review", "reviews", "roadmap",
    "rollback", "router", "routing", "runtime", "rust", "saas", "sandbox", "scale", "scaling",
    "scalable", "schema", "schemas", "script", "scripts", "sdk", "search", "security", "server",
    "serverless", "servers", "service", "services", "session", "setup", "shard", "sharding",
    "shell", "shipping", "slack", "snippet", "socket", "software", "sprint", "sprints", "sql",
    "sqlite", "ssh", "ssl", "stack", "staging", "standup", "startup", "startups", "state",
    "storage", "stream", "streaming", "swift", "sync", "syncing", "syntax", "tag", "tags",
    "target", "task", "team", "teams", "tech", "telemetry", "template", "tenant", "terminal",
    "terraform", "test", "testing", "tests", "thread", "threads", "throughput", "ticket",
    "tickets", "timeout", "tls", "tool", "tooling", "tools", "trace", "tracing", "traffic",
    "trigger", "typescript", "ui", "unit", "update", "updates", "upgrade", "upload", "uptime",
    "url", "user", "users", "ux", "vendor", "version", "versioning", "vibe", "virtual", "vm",
    "vpn", "wasm", "web", "webhook", "webhooks", "websocket", "widget", "windows", "workflow",
    "workflows", "workload", "workspace", "wrapper", "yaml",
    # AI / ML / LLM
    "agent", "agentic", "agents", "ai", "alignment", "anthropic", "asr", "attention", "audio",
    "autoencoder", "autoregressive", "backprop", "batch", "beam", "bert", "bfloat16", "checkpoint",
    "checkpoints", "chunk", "chunking", "claude", "classifier", "clip", "codex", "context",
    "copilot", "corpus", "cuda", "dataset", "datasets", "decoder", "deepseek", "diffusion",
    "distillation", "embedding", "embeddings", "encoder", "epoch", "epochs", "eval", "evals",
    "evaluation", "finetune", "finetuning", "flash", "fp16", "fp8", "gemini", "ggml", "gguf",
    "gpt", "gradient", "grounding", "guardrail", "guardrails", "hallucination", "hallucinations",
    "huggingface", "hyperparameter", "inference", "label", "labeling", "langchain", "llama",
    "llm", "llms", "lora", "loss", "mcp", "mistral", "ml", "mlops", "modal", "modality", "model",
    "models", "multimodal", "neural", "nlp", "nvidia", "ollama", "onnx", "openai", "optimizer",
    "overfitting", "parameter", "parameters", "perplexity", "pretraining", "prompt", "prompting",
    "prompts", "qwen", "quantization", "quantized", "rag", "reasoning", "reinforcement", "rerank",
    "retrieval", "rlhf", "sampling", "safetensors", "sft", "sota", "speech", "synthetic",
    "tensor", "token", "tokenizer", "tokens", "training", "transformer", "transformers", "tts",
    "vad", "vector", "vllm", "weights", "wer", "whisper", "zeroshot",
    # Business, Product, Finance, Everyday modern Danglish
    "account", "acquisition", "agile", "alignment", "analytics", "angel", "arr", "asset", "audit",
    "awareness", "b2b", "b2c", "backlog", "bandwidth", "baseline", "billing", "board", "bootstrapped",
    "bottleneck", "brand", "branding", "brief", "briefing", "budget", "burn", "business", "buyout",
    "call", "campaign", "cap", "capacity", "case", "cases", "cashflow", "ceo", "cfo", "challenge",
    "champion", "channel", "churn", "client", "clients", "closing", "coach", "coaching", "cohort",
    "cold", "community", "compliance", "concept", "consultant", "content", "contract", "conversion",
    "core", "corporate", "cost", "creator", "crm", "crossover", "culture", "customer", "customers",
    "deal", "deals", "deck", "deliverable", "delivery", "demand", "demo", "design", "digital",
    "discovery", "disruption", "distribution", "diversity", "draft", "drive", "driver", "due",
    "ecommerce", "ecosystem", "efficiency", "engagement", "equity", "erp", "esg", "event", "exec",
    "executive", "exit", "experience", "experiment", "exposure", "facilitate", "fail", "fast",
    "fintech", "fit", "focus", "founder", "founders", "freelance", "friction", "fulltime", "fund",
    "funding", "fundraising", "funnel", "gamechanger", "gap", "gdpr", "global", "goal", "goals",
    "governance", "growth", "guidance", "hack", "hackathon", "headcount", "headline", "hedge",
    "hiring", "hub", "hype", "impact", "inbound", "incentive", "incubator", "industry",
    "influencer", "initiative", "innovation", "insight", "insights", "interview", "invest",
    "investor", "investors", "invoice", "ipo", "iteration", "journey", "keynote", "kpi", "kpis",
    "launch", "lead", "leader", "leadership", "leads", "lean", "leverage", "license", "lifecycle",
    "linkedin", "listing", "lockin", "loyalty", "management", "manager", "margin", "market",
    "marketing", "marketplace", "match", "maturity", "meeting", "meetings", "member", "mentor",
    "merger", "milestone", "mindset", "mission", "mobile", "monetize", "monetization", "mrr",
    "mvp", "narrative", "negotiation", "networking", "newsletter", "niche", "notion", "nrr",
    "objective", "offer", "office", "okr", "okrs", "operation", "operations", "opportunity",
    "ops", "organic", "outbound", "outcome", "outreach", "outsource", "outsourcing", "overhead",
    "owner", "ownership", "pace", "pain", "panel", "partner", "partnership", "paywall", "peak",
    "peer", "people", "persona", "phase", "pilot", "pitch", "pitching", "pivot", "plan",
    "planning", "playbook", "podcast", "policy", "portfolio", "positioning", "post", "power",
    "pricing", "priority", "privacy", "process", "product", "profit", "program", "project",
    "proof", "proposal", "prospect", "public", "publish", "purchase", "quality", "quarter",
    "quick", "quote", "raise", "raising", "ramp", "range", "rate", "rating", "ratio", "reach",
    "ready", "recruiting", "recruitment", "recurring", "referral", "region", "regulation",
    "relationship", "reputation", "research", "resilience", "resource", "resources", "retail",
    "retention", "return", "revenue", "revenues", "reward", "risk", "roi", "role", "rollout",
    "round", "runway", "sales", "sample", "scaleup", "scenario", "schedule", "scope", "score",
    "scrum", "seat", "seed", "segment", "selfservice", "seller", "senior", "series", "share",
    "shareholder", "shift", "shop", "showcase", "signal", "signup", "silo", "skill", "skills",
    "slide", "slides", "smart", "social", "solution", "sourcing", "space", "speaker", "spec",
    "spend", "sponsor", "spotlight", "stage", "stakeholder", "stakeholders", "standard", "status",
    "stealth", "step", "stock", "story", "storytelling", "strategy", "streamline", "stress",
    "structure", "style", "subscriber", "subscription", "success", "suite", "summary", "supply",
    "support", "survey", "sustainability", "switch", "synergy", "system", "talent", "talk",
    "techstack", "template", "term", "tier", "timeline", "tip", "title", "tone", "top", "topic",
    "touchpoint", "track", "traction", "trade", "tradeoff", "trend", "trends", "trial", "trust",
    "turnaround", "turnover", "unicorn", "unlock", "upsell", "upside", "usage", "usecase",
    "valuation", "value", "vc", "venture", "vertical", "video", "view", "viral", "vision",
    "voice", "volume", "webinar", "website", "weekly", "whitepaper", "win", "winner", "workshop",
    "yield", "youtube",
}

# Multi-word English / Danglish expressions (strong code-switch signal)
ENGLISH_MULTIWORD_PHRASES: Tuple[str, ...] = (
    "pull request", "pull requests", "code review", "merge conflict", "feature flag",
    "feature flags", "tech debt", "technical debt", "machine learning", "deep learning",
    "fine tuning", "fine tune", "open source", "closed source", "large language model",
    "context window", "prompt engineering", "vibe coding", "vibe code", "use case",
    "use cases", "edge case", "edge cases", "pain point", "pain points", "product market fit",
    "go to market", "due diligence", "venture capital", "private equity", "board meeting",
    "all hands", "one on one", "stand up", "daily standup", "sprint planning", "retro spective",
    "value proposition", "customer success", "customer journey", "user experience",
    "user interface", "design system", "data pipeline", "data warehouse", "data lake",
    "cloud native", "zero trust", "single sign on", "rate limit", "rate limiting",
    "load balancer", "load balancing", "blue green", "canary release", "dark launch",
    "a b test", "unit test", "integration test", "end to end", "real time", "low latency",
    "high availability", "fault tolerant", "best practice", "best practices", "proof of concept",
    "minimum viable product", "business model", "business case", "cash flow", "burn rate",
    "annual recurring revenue", "monthly recurring revenue", "net promoter score",
    "supply chain", "bottom line", "top line", "long term", "short term", "full time",
    "part time", "on premise", "on prem", "first party", "third party", "white label",
    "plug and play", "out of the box", "state of the art", "human in the loop",
    "chain of thought", "few shot", "zero shot", "test driven", "domain driven",
    "event driven", "micro service", "command line", "version control", "source code",
    "build pipeline", "release notes", "bug fix", "hot fix", "side project", "deep dive",
    "game changer", "low hanging fruit", "move the needle", "touch base", "circle back",
    "follow up", "check in", "sign off", "kick off", "wrap up", "break down", "scale up",
    "roll out", "spin up", "tear down", "opt in", "opt out", "lock in", "buy in",
)

# Danglish stem regex: English roots with Danish verb/noun inflections
# e.g. deploye/deployer/deployede/deployed, pushe/pusher/pushet, merge/merger/mergede,
# branch'et/branchen, prompt'et/prompte/prompter, pipeline'en/pipelinen, vibe-coder, etc.
DANGLISH_INFLECTION_RE = re.compile(
    r"^(?:"
    r"deploy|push|pull|merg|branch|commit|debug|refactor|releas|upgrad|updat|upload|download|"
    r"prompt|pipelin|vibe|scal|onboard|pitch|benchmark|finetun|train|outsourc|stream|"
    r"cach|logg|mock|patch|profil|queri|rout|schedul|scrap|shipp|sync|tagg|test|track|trigger|"
    r"build|cod|configur|contain|container|host|integrat|launch|manag|market|monetiz|"
    r"network|optimiz|packag|pars|pivot|plan|post|produc|publish|rank|render|review|rollback|"
    r"search|setup|shar|sign|slack|sprint|stag|startup|subscrib|support|switch|team|ticket|"
    r"token|tool|twea?k|validat|version|workflow|feedback|standup|backlog|roadmap|dashboard|"
    r"endpoint|framework|backend|frontend|cluster|server|service|database|dataset|checkpoint|"
    r"embedding|agent|model|cloud|feature|issue|metric|sprint|vendor|founder|investor"
    r")(?:e|er|ede|et|en|ne|ene|s|es|ed|ing|'et|'en|'s|'er|'erne|et|erne)?$",
    re.IGNORECASE,
)

# Common Whisper hallucination boilerplate strings (when dominating a clip)
HALLUCINATION_BOILERPLATE: Tuple[str, ...] = (
    "tak for at du så med",
    "tak fordi du så med",
    "tak fordi du lyttede med",
    "undertekster af",
    "tekstning af",
    "textning av",
    "amara.org",
    "subtitles by",
    "transcribed by",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
)


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "").lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = _PUNCT_SPACE_RE.sub(" ", s)
    s = _NON_WORD_RE.sub(" ", s)
    toks = [t.strip("'") for t in s.split()]
    return " ".join(t for t in toks if t)


def pairwise_wer(ref: str, hyp: str) -> Optional[float]:
    r = normalize_text(ref)
    h = normalize_text(hyp)
    if not r and not h:
        return 0.0
    if not r or not h:
        return 1.0
    return float(jiwer.wer(r, h))


def detect_repetition_loop(text: str) -> List[str]:
    words = normalize_text(text).split()
    reasons: List[str] = []
    if not words:
        return reasons
    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run == 4:
                reasons.append(f"word_repeat_4x:{words[i]}")
        else:
            run = 1
    for n in range(2, 9):
        if len(words) < n * 3:
            continue
        for i in range(len(words) - n * 3 + 1):
            gram = words[i : i + n]
            if words[i + n : i + 2 * n] == gram and words[i + 2 * n : i + 3 * n] == gram:
                reasons.append(f"ngram_{n}_repeat_3x:{' '.join(gram)}")
                break
        if reasons:
            break
    if len(words) >= 20:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        top_gram, top_cnt = Counter(trigrams).most_common(1)[0]
        if top_cnt >= 4 and (top_cnt * 3) / len(words) > 0.35:
            reasons.append(f"trigram_dominance:{' '.join(top_gram)}({top_cnt}x)")
    return reasons


def check_text_quality(text: str, duration_s: Optional[float]) -> Optional[str]:
    """Return drop reason if transcript is empty, looping, boilerplate, or length-corrupted."""
    cleaned = (text or "").strip()
    norm = normalize_text(cleaned)
    words = norm.split()
    if not words:
        return "empty_transcript"

    rep = detect_repetition_loop(cleaned)
    if rep:
        return f"repetition_loop:{rep[0]}"

    for bp in HALLUCINATION_BOILERPLATE:
        if bp in norm and len(norm) <= len(bp) + 25:
            return f"hallucination_boilerplate:{bp}"

    if duration_s is not None and duration_s > 0.5:
        wps = len(words) / duration_s
        cps = len(norm) / duration_s
        if duration_s >= 4.0 and wps < 0.25:
            return f"too_sparse_for_duration(wps={wps:.2f},dur={duration_s:.1f}s)"
        if wps > 6.5 or cps > 35.0:
            return f"runaway_rate(wps={wps:.2f},cps={cps:.1f},dur={duration_s:.1f}s)"
    return None


def score_danglish(
    texts: Sequence[str],
    *,
    wv3_lang: Optional[str] = None,
    wer_edda_whisper: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute Danglish code-switching score and detect English/Danglish terms across teacher outputs.
    """
    non_empty = [t for t in texts if t and t.strip()]
    if not non_empty:
        return {
            "da_token_count": 0,
            "en_token_count": 0,
            "en_terms_detected": [],
            "en_phrases_detected": [],
            "is_likely_danglish": False,
            "danglish_score": 0.0,
        }

    # Score using the primary representative transcript (longest non-looping) plus union of English signals
    norm_list = [normalize_text(t) for t in non_empty]
    rep_norm = max(norm_list, key=lambda s: len(s.split()))
    rep_tokens = rep_norm.split()

    da_count = 0
    en_count = 0
    en_terms: List[str] = []
    seen_terms: Set[str] = set()

    # Check multi-word English phrases across all teacher outputs
    phrases_found: List[str] = []
    combined_padded = " | ".join(f" {n} " for n in norm_list)
    for phrase in ENGLISH_MULTIWORD_PHRASES:
        if f" {phrase} " in combined_padded:
            phrases_found.append(phrase)
            if phrase not in seen_terms:
                seen_terms.add(phrase)
                en_terms.append(phrase)

    # Token-level classification on representative text
    for tok in rep_tokens:
        if len(tok) <= 1:
            continue
        is_da = tok in DANISH_STOPWORDS or bool(_DANISH_CHARS_RE.search(tok))
        if is_da:
            da_count += 1
            # Still allow explicit Danglish inflections containing Danish chars? Rare; handle below
            continue
        if tok in ENGLISH_TECH_BUSINESS_TERMS or tok in ENGLISH_STOPWORDS or DANGLISH_INFLECTION_RE.match(tok):
            en_count += 1
            if tok in ENGLISH_TECH_BUSINESS_TERMS or DANGLISH_INFLECTION_RE.match(tok):
                if tok not in seen_terms:
                    seen_terms.add(tok)
                    en_terms.append(tok)

    # Also harvest strong English/Danglish terms seen specifically in Whisper-v3 even if Edda mangled them
    union_tokens: Set[str] = set()
    for n in norm_list:
        union_tokens.update(n.split())
    extra_en_hits = 0
    for tok in sorted(union_tokens):
        if len(tok) <= 2 or tok in DANISH_STOPWORDS or _DANISH_CHARS_RE.search(tok):
            continue
        if tok in ENGLISH_TECH_BUSINESS_TERMS or DANGLISH_INFLECTION_RE.match(tok):
            if tok not in seen_terms:
                seen_terms.add(tok)
                en_terms.append(tok)
                extra_en_hits += 1

    total_toks = max(len(rep_tokens), 1)
    effective_en = en_count + len(phrases_found) * 2 + extra_en_hits

    # Continuous score in [0, 1] peaking when Danish + English co-occur
    has_da = da_count >= 2
    en_density = min(1.0, effective_en / max(total_toks * 0.25, 2.0))
    phrase_bonus = min(0.35, 0.18 * len(phrases_found))
    disagree_bonus = 0.15 if (wer_edda_whisper is not None and wer_edda_whisper >= 0.15 and effective_en >= 1) else 0.0
    lang_switch_bonus = 0.15 if (wv3_lang == "en" and has_da) else 0.0

    if has_da and effective_en > 0:
        raw_score = 0.55 * en_density + phrase_bonus + disagree_bonus + lang_switch_bonus
    elif wv3_lang == "en" and da_count >= 1:
        raw_score = 0.45 + 0.30 * en_density
    else:
        raw_score = 0.15 * en_density

    danglish_score = round(min(1.0, max(0.0, raw_score)), 4)

    is_likely_danglish = bool(
        (has_da and (len(en_terms) >= 1 or len(phrases_found) >= 1 or en_count >= 2))
        or (da_count >= 1 and wv3_lang == "en" and effective_en >= 1)
    )

    return {
        "da_token_count": da_count,
        "en_token_count": en_count,
        "en_terms_detected": en_terms[:25],
        "en_phrases_detected": phrases_found[:10],
        "is_likely_danglish": is_likely_danglish,
        "danglish_score": danglish_score,
    }


def is_well_formatted(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    starts_cap = t[0].isupper()
    has_punct = bool(re.search(r"[.,!?;:]", t))
    return starts_cap and has_punct


def choose_fast_consensus_text(teachers: Dict[str, Dict[str, Any]]) -> Tuple[str, str]:
    """Pick the cleanest cased & punctuated transcript among agreeing teachers."""
    candidates = [
        ("hviske_v6", (teachers.get("hviske_v6") or {}).get("text", "").strip()),
        ("hviske_v5_3", (teachers.get("hviske_v5_3") or {}).get("text", "").strip()),
        ("edda", (teachers.get("edda") or {}).get("text", "").strip()),
        ("whisper_v3", (teachers.get("whisper_v3") or {}).get("text", "").strip()),
    ]
    for name, txt in candidates:
        if txt and is_well_formatted(txt):
            return txt, name
    for name, txt in candidates:
        if txt:
            return txt, name
    return "", "none"


JUDGE_SYSTEM_PROMPT = """Du er en ekspert-reconciler til dansk og Danglish (dansk/engelsk code-switching) talegenkendelse (ASR).
Du får transskriptioner af det SAMME lydklip fra flere ASR-modeller:
- Edda-v0.2 (large/turbo): stærkest på dansk grammatik, danske navne, sammensatte ord og udtale.
- Hviske-v6: stærk på naturligt dansk talesprog, store bogstaver og tegnsætning.
- Whisper-large-v3 (og evt. Whisper-large-v3-EN): stærkest på engelske ord, teknisk/AI/business-jargon, engelske sætninger og brandnavne.

REGLER (STRENGT OBLIGATORISK):
1. Rekonstruér PRÆCIS hvad taleren sagde — på det sprog/blanding taleren faktisk brugte.
2. Behold dansk grammatik og danske sammensatte ord fra Edda + Hviske.
3. Behold ALLE engelske ord, tekniske termer, produktnavne og engelske ledsætninger VERBATIM fra Whisper-large-v3 (oversæt ALDRIG engelsk til dansk og ALDRIG dansk til engelsk!).
4. Ret åbenlyse fonetiske ASR-forvanskninger af engelske ord (fx "pulverikvast"/"pull rikvest" -> "pull request", "depløje" -> "deploye", "stædjing" -> "staging", "vibe koder" -> "vibe-coder", når Whisper bekræfter det engelske ord). BEMÆRK: Hvis [Whisper-large-v3-EN] er med, tvinger den engelsk og kan have oversat dansk tale til engelsk — brug den KUN til at bekræfte engelske ord/fraser som taleren faktisk sagde på engelsk, aldrig til at oversætte dansk!
5. Velkendte tech- og AI-egennavne/brands: Når fonetisk evidens på tværs af modellerne (især Whisper-large-v3 eller Whisper-large-v3-EN) peger på velkendte AI-/tech-brands eller udviklerværktøjer, brug altid deres eksakte standardstavning (fx "Claude", "Claude Code", "Codex", "ChatGPT", "Gemini", "Grok", "GitHub", "API", "UI", "UX", "LLM", "Docker", "Kubernetes", "PyTorch", "OpenAI", "Anthropic", "Tailscale") i stedet for fonetisk forvanskning som "Clod"/"Clort", "Grog", "Tep GP"/"ChatGP" osv. Opfind dog ALDRIG et brand hvis transskriptionerne ikke fonetisk understøtter det.
6. Brug naturlige store bogstaver og ren tegnsætning (komma, punktum, spørgsmålstegn).
7. Hvis alle modeller tydeligvis hallucinerer, klippet er uforståeligt støj, eller modellerne siger helt uforenelige ting uden sammenhæng, sæt "confidence": "low".
8. Sæt "is_danglish": true hvis teksten blander dansk med mindst ét engelsk ord, tech-/AI-/business-term eller engelsk ledsætning (fx "setup", "leads", "promptsene", "pull request", "staging", "ChatGPT Codex", "Claude").
9. Svar UDELUKKENDE med gyldig JSON (ingen markdown, ingen forklaring):
{"text": "...", "confidence": "high"|"medium"|"low", "is_danglish": true|false, "dominant_lang": "da"|"en", "english_terms": ["..."]}"""

JUDGE_SYSTEM_PROMPT_4T = JUDGE_SYSTEM_PROMPT.replace(
    "- Hviske-v6: stærk på naturligt dansk talesprog, store bogstaver og tegnsætning.",
    "- Hviske-v6 (RoPE-Whisper + Qwen3-0.6B): stærk på naturligt dansk talesprog, store bogstaver og tegnsætning.\n"
    "- Hviske-v5.3 (Cohere Conformer 2.0B): helt uafhængig Conformer-arkitektur, stærk på dansk talesprog og tegnsætning samt pålidelig tie-breaker mod Whisper-hallucinationer.",
    1,
)



def build_judge_user_prompt(teachers: Dict[str, Dict[str, Any]], duration_s: Optional[float]) -> str:
    lines = []
    if duration_s is not None:
        lines.append(f"Lydklip varighed: {duration_s:.1f} sekunder")
    e = (teachers.get("edda") or {}).get("text", "").strip()
    h = (teachers.get("hviske_v6") or {}).get("text", "").strip()
    h5 = (teachers.get("hviske_v5_3") or {}).get("text", "").strip()
    w = (teachers.get("whisper_v3") or {}).get("text", "").strip()
    w_lang = (teachers.get("whisper_v3") or {}).get("detected_lang")
    wen = (teachers.get("whisper_v3_en") or {}).get("text", "").strip()

    if e:
        lines.append(f"[Edda-v0.2-large (Danish expert)]: {e}")
    if h:
        lines.append(f"[Hviske-v6 (Danish expert)]: {h}")
    if h5:
        lines.append(f"[Hviske-v5.3 (Cohere Conformer 2.0B Danish expert)]: {h5}")
    if w:
        lang_tag = f", auto-lang={w_lang}" if w_lang else ""
        lines.append(f"[Whisper-large-v3 (Multilingual/English expert{lang_tag})]: {w}")
    if wen:
        lines.append(f"[Whisper-large-v3-EN (English forced)]: {wen}")
    lines.append("Returnér nu kun ét JSON-objekt med felterne: text, confidence, is_danglish, dominant_lang, english_terms.")
    return "\n".join(lines)


def parse_judge_json(raw_output: str) -> Optional[Dict[str, Any]]:
    """Robustly parse strict JSON object from LLM output (strips think blocks and code fences)."""
    s = _THINK_RE.sub("", raw_output or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()

    # Try direct parse first
    candidates = [s]
    # Extract outermost {...}
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        candidates.append(s[start : end + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                conf = str(obj.get("confidence", "medium")).lower().strip()
                if conf not in ("high", "medium", "low"):
                    conf = "medium"
                dom = str(obj.get("dominant_lang", "da")).lower().strip()
                if dom not in ("da", "en"):
                    dom = "da"
                en_terms = obj.get("english_terms")
                if not isinstance(en_terms, list):
                    en_terms = []
                en_terms = [str(x).strip() for x in en_terms if str(x).strip()]
                return {
                    "text": obj["text"].strip(),
                    "confidence": conf,
                    "is_danglish": bool(obj.get("is_danglish", False)),
                    "dominant_lang": dom,
                    "english_terms": en_terms,
                }
        except json.JSONDecodeError:
            continue
    return None


def load_jsonl_map(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "clip_id" in obj:
                    out[str(obj["clip_id"])] = obj
            except json.JSONDecodeError:
                continue
    return out


def format_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except ValueError:
                pass
        except ValueError:
            pass
    return f"System:\n{system_prompt}\n\nUser:\n{user_prompt}\n\nAssistant:\n"


def run_llm_judge(
    items: List[Dict[str, Any]],
    cache_path: Path,
    *,
    judge_model: str,
    batch_size: int,
    max_new_tokens: int,
    device: str,
    dtype_str: str,
) -> Dict[str, Dict[str, Any]]:
    """Run resumable batched local LLM reconciliation on non-consensus & likely-Danglish clips."""
    cache = load_jsonl_map(cache_path)
    todo = sorted(
        [it for it in items if it["clip_id"] not in cache],
        key=lambda it: sum(len((v or {}).get("text", "")) for v in (it.get("teachers") or {}).values()),
    )
    print(
        f"[judge] model={judge_model} | total={len(items)}, cached={len(items) - len(todo)}, "
        f"todo={len(todo)}, bs={batch_size}, max_new_tokens={max_new_tokens}",
        flush=True,
    )
    if not todo:
        return cache

    tok = AutoTokenizer.from_pretrained(judge_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    if dtype_str == "auto" or "fp8" in judge_model.lower():
        load_dtype: Any = "auto"
    elif dtype_str == "bf16":
        load_dtype = torch.bfloat16
    elif dtype_str == "fp16":
        load_dtype = torch.float16
    else:
        load_dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        judge_model,
        dtype=load_dtype,
        device_map="auto" if device.startswith("cuda") else None,
    )
    if not device.startswith("cuda"):
        model.to(device)
    model.eval()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_done = 0
    n_parse_fail = 0

    with cache_path.open("a", encoding="utf-8") as fout:
        for start in tqdm(range(0, len(todo), batch_size), desc="llm_judge", unit="batch"):
            batch = todo[start : start + batch_size]
            prompts = [
                format_chat_prompt(
                    tok,
                    JUDGE_SYSTEM_PROMPT_4T
                    if ((it.get("teachers") or {}).get("hviske_v5_3") or {}).get("text", "").strip()
                    else JUDGE_SYSTEM_PROMPT,
                    build_judge_user_prompt(it["teachers"], it.get("duration_s")),
                )
                for it in batch
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
            input_len = enc["input_ids"].shape[1]
            enc = {k: v.to(model.device) for k, v in enc.items()}

            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )

            new_tokens = gen[:, input_len:]
            decoded = tok.batch_decode(new_tokens, skip_special_tokens=True)

            for it, raw in zip(batch, decoded):
                parsed = parse_judge_json(raw)
                if parsed is None:
                    n_parse_fail += 1
                    rec = {
                        "clip_id": it["clip_id"],
                        "parsed": None,
                        "raw_output": raw[:800],
                        "parse_ok": False,
                    }
                else:
                    rec = {
                        "clip_id": it["clip_id"],
                        "parsed": parsed,
                        "parse_ok": True,
                    }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache[it["clip_id"]] = rec
                n_done += 1

            fout.flush()
            del enc, gen, new_tokens
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    elapsed = time.time() - t0
    print(
        f"[judge] finished {n_done} clips in {elapsed:.1f}s ({n_done / max(elapsed, 1e-6):.1f} clips/s), "
        f"parse_failures={n_parse_fail}",
        flush=True,
    )
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Multi-teacher Danglish scoring, filtering, and local LLM reconciliation judge."
    )
    p.add_argument("--input", required=True, help="Path to teachers_merged.jsonl from run_teachers.py")
    p.add_argument("--out-dir", required=True, help="Output directory for fused/accepted JSONL & summary")
    p.add_argument(
        "--judge-model",
        default="danish-foundation-models/munin-qwen3.5-9B",
        help="Local HF judge LLM (default: danish-foundation-models/munin-qwen3.5-9B; alt: Qwen/Qwen3-14B-FP8)",
    )
    p.add_argument("--batch-size", type=int, default=16, help="LLM judge batch size (default: 16)")
    p.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens per judge response (default: 256)")
    p.add_argument(
        "--fast-accept-wer",
        type=float,
        default=0.05,
        help="Max pairwise WER across edda/hviske/whisper for fast-path consensus acceptance (default: 0.05)",
    )
    p.add_argument(
        "--fast-danish-consensus",
        action="store_true",
        default=False,
        help=(
            "Fast-accept non-Danglish clips using cased/punctuated hviske_v6 when "
            "wer_edda_hviske <= 0.12, wer_edda_whisper <= 0.22, and no English-clause drop is suspected "
            "(default: False; preserves strict --fast-accept-wer behavior)"
        ),
    )
    p.add_argument("--skip-llm", action="store_true", help="Skip LLM judge (score + fast-path only; great for CPU dry-run)")
    p.add_argument("--limit", type=int, default=None, help="Process at most N records (for smoke testing)")
    p.add_argument("--device", default="cuda", help="Device for LLM judge: cuda or cpu (default: cuda)")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32", "auto"], default="bf16", help="Judge model dtype")
    p.add_argument("--accepted-filename", default="accepted.jsonl", help="Filename for accepted clean clips JSONL inside --out-dir (default: accepted.jsonl)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if args.limit is not None and len(rows) >= args.limit:
                break

    print(f"[fuse] Loaded {len(rows)} merged teacher records from {in_path}", flush=True)

    # Stage 1: Compute pairwise WERs, Danglish scores, and classify fast-path vs judge vs pre-drop
    enriched: List[Dict[str, Any]] = []
    judge_queue: List[Dict[str, Any]] = []

    for r in rows:
        teachers = r.get("teachers") or {}
        e_txt = (teachers.get("edda") or {}).get("text", "")
        h_txt = (teachers.get("hviske_v6") or {}).get("text", "")
        h5_txt = (teachers.get("hviske_v5_3") or {}).get("text", "")
        w_txt = (teachers.get("whisper_v3") or {}).get("text", "")
        wen_txt = (teachers.get("whisper_v3_en") or {}).get("text", "")
        w_lang = (teachers.get("whisper_v3") or {}).get("detected_lang")

        wer_eh = pairwise_wer(e_txt, h_txt) if (e_txt and h_txt) else None
        wer_ew = pairwise_wer(e_txt, w_txt) if (e_txt and w_txt) else None
        wer_wh = pairwise_wer(w_txt, h_txt) if (w_txt and h_txt) else None
        wer_eh5 = pairwise_wer(e_txt, h5_txt) if (e_txt and h5_txt) else None
        wer_wh5 = pairwise_wer(w_txt, h5_txt) if (w_txt and h5_txt) else None
        wer_hh5 = pairwise_wer(h_txt, h5_txt) if (h_txt and h5_txt) else None

        non_null_wers = [x for x in (wer_eh, wer_ew, wer_wh, wer_eh5, wer_wh5, wer_hh5) if x is not None]
        max_wer = max(non_null_wers) if non_null_wers else 1.0

        score_texts = [e_txt, h_txt, w_txt, wen_txt]
        if h5_txt:
            score_texts.append(h5_txt)
        dscore = score_danglish(
            score_texts,
            wv3_lang=w_lang,
            wer_edda_whisper=wer_ew,
        )

        # Check if all three core teachers are valid and non-empty
        has_all_three = bool(e_txt.strip() and h_txt.strip() and w_txt.strip())
        en_drop_suspected = bool(
            (w_lang and w_lang != "da")
            or bool(wen_txt.strip())
            or (
                has_all_three
                and max(len(normalize_text(e_txt).split()), len(normalize_text(w_txt).split())) >= 4
                and (
                    min(len(normalize_text(e_txt).split()), len(normalize_text(w_txt).split()))
                    / max(len(normalize_text(e_txt).split()), len(normalize_text(w_txt).split()))
                    < 0.80
                )
            )
        )

        h5_agrees = (
            (wer_hh5 is None or wer_hh5 <= 0.15)
            and (wer_eh5 is None or wer_eh5 <= 0.15)
        )
        # Check if ALL teacher texts are empty
        if not any(t.strip() for t in (e_txt, h_txt, h5_txt, w_txt, wen_txt)):
            route = "drop_empty"
        elif (
            has_all_three
            and max_wer <= args.fast_accept_wer
            and not dscore["is_likely_danglish"]
            and not en_drop_suspected
        ):
            route = "fast_consensus"
        elif (
            args.fast_danish_consensus
            and has_all_three
            and is_well_formatted(h_txt)
            and not dscore["is_likely_danglish"]
            and not en_drop_suspected
            and wer_eh is not None
            and wer_ew is not None
            and wer_eh <= 0.12
            and wer_ew <= 0.22
            and h5_agrees
        ):
            route = "fast_danish_consensus"
        else:
            route = "llm_judge"

        item = dict(r)
        metrics_block = {
            "wer_edda_hviske": round(wer_eh, 4) if wer_eh is not None else None,
            "wer_edda_whisper": round(wer_ew, 4) if wer_ew is not None else None,
            "wer_whisper_hviske": round(wer_wh, 4) if wer_wh is not None else None,
            "max_pairwise_wer": round(max_wer, 4),
            "en_drop_suspected": en_drop_suspected,
        }
        if h5_txt.strip():
            metrics_block["wer_edda_hviske_v5_3"] = round(wer_eh5, 4) if wer_eh5 is not None else None
            metrics_block["wer_whisper_hviske_v5_3"] = round(wer_wh5, 4) if wer_wh5 is not None else None
            metrics_block["wer_hviske_v6_hviske_v5_3"] = round(wer_hh5, 4) if wer_hh5 is not None else None
        item["metrics"] = metrics_block
        item["danglish"] = dscore
        item["_route"] = route
        enriched.append(item)
        if route == "llm_judge":
            judge_queue.append(item)

    n_fast = sum(1 for x in enriched if x["_route"] == "fast_consensus")
    n_fast_da = sum(1 for x in enriched if x["_route"] == "fast_danish_consensus")
    n_judge = len(judge_queue)
    n_empty = sum(1 for x in enriched if x["_route"] == "drop_empty")
    n_likely_dg = sum(1 for x in enriched if x["danglish"]["is_likely_danglish"])
    n_total_in = max(len(enriched), 1)
    n_fast_all = n_fast + n_fast_da
    print(
        f"[fuse] Routing: fast_consensus={n_fast} ({100.0 * n_fast / n_total_in:.1f}%), "
        f"fast_danish_consensus={n_fast_da} ({100.0 * n_fast_da / n_total_in:.1f}%), "
        f"total_fast={n_fast_all} ({100.0 * n_fast_all / n_total_in:.1f}%), "
        f"llm_judge={n_judge} ({100.0 * n_judge / n_total_in:.1f}%), "
        f"drop_empty={n_empty} (likely_danglish={n_likely_dg})",
        flush=True,
    )

    # Stage 2: Run resumable local LLM judge on queued clips (unless --skip-llm)
    cache_path = out_dir / "judge_cache.jsonl"
    judge_results: Dict[str, Dict[str, Any]] = {}
    if judge_queue and not args.skip_llm:
        judge_results = run_llm_judge(
            judge_queue,
            cache_path,
            judge_model=args.judge_model,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            dtype_str=args.dtype,
        )
    elif cache_path.exists():
        judge_results = load_jsonl_map(cache_path)

    # Stage 3: Final reconciliation, quality filter, and output manifests
    fused_all_path = out_dir / "fused_all.jsonl"
    accepted_path = out_dir / args.accepted_filename
    accepted_dg_path = out_dir / "accepted_danglish.jsonl"

    counts = Counter()
    drop_reasons = Counter()
    en_term_freq = Counter()
    accepted_dur_s = 0.0
    accepted_dg_dur_s = 0.0

    with (
        fused_all_path.open("w", encoding="utf-8") as f_all,
        accepted_path.open("w", encoding="utf-8") as f_acc,
        accepted_dg_path.open("w", encoding="utf-8") as f_dg,
    ):
        for item in enriched:
            route = item.pop("_route")
            dur_s = item.get("duration_s")
            teachers = item.get("teachers") or {}
            dscore = item["danglish"]

            decision = "dropped"
            drop_reason: Optional[str] = None
            final_text = ""
            confidence = "low"
            is_danglish = False
            dominant_lang = "da"
            english_terms: List[str] = list(dscore["en_terms_detected"])
            fusion_source = route

            if route == "drop_empty":
                drop_reason = "all_teachers_empty"
            elif route in ("fast_consensus", "fast_danish_consensus"):
                if route == "fast_danish_consensus":
                    h_clean = (teachers.get("hviske_v6") or {}).get("text", "").strip()
                    if h_clean and is_well_formatted(h_clean):
                        final_text, chosen_teacher = h_clean, "hviske_v6"
                    else:
                        final_text, chosen_teacher = choose_fast_consensus_text(teachers)
                else:
                    final_text, chosen_teacher = choose_fast_consensus_text(teachers)
                fusion_source = f"{route}:{chosen_teacher}"
                confidence = "high"
                is_danglish = False
                dominant_lang = (teachers.get("whisper_v3") or {}).get("detected_lang") or "da"
                if dominant_lang not in ("da", "en"):
                    dominant_lang = "da"
                q_err = check_text_quality(final_text, dur_s)
                if q_err:
                    drop_reason = q_err
                else:
                    decision = "accepted_fast"
            elif route == "llm_judge":
                jrec = judge_results.get(item["clip_id"])
                if jrec is None:
                    drop_reason = "llm_skipped" if args.skip_llm else "llm_missing"
                elif not jrec.get("parse_ok") or not jrec.get("parsed"):
                    drop_reason = "llm_json_parse_error"
                else:
                    parsed = jrec["parsed"]
                    final_text = parsed["text"]
                    confidence = parsed["confidence"]
                    is_danglish = bool(parsed["is_danglish"] or (parsed["dominant_lang"] == "da" and len(parsed["english_terms"]) >= 1))
                    dominant_lang = parsed["dominant_lang"]
                    english_terms = parsed["english_terms"] or list(dscore["en_terms_detected"])
                    fusion_source = f"llm_judge:{args.judge_model}"

                    if confidence == "low":
                        drop_reason = "llm_low_confidence"
                    else:
                        q_err = check_text_quality(final_text, dur_s)
                        if q_err:
                            drop_reason = q_err
                        else:
                            decision = "accepted_llm"

            item["fusion"] = {
                "decision": decision,
                "drop_reason": drop_reason,
                "fusion_source": fusion_source,
                "text": final_text,
                "confidence": confidence,
                "is_danglish": is_danglish,
                "dominant_lang": dominant_lang,
                "english_terms": english_terms,
            }
            f_all.write(json.dumps(item, ensure_ascii=False) + "\n")
            counts[decision] += 1

            if decision in ("accepted_fast", "accepted_llm"):
                if isinstance(dur_s, (int, float)):
                    accepted_dur_s += float(dur_s)
                clean_rec = {
                    "clip_id": item["clip_id"],
                    "audio_path": item["audio_path"],
                    "duration_s": dur_s,
                    "text": final_text,
                    "dominant_lang": dominant_lang,
                    "is_danglish": is_danglish,
                    "english_terms": english_terms,
                    "confidence": confidence,
                    "fusion_source": fusion_source,
                    "danglish_score": dscore["danglish_score"],
                    "max_pairwise_wer": item["metrics"]["max_pairwise_wer"],
                }
                # Preserve show/speaker/split/source metadata when present
                for meta_k in ("split", "source", "podcast_or_dataset", "speaker_or_show_id", "show_name", "show_slug", "episode_id"):
                    if meta_k in item:
                        clean_rec[meta_k] = item[meta_k]

                f_acc.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")
                if is_danglish:
                    f_dg.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")
                    counts["accepted_danglish"] += 1
                    if isinstance(dur_s, (int, float)):
                        accepted_dg_dur_s += float(dur_s)
                for term in english_terms:
                    en_term_freq[term.lower()] += 1
            else:
                drop_reasons[drop_reason or "unknown"] += 1

    summary = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(in_path),
        "judge_model": args.judge_model if not args.skip_llm else None,
        "fast_danish_consensus": bool(args.fast_danish_consensus),
        "total_input": len(enriched),
        "routing": {
            "fast_consensus": n_fast,
            "fast_danish_consensus": n_fast_da,
            "total_fast": n_fast + n_fast_da,
            "llm_judge": n_judge,
            "drop_empty": n_empty,
            "likely_danglish": n_likely_dg,
        },
        "counts": dict(counts),
        "accepted_total": counts["accepted_fast"] + counts["accepted_llm"],
        "accepted_hours": round(accepted_dur_s / 3600.0, 3),
        "accepted_danglish_hours": round(accepted_dg_dur_s / 3600.0, 3),
        "drop_reasons": dict(drop_reasons.most_common()),
        "top_english_terms": en_term_freq.most_common(40),
        "outputs": {
            "fused_all": str(fused_all_path),
            "accepted": str(accepted_path),
            "accepted_danglish": str(accepted_dg_path),
        },
    }
    summary_path = out_dir / "fusion_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[fuse] Done: accepted={summary['accepted_total']}/{len(enriched)} "
        f"(fast={counts['accepted_fast']}, llm={counts['accepted_llm']}, danglish={counts['accepted_danglish']}, "
        f"hours={summary['accepted_hours']}h) -> {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
