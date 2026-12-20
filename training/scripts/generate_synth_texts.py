#!/usr/bin/env python3
"""
Step 1: Generate 3,200 diverse, realistic, spoken-style Danglish dictation utterances
using danish-foundation-models/munin-qwen3.5-9B (BF16, <= 22 GB VRAM on GB10).

Outputs:
  - ~/danglish-asr/data/synthetic/train_texts.jsonl (3,000)
  - ~/danglish-asr/data/synthetic/val_texts.jsonl (120)
  - ~/danglish-asr/data/synthetic/test_hard_danglish_texts.jsonl (80, strictly disjoint + english_terms)
  - ~/danglish-asr/data/synthetic/text_generation_stats.json
"""

import gc
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from rapidfuzz import fuzz, process
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

SEED = 20261217
random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path.home() / "danglish-asr"
OUT_DIR = ROOT / "data" / "synthetic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_LOG = OUT_DIR / "raw_generations.jsonl"

MODEL_ID = "danish-foundation-models/munin-qwen3.5-9B"
BATCH_SIZE = 24
LINES_PER_PROMPT = 10

# Exact split targets summing to 3,200 and matching exact category proportions:
# Cat 1: 1120 (35%), Cat 2: 640 (20%), Cat 3: 480 (15%: 240 da->en + 240 en->da),
# Cat 4: 480 (15%), Cat 5: 320 (10%), Cat 6: 160 (5%)
TEST_TARGETS = {
    "cat1_tech": 14,
    "cat2_clause_switch": 28,
    "cat3a_da_to_en": 12,
    "cat3b_en_to_da": 12,
    "cat4_work": 6,
    "cat6_edge_cases": 8,
}  # sum = 80

VAL_TARGETS = {
    "cat1_tech": 42,
    "cat2_clause_switch": 24,
    "cat3a_da_to_en": 9,
    "cat3b_en_to_da": 9,
    "cat4_work": 18,
    "cat5_casual": 12,
    "cat6_edge_cases": 6,
}  # sum = 120

TRAIN_TARGETS = {
    "cat1_tech": 1064,
    "cat2_clause_switch": 588,
    "cat3a_da_to_en": 219,
    "cat3b_en_to_da": 219,
    "cat4_work": 456,
    "cat5_casual": 308,
    "cat6_edge_cases": 146,
}  # sum = 3000

# ============================================================================
# STRICTLY PARTITIONED VOCABULARY & SCENARIO BANKS (TRAIN+VAL vs TEST_HARD)
# ============================================================================

TRAIN_TECH_TERMS = [
    "pushe", "merge", "deploye", "debugge", "refactore", "prompte", "benchmarke",
    "fine-tune", "containerisere", "scrape", "logge ind", "clone repoet",
    "pull request", "feature branch", "staging", "production", "Kubernetes",
    "Docker", "TypeScript", "PyTorch", "Tailscale", "Whisper", "LoRA",
    "agent swarm", "codebase", "API-endpoint", "latency", "throughput",
    "hallucination", "context window", "pipeline", "CI/CD", "regression",
    "stack trace", "memory leak", "unit test", "integration test", "hotfix",
    "rollback", "commit", "rebase", "cherry-pick", "main branch", "code review",
    "linter", "bundler", "webpack", "Vite", "React", "Next.js", "Postgres",
    "Redis", "SQLite", "migration", "schema", "ORM", "JSON payload", "REST API",
    "timeout", "retry logic", "cache invalidation", "load balancer", "cluster",
    "pod", "node", "GPU-memory", "VRAM", "checkpoint", "dataset", "tokenizer",
    "embeddings", "RAG", "eval suite", "system prompt", "tool calling",
    "streaming", "async", "worker thread", "cron job", "SSH-tunnel", "firewall",
    "VPN", "SSL", "token", "auth flow", "middleware", "microservice", "monorepo",
    "package manager", "dependency", "env-fil", "config", "stdout", "logging",
    "crash dump", "profiler", "bottleneck", "batch size", "learning rate",
    "gradient", "overfitting", "inference", "weights", "safetensors", "GGUF",
    "Metal", "CUDA", "Apple Silicon", "Swift", "Xcode", "CLI-tool", "daemon",
    "background task", "local server", "endpoint", "status code", "HTTP 500",
    "build pipeline", "release notes", "changelog", "semantic versioning",
    "bug tracker", "issue", "ticket", "workaround", "edge case", "fallback",
]

TEST_EXCLUSIVE_TECH_TERMS = [
    "WebAssembly", "GraphQL", "Terraform", "Snowflake", "DuckDB", "Prometheus",
    "Grafana", "gRPC", "WebSocket", "Kafka", "Rust", "NixOS", "Neovim", "tmux",
    "Obsidian", "Raycast", "Linear", "Stripe", "Supabase", "Vercel", "Fly.io",
    "Cloudflare Workers", "S3 bucket", "cold start", "race condition", "deadlock",
    "sharding", "idempotency", "backpressure", "circuit breaker", "canary rollout",
    "blue-green deployment", "feature toggle", "schema drift", "vector database",
    "quantization", "KV cache", "speculative decoding", "beam search", "distillation",
    "zero-shot", "few-shot", "telemetry", "observability", "rate limiter", "webhook",
    "reverse proxy", "TLS certificate", "OAuth handshake", "memory-mapped file",
    "zero-copy", "ring buffer", "mutex lock", "heap snapshot", "flame graph",
]
TEST_EXCLUSIVE_LOWER = {t.lower() for t in TEST_EXCLUSIVE_TECH_TERMS if len(t) >= 5}

TRAIN_TECH_DOMAINS = [
    "backend API development and bug fixing",
    "Docker containers and Kubernetes cluster operations",
    "PyTorch model training, LoRA fine-tuning, and eval benchmarks",
    "Git workflows, feature branches, rebasing, and code reviews",
    "TypeScript and React frontend debugging",
    "Database migrations, Postgres queries, and Redis caching",
    "LLM prompting, context windows, RAG, and agent swarms",
    "Whisper speech-to-text, audio pipelines, and Metal/CUDA inference",
    "CI/CD build failures, staging deployments, and production hotfixes",
    "Tailscale networking, SSH tunnels, Linux servers, and CLI automation",
    "Performance profiling, latency reduction, and memory leak hunting",
    "Auth flows, API keys, rate limits, and error handling",
]

TRAIN_WORK_TERMS = [
    "onboarding flow", "churn rate", "roadmap", "backlog", "sprint review",
    "stakeholder", "feedback loop", "pitch deck", "pricing tier", "A/B-test",
    "go-to-market", "follow-up", "action items", "deadline", "sync call",
    "standup", "retrospective", "product-market fit", "conversion rate",
    "retention", "user interview", "customer discovery", "wireframe",
    "design system", "prototype", "KPI", "OKR", "burn rate", "runway",
    "fundraising", "seed round", "investor update", "demo day", "launch plan",
    "beta users", "waitlist", "feature request", "support ticket", "SLA",
    "Slack-tråd", "calendar invite", "slide deck", "executive summary",
    "one-pager", "deliverable", "milestone", "blocker", "alignment",
    "ownership", "sign-off", "rollout", "newsletter", "landing page",
    "funnel", "lead generation", "outbound", "cold outreach", "CRM",
    "enterprise deal", "trial period", "self-serve", "paywall", "upsell",
    "quarterly target", "weekly sync", "async update", "handoff", "briefing",
]

TEST_EXCLUSIVE_WORK_TERMS = [
    "quarterly business review", "enterprise procurement", "legal compliance",
    "design critique", "usability study", "post-mortem writeup", "incident response",
    "on-call rotation", "vendor lock-in", "technical debt", "scope creep",
    "bandwidth constraints", "renewal negotiation", "channel partner",
    "churn analysis", "board memo", "revenue forecast", "expansion ARR",
    "product telemetry", "release readiness",
]

TRAIN_WORK_DOMAINS = [
    "dictating a quick Slack message to a product team",
    "dictating a follow-up email after a client call",
    "updating colleagues during a morning standup",
    "discussing SaaS pricing, churn, and onboarding improvements",
    "preparing a startup pitch deck and investor update",
    "planning a sprint backlog and prioritizing feature requests",
    "coordinating a product launch, waitlist, and go-to-market campaign",
    "giving UX/design feedback on prototypes and A/B-tests",
    "aligning with stakeholders on deadlines and action items",
    "running a retrospective and unblocking team dependencies",
]

TRAIN_CASUAL_IDIOMS = [
    "fair enough", "by the way", "to be honest", "make sense", "makes sense",
    "random", "awkward", "vibe", "mindset", "overkill", "low-key",
    "game changer", "no brainer", "long story short", "next level",
    "guilty pleasure", "red flag", "plot twist", "comfort zone",
    "reality check", "gut feeling", "big deal", "hands down",
    "at the end of the day", "out of the blue", "on point", "hit or miss",
    "dealbreaker", "small talk", "first world problem", "wishful thinking",
    "mixed feelings", "worst case", "best case", "full circle", "deep dive",
    "quick win", "sanity check", "silver lining", "side note", "hot take",
    "high maintenance", "chill", "cringe", "hype", "burnout", "self-care",
    "bucket list", "cheat meal", "binge-watche", "weekend getaway", "road trip",
]

TRAIN_CASUAL_DOMAINS = [
    "chatting with a friend about weekend plans and coffee spots",
    "talking about a new TV series, movie, or podcast episode",
    "venting about commuting, Danish weather, and biking in the rain",
    "discussing workouts, running, gym routines, and sleep habits",
    "apartment hunting, renovating, and buying furniture",
    "cooking dinner, trying a new restaurant, or ordering takeout",
    "planning a vacation, booking flights, and packing",
    "reflecting on work-life balance, stress, and hobbies",
    "sending a casual voice note to a sibling or partner",
    "talking about concerts, books, gaming, or music",
]

TRAIN_CLAUSE_TOPICS = [
    "dictating voice commands and coding instructions to an AI assistant",
    "explaining a software architecture decision to Danish colleagues",
    "quoting an English colleague or customer during a meeting recap",
    "describing a tricky bug, deployment step, or test requirement",
    "discussing product strategy, user feedback, and launch risks",
    "talking about podcasts, YouTube videos, tech news, and articles",
    "making everyday plans, travel arrangements, and dinner bookings",
    "giving instructions for automating workflows and reviewing pull requests",
    "talking about AI models, voice recognition, and local hardware",
    "writing a Slack update that mixes Danish commentary with English specs",
]

TRAIN_BIDIR_TOPICS = [
    "software release updates, bug fixes, and code reviews",
    "AI engineering, benchmarks, and model training status",
    "team standups, meeting rescheduling, and Slack check-ins",
    "product feedback, customer calls, and onboarding tweaks",
    "everyday life in Copenhagen, coffee, travel, and weekend plans",
    "remote work, international colleagues, and async handoffs",
    "debugging cloud infrastructure, staging servers, and logs",
    "brainstorming new features, UX flows, and experiments",
]

TRAIN_EDGE_SEEDS = [
    # Brands & tools
    "Dotspeak", "Codictate", "DGX Spark", "MacBook Pro", "Hugging Face",
    "GitHub", "Qwen", "Claude Code", "Antigravity", "OpenAI", "Anthropic",
    "Whisper", "Tailscale", "Cloudflare", "Cursor", "Notion", "Slack",
    "Figma", "PyTorch", "CUDA", "Ollama", "vLLM", "Apple Silicon",
    # Tricky Danish phrases / homophones
    "sværm af agenter", "ordentligt", "ligger", "lægger", "nogle", "nogen",
    "synes", "syntes", "hører", "kører", "rød", "rødt", "større", "størst",
    "være", "vejr", "hver", "hvor", "selvfølgelig", "egentlig", "overhovedet",
    "dør", "får", "for", "gjorde", "betyder", "skærm", "svær",
    # Mixed Danish-English compounds
    "backend-serveren", "staging-miljøet", "AI-agenterne", "pull-requesten",
    "Docker-containeren", "API-nøglen", "benchmark-resultaterne", "Slack-tråden",
    "Whisper-modellen", "codebase-strukturen", "prompt-templaten", "cloud-clusteret",
    "feature-branchen", "frontend-koden", "database-migreringen", "config-filen",
    # Numbers, versions, acronyms, dates
    "v2.4", "99,5 procent", "16 gigabyte", "Q3", "HTTP 429", "UTF-8",
    "JSON", "SSH", "DNS", "14. marts", "klokken 14:30", "32 bit", "64 gigabyte",
    "klokken 09:15", "200 millisekunder", "v3.1", "HTTP 502", "2,5 millioner",
]

TEST_EDGE_SEEDS = [
    "WebAssembly-modulet", "GraphQL-skemaet", "Terraform-scriptet",
    "Grafana-dashboardet", "Kafka-køen", "Supabase-databasen",
    "Webhook-endpointet", "TLS-certifikatet", "OAuth-flowet",
    "v4.8", "97,2 procent", "48 gigabyte", "Q4", "HTTP 503", "YAML",
    "gRPC", "23. november", "klokken 16:45", "120 millisekunder",
    "størrelse", "forskellige", "muligvis", "øjeblikkeligt", "selvom",
    "allerede", "hvorvidt", "sandsynligvis", "udelukkende", "umiddelbart",
]

SPEAKER_STYLES = [
    "dictating a concise Slack message to a teammate",
    "dictating an email while walking",
    "speaking naturally in a quick team standup",
    "prompting an AI coding assistant via voice dictation",
    "leaving an informal voice memo to a colleague or friend",
    "explaining a situation aloud during a video call",
    "dictating notes into a personal scratchpad",
    "asking a direct question to a coworker",
    "giving quick review feedback aloud",
    "summarizing what just happened in a meeting",
]

STARTER_HINTS = [
    "Start with varied natural openings (questions like 'Kan du...', 'Har I...', 'Ved du om...').",
    "Start with varied casual Danish openings ('Altså,', 'Hør lige,', 'Prøv lige at', 'Lige en hurtig ting:').",
    "Start with imperatives or suggestions ('Husk at', 'Lad os', 'Skal vi ikke', 'Gider du lige').",
    "Start with situational framing ('Efter mødet i morges', 'Inden vi lukker ned', 'I går aftes', 'Lige nu ser det ud til').",
    "Avoid starting sentences with 'Jeg' or 'Vi'; vary subjects (colleagues, systems, customers, 'Der er', 'Det ser ud til').",
    "Use realistic conversational rhythm, occasional short 2-sentence pairs, and natural punctuation (commas, question marks).",
]

# ============================================================================
# LANGUAGE VALIDATOR (Danish vs English detection using system dict + lexicon)
# ============================================================================

def load_english_dict():
    words = set()
    for p in ["/usr/share/dict/american-english", "/usr/share/dict/british-english"]:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    w = line.strip()
                    if not w or "'" in w or not w.isascii():
                        continue
                    wl = w.lower()
                    if len(wl) >= 2:
                        words.add(wl)
    extra = {
        "api", "apis", "async", "auth", "backend", "backlog", "benchmark", "benchmarks",
        "binge", "blocker", "bundler", "burnout", "cache", "caching", "changelog",
        "chatbot", "chill", "churn", "cli", "cloudflare", "codebase", "codictate",
        "config", "container", "containers", "cringe", "cron", "cuda", "cursor",
        "daemon", "dashboard", "dataset", "datasets", "deadlock", "debug", "debugging",
        "deliverable", "demo", "deploy", "deployed", "deploying", "deployment", "devops",
        "dgx", "distillation", "docker", "dotspeak", "duckdb", "embeddings", "endpoint",
        "endpoints", "eval", "evals", "fallback", "figma", "finetune", "firewall",
        "frontend", "fundraising", "gguf", "github", "gitlab", "grafana", "graphql",
        "grpc", "hallucinate", "hallucination", "hallucinations", "handoff", "hotfix",
        "huggingface", "hype", "idempotency", "infra", "json", "kafka", "kpi", "kpis",
        "kubernetes", "latency", "linear", "linter", "llm", "llms", "localhost", "logging",
        "login", "logout", "lora", "macbook", "macos", "microservice", "microservices",
        "middleware", "monorepo", "mutex", "neovim", "nextjs", "nixos", "notion", "oauth",
        "observability", "obsidian", "okr", "okrs", "ollama", "onboarding", "openai",
        "orm", "outbound", "overfitting", "overkill", "payload", "paywall", "pipeline",
        "pipelines", "postgres", "postgresql", "profiler", "prometheus", "prompt",
        "prompting", "prompts", "pytorch", "quantization", "qwen", "rag", "raycast",
        "react", "rebase", "rebasing", "redis", "refactor", "refactored", "refactoring",
        "repo", "repos", "roadmap", "rollback", "rollout", "runway", "rust", "saas",
        "safetensors", "scalability", "schema", "scrape", "scraping", "sharding",
        "signup", "sla", "slack", "snowflake", "sqlite", "ssh", "ssl", "staging",
        "stakeholder", "stakeholders", "standup", "stdout", "stripe", "supabase",
        "swift", "sync", "tailscale", "telemetry", "terraform", "throughput", "timeout",
        "tls", "tmux", "tokenizer", "tokens", "typescript", "upsell", "usability",
        "vercel", "vibe", "vibes", "vite", "vllm", "vpn", "vram", "waitlist",
        "webassembly", "webhook", "webhooks", "webpack", "websocket", "whisper",
        "wireframe", "wireframes", "workaround", "workflow", "workflows", "xcode", "yaml",
    }
    words |= extra
    return words

EN_DICT = load_english_dict()

DANISH_COMMON = {
    "og", "jeg", "det", "at", "en", "den", "til", "er", "som", "på", "de", "med",
    "han", "af", "for", "ikke", "der", "var", "mig", "sig", "men", "et", "har",
    "om", "vi", "min", "havde", "ham", "hun", "nu", "over", "da", "fra", "du",
    "ud", "sin", "dem", "os", "op", "man", "hans", "hvor", "eller", "hvad", "skal",
    "selv", "her", "alle", "vil", "blev", "kunne", "ind", "når", "være", "dog",
    "noget", "ville", "jo", "deres", "efter", "ned", "skulle", "denne", "end",
    "dette", "mit", "også", "under", "have", "dig", "anden", "hende", "mine", "alt",
    "meget", "sit", "sine", "vor", "mod", "disse", "hvis", "din", "nogle", "hos",
    "blive", "mange", "ad", "bliver", "hendes", "været", "thi", "jer", "sådan",
    "så", "kan", "lige", "vores", "bare", "godt", "lidt", "før", "hele", "inden",
    "uden", "mellem", "burde", "måske", "faktisk", "stadig", "blevet", "gjorde",
    "siger", "sagde", "synes", "syntes", "tror", "ved", "tænker", "mangler",
    "hedder", "kigger", "fikset", "kører", "bruger", "virker", "laver", "prøver",
    "snakker", "skriver", "læser", "ellers", "fordi", "mens", "simpelthen",
    "ordentligt", "overhovedet", "virkelig", "selvfølgelig", "egentlig", "næste",
    "sidste", "første", "andre", "tredje", "møde", "mødet", "kunder", "kunderne",
    "kunde", "besked", "tråden", "koden", "kode", "fejlen", "fejl", "sproget",
    "eftermiddag", "morgen", "aften", "mandag", "tirsdag", "onsdag", "torsdag",
    "fredag", "lørdag", "søndag", "uge", "ugen", "måned", "året", "dag", "dage",
    "gang", "gange", "tid", "tiden", "ting", "problem", "problemer", "arbejde",
    "arbejdet", "projekt", "projektet", "fil", "filen", "side", "siden", "hold",
    "holdet", "brugerne", "brugere", "klokken", "procent", "kroner", "helt",
    "rigtig", "rigtigt", "direkte", "hurtig", "hurtigt", "hurtigere", "bedre",
    "bedst", "værre", "værst", "ny", "nye", "nyt", "god", "gode", "stor", "store",
    "stort", "større", "størst", "lille", "små", "lang", "langt", "lange", "nem",
    "nemt", "nemme", "svær", "svært", "svære", "klar", "klart", "fed", "fede",
    "fedt", "vildt", "sindssygt", "altså", "nok", "vel", "hør", "prøv", "husk",
    "lad", "gider", "komme", "kommer", "kom", "kommet", "gå", "går", "gik", "gået",
    "tage", "tager", "tog", "taget", "give", "giver", "gav", "givet", "se", "ser",
    "set", "få", "får", "fik", "fået", "gøre", "gør", "gjort", "finde", "finder",
    "fandt", "fundet", "sende", "sender", "sendte", "sendt", "ligger", "ligge",
    "lægger", "lægge", "hører", "høre", "køre", "kørte", "kørt", "bruge", "brugte",
    "brugt", "lave", "lavede", "lavet", "prøve", "prøvede", "prøvet", "snakke",
    "snakkede", "skrive", "skrev", "skrevet", "læse", "læste", "læst", "kigge",
    "kiggede", "tænke", "tænkte", "vide", "vidste", "tro", "troede", "sige", "sagt",
    "mangle", "manglede", "virke", "virkede", "betyder", "betyde", "sværm",
    "agenter", "agenterne", "skærm", "dør", "rød", "rødt", "vejr", "vejret",
    "hver", "hvert", "nogen", "ingen", "intet", "aldrig", "altid", "ofte",
    "sjældent", "igen", "sammen", "alene", "tilbage", "frem", "videre", "rundt",
    "omkring", "igennem", "imellem", "hen", "væk", "hjem", "hjemme", "ude", "inde",
    "oppe", "nede", "kontor", "kontoret", "løsning", "løsningen", "planen", "mål",
    "målet", "resultat", "resultatet", "tal", "tallene", "billede", "tekst",
    "teksten", "lyd", "lyden", "stemme", "stemmen", "sprog", "ord", "ordet",
    "sætning", "sætningen", "navn", "navnet", "nummer", "dato", "tidspunkt",
    "spørgsmål", "svar", "idé", "ide", "mening", "forskel", "masse", "slags",
    "måde", "grund", "plads", "styr", "brug", "nødt", "muligt", "muligvis",
    "allerede", "selvom", "hvorvidt", "sandsynligvis", "udelukkende", "umiddelbart",
    "øjeblikkeligt", "forskellige", "størrelse", "par", "stykker", "time", "timer",
    "minut", "minutter", "halv", "halvt", "kvarter", "marts", "april", "maj",
    "juni", "juli", "august", "september", "oktober", "november", "december",
    "januar", "februar", "i", "å", "æ", "ø", "nej", "ja", "hej", "tak", "undskyld",
    "gerne", "heller", "helst", "endnu", "netop", "især", "oftest", "næsten",
    "cirka", "stadigvæk", "desværre", "heldigvis", "naturligvis",
    "åbenbart", "pludselig", "endelig", "straks", "medmindre", "såfremt", "hvorfor",
    "hvordan", "hvem", "hvornår", "hvilken", "hvilket", "hvilke", "derfor",
    "dermed", "desuden", "samtidig", "alligevel", "imidlertid", "nemlig",
    "sjovt", "træt", "sulten", "koldt", "varmt", "regner", "solskin",
    "kaffe", "aftensmad", "frokost", "lejlighed", "cykel", "toget", "bussen",
    "flyet", "ferie", "venner", "familie", "kollega", "kolleger", "chefen",
    "teamet", "firmaet", "virksomheden", "markedet", "produktet",
    "systemet", "serveren", "databasen", "modellen", "brugeren", "klienten",
    "version", "opdatering", "opdateringen", "ændring", "ændringer", "rettelse",
    "gennemgang", "tjek", "tjekke", "tjekker", "tjekkede", "fikse", "fikser",
    "fiksede", "hente", "henter", "hentede", "gemme", "gemmer", "slette", "sletter",
    "starte", "starter", "startede", "stoppe", "stopper", "stoppede", "åbne",
    "åbner", "lukke", "lukker", "skifte", "skifter", "vælge", "vælger", "fortælle",
    "fortæller", "forklare", "forklarer", "spørge", "spørger", "svare", "svarer",
    "hjælpe", "hjælper", "vente", "venter", "mødes", "ringe", "ringer",
    "dele", "deler", "vise", "viser", "teste", "tester", "testede", "bygge",
    "bygger", "bygget", "opdatere", "opdaterer", "opdaterede", "planlægge",
    "diskutere", "gennemgå", "overveje", "foreslå", "acceptere", "afvise",
    "godkende", "godkendelse", "bekræfte", "håndtere", "håndterer", "sikre",
    "sikrer", "undgå", "forstå", "forstår", "huske", "husker", "glemme", "glemmer",
    "miste", "mister", "vinde", "vinder", "købe", "køber", "sælge", "sælger",
    "betale", "betaler", "koster", "koste", "tjene", "tjener", "spare", "sparer",
    "bo", "bor", "rejse", "rejser", "spise", "spiser", "drikke", "drikker",
    "sove", "sover", "løbe", "løber", "træne", "træner", "lytte", "lytter",
    "føle", "føler", "elske", "elsker", "hade", "hader", "savne",
    "savner", "glæde", "glæder", "håbe", "håber", "frygte", "regne",
    "passer", "passe", "fungerer", "fungere", "kræver", "kræve", "afhænger",
    "ligner", "lyder", "sker", "skete", "sket", "findes", "gives",
    "fanger", "fange", "fanget", "rammer", "ramme", "slår", "slå", "sætter",
    "sætte", "satte", "sat", "holder", "holde", "holdt", "stiger",
    "falder", "vokser", "svinger", "skaber", "skabe",
    "dansk", "danske", "danmark", "engelsk", "engelske", "københavn", "aarhus",
}

DANISH_EXCLUSIVE = DANISH_COMMON - EN_DICT
DANISH_EXCLUSIVE |= {
    "og", "jeg", "det", "ikke", "til", "med", "har", "vi", "du", "han", "hun",
    "skal", "kan", "lige", "også", "vores", "eller", "hvis", "når", "fra", "efter",
    "før", "godt", "lidt", "her", "der", "noget", "nogle", "meget", "hele", "inden",
    "uden", "mellem", "burde", "skulle", "kunne", "ville", "måske", "faktisk",
    "stadig", "bliver", "blevet", "gjorde", "siger", "sagde", "synes", "syntes",
    "tror", "ved", "tænker", "mangler", "hedder", "kigger", "fikset", "kører",
    "bruger", "virker", "laver", "prøver", "snakker", "skriver", "læser", "ellers",
    "fordi", "mens", "simpelthen", "ordentligt", "overhovedet", "virkelig",
    "selvfølgelig", "egentlig", "eftermiddag", "næste", "sidste", "første", "møde",
    "mødet", "kunder", "kunderne", "besked", "tråden", "koden", "fejlen", "sproget",
    "altså", "hvad", "hvor", "hvordan", "hvorfor", "hvornår", "hvem", "derfor",
    "blev", "havde", "være", "været", "gået", "fået", "taget", "givet", "kommet",
    "skrevet", "sagt", "gjort", "fundet", "sendt", "brugt", "kørt", "lavet",
    "tjekke", "tjekker", "fikse", "fikser", "hente", "henter", "morgen", "aften",
    "fredag", "mandag", "tirsdag", "onsdag", "torsdag", "lørdag", "søndag", "uge",
    "ugen", "klokken", "dansk", "danske", "danmark", "engelsk", "københavn",
    "husk", "gider", "prøv", "hør", "gerne", "desværre", "heldigvis", "næsten",
    "alligevel", "allerede", "selvom", "nemlig", "samtidig", "desuden", "endnu",
    "netop", "bare", "helt", "rigtig", "rigtigt", "hurtigt", "bedre", "store",
    "større", "lille", "små", "mange", "andre", "egen", "eget", "egne", "samme",
    "hver", "hvert", "nogen", "ingen", "altid", "aldrig", "igen", "sammen",
    "tilbage", "videre", "hjemme", "kontoret", "løsning", "spørgsmål", "forskel",
    "brugerne", "kolleger", "teamet", "projektet", "systemet",
    "serveren", "databasen", "modellen", "filen", "siden", "tiden", "gangen",
}

ENGLISH_EXCLUSIVE = EN_DICT - DANISH_COMMON
ENGLISH_FUNCTION = {
    "the", "and", "that", "with", "this", "from", "have", "they", "would", "could",
    "should", "about", "there", "their", "which", "when", "what", "where", "your",
    "our", "just", "please", "before", "after", "because", "need", "make", "sure",
    "check", "update", "really", "actually", "honestly", "basically", "already",
    "always", "never", "still", "every", "something", "anything", "nothing",
    "everything", "someone", "everyone", "between", "through", "without", "within",
    "during", "until", "while", "though", "although", "unless", "whether", "into",
    "onto", "upon", "around", "behind", "above", "below", "against",
    "don't", "can't", "won't", "didn't", "doesn't", "isn't", "aren't", "wasn't",
    "weren't", "haven't", "hasn't", "we're", "you're", "they're", "i'm", "it's",
    "that's", "there's", "let's", "we've", "i've", "you've", "we'll", "i'll",
    "you'll", "we'd", "i'd", "you'd",
}
ENGLISH_EXCLUSIVE |= ENGLISH_FUNCTION

DANGLISH_INFL_RE = re.compile(
    r"^(?:deploy|push|merg|debug|refactor|prompt|benchmark|containeris|scrap|clon|"
    r"ship|cach|profil|stream|sync|ping|scroll|pitch|onboard|upgrad|downgrad|"
    r"rebas|commit|mock|throttl|schedul|orchestrat|serializ|tokeniz|quantiz|"
    r"fine-?tun|distill|binge-?watch|ghost|vibe|chill|hype|flex|roast|spam|"
    r"scale|patch|lint|build|host|book|crash|freez|lag|glitch|render|pars|"
    r"fetch|quer|index|shard|backfill|rollout|trigger|monitor|alert|track|"
    r"convert|retain|churn|upsell|cross-?sell|brainstorm|align|prioritiz|"
    r"delegat|escalat|expedit|streamlin|automate|automatis)(?:e|er|ede|et|es|en|ene|ing|s|d)?$",
    re.IGNORECASE,
)

DANISH_CHAR_RE = re.compile(r"[æøåÆØÅ]")
WORD_RE = re.compile(r"[A-Za-zÆØÅæøåÉé0-9]+(?:[-'][A-Za-zÆØÅæøåÉé0-9]+)*")
ALLOWED_CHARS_RE = re.compile(r"^[A-Za-zÆØÅæøåÉéÜüÖöÄä0-9 .,?!:;'\-–—/%&+()]+$")

BAD_SUBSTRINGS = [
    "**", "__", "`", "http://", "https://", "www.", "<think>", "</think>",
    "her er ", "here are ", "here is ", "eksempel", "example", "utterance",
    "sentence ", "sætning ", "note:", "bemærk:", "kategori", "category",
    "###", "---", "```", "[", "]", "{", "}", "→", "=>",
]

EDGE_CASE_BRANDS = {
    "dotspeak", "codictate", "dgx", "spark", "macbook", "hugging", "github",
    "qwen", "claude", "antigravity", "openai", "anthropic", "whisper",
    "tailscale", "cloudflare", "cursor", "notion", "slack", "figma", "pytorch",
    "cuda", "ollama", "vllm", "kubernetes", "docker", "typescript", "webassembly",
    "graphql", "terraform", "snowflake", "duckdb", "prometheus", "grafana",
    "grpc", "websocket", "kafka", "nixos", "neovim", "tmux", "obsidian",
    "raycast", "linear", "stripe", "supabase", "vercel", "fly.io",
}

def clean_line(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"^\s*(?:\d+[.)]\s+|[-*•–—]\s+)", "", s).strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace('"', "")
    return s

def split_sentences(text: str):
    protected = re.sub(r"\b(f\.eks|bl\.a|ca|kl|osv|dvs|nr|stk|dr|mr|ms|vs|etc|e\.g|i\.e)\.", r"\1<DOT>", text, flags=re.IGNORECASE)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    protected = re.sub(r"\b(Next|Vue|Node|Fly|React)\.(js|io|ts)\b", r"\1<DOT>\2", protected)
    protected = re.sub(r"(\d+)\.\s+(januar|februar|marts|april|maj|juni|juli|august|september|oktober|november|december)\b", r"\1<DOT> \2", protected, flags=re.IGNORECASE)
    parts = re.split(r"(?<=[.!?])\s+", protected.strip())
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]

def classify_token(tok: str) -> str:
    tl = tok.lower()
    if tl.isdigit() or re.match(r"^\d+[,./:-]\d+$", tl):
        return "NUM"
    if DANISH_CHAR_RE.search(tok):
        if "-" in tok:
            parts = [p.lower() for p in tok.split("-") if p]
            if any(p in ENGLISH_EXCLUSIVE or p in EDGE_CASE_BRANDS for p in parts):
                return "DANGLISH"
        return "DA"
    if tl in DANISH_EXCLUSIVE:
        return "DA"
    if DANGLISH_INFL_RE.match(tl):
        if tl in ENGLISH_EXCLUSIVE:
            return "EN"
        return "DANGLISH"
    if "-" in tok:
        parts = [p.lower() for p in tok.split("-") if p]
        has_en = any(p in ENGLISH_EXCLUSIVE or p in EDGE_CASE_BRANDS for p in parts)
        has_da = any(p in DANISH_EXCLUSIVE or DANISH_CHAR_RE.search(p) for p in parts)
        if has_en and has_da:
            return "DANGLISH"
        if has_en:
            return "EN"
    if "'" in tl:
        base = tl.split("'")[0]
        if tl in ENGLISH_FUNCTION:
            return "EN"
        if base in ENGLISH_EXCLUSIVE and tl.endswith(("'en", "'et", "'er", "'e", "'s")):
            return "DANGLISH"
        if base in ENGLISH_EXCLUSIVE:
            return "EN"
    if tl in ENGLISH_EXCLUSIVE or tl in EDGE_CASE_BRANDS:
        return "EN"
    if tl in DANISH_COMMON:
        return "DA_SOFT"
    if re.search(r"(erne|heden|elsen|ningen|skabet|agtig|mæssig)$", tl):
        return "DA"
    return "UNK"

def validate_utterance(text: str, cat: str, is_test: bool = False) -> tuple[bool, str]:
    if not text or len(text) < 25 or len(text) > 360:
        return False, "len_chars"
    low = text.lower()
    for bad in BAD_SUBSTRINGS:
        if bad in low:
            return False, f"bad_substr:{bad}"
    if not ALLOWED_CHARS_RE.match(text):
        return False, "bad_chars"
    if not (text[0].isupper() or text[0].isdigit()):
        return False, "no_cap"
    if text[-1] not in ".?!":
        return False, "no_end_punct"
    words = WORD_RE.findall(text)
    if not (8 <= len(words) <= 45):
        return False, f"word_count:{len(words)}"
    sents = split_sentences(text)
    if not (1 <= len(sents) <= 3):
        return False, f"sent_count:{len(sents)}"

    if not is_test:
        for term in TEST_EXCLUSIVE_LOWER:
            if term in low:
                return False, f"test_term_leak:{term}"

    tags = [classify_token(w) for w in words]
    n_da = sum(t == "DA" for t in tags)
    n_da_all = sum(t in ("DA", "DA_SOFT") for t in tags)
    n_en = sum(t == "EN" for t in tags)
    n_dg = sum(t == "DANGLISH" for t in tags)

    if cat in ("cat1_tech", "cat4_work", "cat5_casual"):
        if n_da < 3 or (n_en + n_dg) < 2:
            return False, f"mix_fail:da={n_da},en={n_en},dg={n_dg}"
        if n_da_all < 5:
            return False, "too_little_da"
        return True, "ok"

    elif cat == "cat6_edge_cases":
        has_edge = (
            any(w.lower() in EDGE_CASE_BRANDS for w in words)
            or any("-" in w for w in words)
            or any(any(c.isdigit() for c in w) for w in words)
            or (n_en + n_dg) >= 1
        )
        if n_da < 2 or not has_edge or (n_en + n_dg) < 1:
            return False, f"edge_fail:da={n_da},en={n_en},dg={n_dg}"
        return True, "ok"

    elif cat == "cat2_clause_switch":
        best_run = (0, -1, -1)
        n = len(tags)
        i = 0
        while i < n:
            if tags[i] == "EN":
                j = i
                en_cnt = 0
                while j < n and tags[j] not in ("DA", "DANGLISH"):
                    if tags[j] == "EN":
                        en_cnt += 1
                    elif tags[j] == "DA_SOFT":
                        if words[j].lower() not in EN_DICT:
                            break
                    j += 1
                k = j - 1
                while k >= i and tags[k] != "EN":
                    k -= 1
                span_len = k - i + 1
                if en_cnt >= 5 and span_len >= 5 and en_cnt > best_run[0]:
                    best_run = (en_cnt, i, k)
                i = max(j, i + 1)
            else:
                i += 1
        en_cnt, start_i, end_i = best_run
        if en_cnt < 5:
            return False, f"clause_short:{en_cnt}"
        da_before = sum(t in ("DA", "DA_SOFT") for t in tags[:start_i])
        da_excl_before = sum(t == "DA" for t in tags[:start_i])
        da_after = sum(t in ("DA", "DA_SOFT") for t in tags[end_i + 1:])
        da_excl_after = sum(t == "DA" for t in tags[end_i + 1:])
        if da_before < 2 or da_excl_before < 1:
            return False, f"no_da_before:{da_before}/{da_excl_before}"
        if da_after < 2 or da_excl_after < 1:
            return False, f"no_da_after:{da_after}/{da_excl_after}"
        return True, "ok"

    elif cat in ("cat3a_da_to_en", "cat3b_en_to_da"):
        if len(sents) < 2:
            return False, "need_2_sents"
        def sent_stats(s):
            sw = WORD_RE.findall(s)
            st = [classify_token(w) for w in sw]
            has_dk_char = bool(DANISH_CHAR_RE.search(s))
            da_e = sum(t == "DA" for t in st)
            da_a = sum(t in ("DA", "DA_SOFT") for t in st)
            en_e = sum(t == "EN" for t in st)
            en_dict_cnt = sum(w.lower() in EN_DICT for w in sw)
            return len(sw), has_dk_char, da_e, da_a, en_e, en_dict_cnt

        s1 = sent_stats(sents[0])
        rest = sent_stats(" ".join(sents[1:]))
        if cat == "cat3a_da_to_en":
            if s1[0] < 4 or s1[2] < 2 or s1[3] < 3:
                return False, f"s1_not_da:{s1}"
            if rest[0] < 4 or rest[1] or rest[2] > 0 or rest[4] < 3 or (rest[5] / max(rest[0], 1)) < 0.72:
                return False, f"s2_not_en:{rest}"
            return True, "ok"
        else:
            if s1[0] < 4 or s1[1] or s1[2] > 0 or s1[4] < 3 or (s1[5] / max(s1[0], 1)) < 0.72:
                return False, f"s1_not_en:{s1}"
            if rest[0] < 4 or rest[2] < 2 or rest[3] < 4:
                return False, f"s2_not_da:{rest}"
            return True, "ok"

    return False, "unknown_cat"


# ============================================================================
# COMBINATORIAL PROMPT BUILDERS
# ============================================================================

SYSTEM_PROMPT = (
    "You are an expert Danish-English (Danglish) speech dataset writer. "
    "You write ultra-natural, authentic spoken dictation utterances as spoken by modern Danes at work and in everyday life. "
    "Use correct, idiomatic Danish grammar (e.g., 'deployer', 'pusher', 'merger', 'debugger', 'refaktorerer', 'cloner', 'crasher', 'tester') "
    "and correct, idiomatic English for all English words, clauses, and sentences. "
    "STRICT FORMAT RULES:\n"
    "- Output ONLY the requested utterances, one utterance per line.\n"
    "- NO numbering, NO bullets, NO dashes, NO markdown, NO emojis, NO quotation marks, NO explanations.\n"
    "- Each utterance must be 1 to 3 sentences, 10 to 40 words long, properly capitalized and punctuated."
)

def build_prompt(cat: str, is_test: bool = False) -> str:
    style = random.choice(SPEAKER_STYLES)
    starter = random.choice(STARTER_HINTS)

    if cat == "cat1_tech":
        if is_test:
            seeds = random.sample(TEST_EXCLUSIVE_TECH_TERMS, 8)
            domain = "systems engineering, cloud observability, databases, ML inference, and dev tooling"
        else:
            seeds = random.sample(TRAIN_TECH_TERMS, 8)
            domain = random.choice(TRAIN_TECH_DOMAINS)
        return (
            f"Write {LINES_PER_PROMPT} unique spoken Danglish dictation utterances (1-2 sentences, 12-35 words each) "
            f"in the context of {domain}, while {style}.\n"
            f"Each utterance must be in natural spoken Danish grammar with 2 to 5 English tech/AI/dev terms or Danglish verbs woven in naturally.\n"
            f"Weave in different subsets of these terms (1-3 per utterance, don't force all into one line): {', '.join(seeds)}.\n"
            f"{starter}\n"
            f"Examples of natural style (do NOT copy these):\n"
            f"Kan du ikke lige reviewe den pull request inden frokost, så vi kan merge den til staging?\n"
            f"Vi bliver nødt til at debugge den memory leak i backend-serveren før vi deployer til production.\n"
            f"Output {LINES_PER_PROMPT} brand-new lines now:"
        )

    elif cat == "cat2_clause_switch":
        if is_test:
            seeds = random.sample(TEST_EXCLUSIVE_TECH_TERMS + TEST_EXCLUSIVE_WORK_TERMS, 8)
            topic = "cloud infrastructure, LLM inference, incident post-mortems, design critiques, and everyday international work"
        else:
            seeds = random.sample(TRAIN_TECH_TERMS + TRAIN_WORK_TERMS + TRAIN_CASUAL_IDIOMS, 8)
            topic = random.choice(TRAIN_CLAUSE_TOPICS)
        return (
            f"Write {LINES_PER_PROMPT} unique spoken Danglish utterances (1-2 sentences, 15-38 words each) about {topic}, while {style}.\n"
            f"CRITICAL RULE FOR EVERY SINGLE LINE:\n"
            f"1. START in natural Danish (at least 3 Danish words).\n"
            f"2. SWITCH in the middle to a full, grammatical 6-to-13-word ENGLISH clause.\n"
            f"3. SWITCH BACK to natural Danish at the end (at least 3 Danish words).\n"
            f"Optionally incorporate ideas from: {', '.join(seeds)}.\n"
            f"{starter}\n"
            f"Examples of the exact Danish -> [English clause] -> Danish structure (do NOT copy these):\n"
            f"Når jeg siger please deploy the latest feature branch to staging before our standup meeting, så skal den fange det ordret.\n"
            f"Hvis vi bare kører an end-to-end integration test on the staging cluster, så ved vi med det samme om det virker.\n"
            f"Jeg prøvede at forklare dem at we need to roll back the database migration immediately, men ingen nåede at svare på Slack.\n"
            f"Output {LINES_PER_PROMPT} brand-new lines following that exact Danish -> English clause -> Danish pattern:"
        )

    elif cat == "cat3a_da_to_en":
        if is_test:
            seeds = random.sample(TEST_EXCLUSIVE_TECH_TERMS + TEST_EXCLUSIVE_WORK_TERMS, 6)
            topic = "engineering operations, observability, procurement, vendor reviews, and daily life"
        else:
            seeds = random.sample(TRAIN_TECH_TERMS + TRAIN_WORK_TERMS, 6)
            topic = random.choice(TRAIN_BIDIR_TOPICS)
        return (
            f"Write {LINES_PER_PROMPT} unique spoken bidirectional code-switching utterances (EXACTLY 2 sentences, 14-36 words total) about {topic}, while {style}.\n"
            f"CRITICAL RULE FOR EVERY SINGLE LINE:\n"
            f"- Sentence 1 MUST be completely in natural Danish (with æ/ø/å where natural).\n"
            f"- Sentence 2 MUST be completely in natural, grammatical English (zero Danish words).\n"
            f"You may weave in concepts like: {', '.join(seeds)}.\n"
            f"{starter}\n"
            f"Examples of exact Danish-then-English format (do NOT copy these):\n"
            f"Vi har næsten fået styr på migreringen her til eftermiddag. Just make sure you verify the test suite before pushing anything live.\n"
            f"Gider du lige sende linket til mødet når du har et øjeblik? I want to review the agenda before we jump on the call.\n"
            f"Output {LINES_PER_PROMPT} brand-new 2-sentence lines (Sentence 1 Danish, Sentence 2 English):"
        )

    elif cat == "cat3b_en_to_da":
        if is_test:
            seeds = random.sample(TEST_EXCLUSIVE_TECH_TERMS + TEST_EXCLUSIVE_WORK_TERMS, 6)
            topic = "systems incidents, quarterly reviews, ML optimization, async handoffs, and weekend plans"
        else:
            seeds = random.sample(TRAIN_TECH_TERMS + TRAIN_WORK_TERMS, 6)
            topic = random.choice(TRAIN_BIDIR_TOPICS)
        return (
            f"Write {LINES_PER_PROMPT} unique spoken bidirectional code-switching utterances (EXACTLY 2 sentences, 14-36 words total) about {topic}, while {style}.\n"
            f"CRITICAL RULE FOR EVERY SINGLE LINE:\n"
            f"- Sentence 1 MUST be completely in natural, grammatical English (zero Danish words).\n"
            f"- Sentence 2 MUST be completely in natural Danish (may include a few tech/work terms).\n"
            f"You may weave in concepts like: {', '.join(seeds)}.\n"
            f"{starter}\n"
            f"Examples of exact English-then-Danish format (do NOT copy these):\n"
            f"Hey guys, quick update on the release. Vi har lige fikset den memory leak i backend-serveren, så vi er klar til at shippe i eftermiddag.\n"
            f"Can you double check the latency numbers before lunch? Jeg synes graferne så lidt mærkelige ud efter vi opdaterede clusteret i går.\n"
            f"Output {LINES_PER_PROMPT} brand-new 2-sentence lines (Sentence 1 English, Sentence 2 Danish):"
        )

    elif cat == "cat4_work":
        if is_test:
            seeds = random.sample(TEST_EXCLUSIVE_WORK_TERMS, 7)
            domain = "enterprise procurement, board memos, usability studies, and incident reviews"
        else:
            seeds = random.sample(TRAIN_WORK_TERMS, 8)
            domain = random.choice(TRAIN_WORK_DOMAINS)
        return (
            f"Write {LINES_PER_PROMPT} unique spoken Danish business/startup/product Danglish utterances (1-2 sentences, 12-35 words each) "
            f"while {domain}.\n"
            f"Use natural Danish workplace speech with 2 to 4 English SaaS/product/Slack/business terms.\n"
            f"Draw from these terms (use 1-3 per line): {', '.join(seeds)}.\n"
            f"{starter}\n"
            f"Examples of natural style (do NOT copy these):\n"
            f"Skal vi ikke lige tage en hurtig sync call efter frokost og gennemgå vores roadmap for næste kvartal?\n"
            f"Jeg sender et opdateret pitch deck i Slack-tråden så alle stakeholders har de rigtige tal inden deadline.\n"
            f"Output {LINES_PER_PROMPT} brand-new lines now:"
        )

    elif cat == "cat5_casual":
        seeds = random.sample(TRAIN_CASUAL_IDIOMS, 8)
        domain = random.choice(TRAIN_CASUAL_DOMAINS)
        return (
            f"Write {LINES_PER_PROMPT} unique casual everyday spoken Danish utterances (1-2 sentences, 11-32 words each) "
            f"about {domain}.\n"
            f"Write relaxed, natural spoken Danish that seamlessly drops in everyday English idioms or slang (1 to 3 English expressions per line, NOT tech jargon!).\n"
            f"Draw from these idioms (use 1-2 per line): {', '.join(seeds)}.\n"
            f"{starter}\n"
            f"Examples of natural style (do NOT copy these):\n"
            f"Altså to be honest så var den nye serie lidt hit or miss, men slutningen var helt next level.\n"
            f"Fair enough hvis du ikke orker at tage ud i det her regnvejr, det giver jo helt vildt godt make sense at blive hjemme.\n"
            f"Output {LINES_PER_PROMPT} brand-new lines now:"
        )

    elif cat == "cat6_edge_cases":
        if is_test:
            seeds = random.sample(TEST_EDGE_SEEDS, 8)
        else:
            seeds = random.sample(TRAIN_EDGE_SEEDS, 8)
        return (
            f"Write {LINES_PER_PROMPT} unique spoken Danish/Danglish dictation utterances (1-2 sentences, 10-34 words each) "
            f"that test difficult ASR dictation edge cases: specific tech brand names, tricky Danish homophones, mixed Danish-English hyphenated compounds, acronyms, numbers, versions, or dates.\n"
            f"Use natural Danish speech with 1 to 3 of these specific elements per line: {', '.join(seeds)}.\n"
            f"{starter}\n"
            f"Examples of natural style (do NOT copy these):\n"
            f"Start en kæmpe sværm af agenter i Claude Code og gør det ordentligt før vi tester på DGX Spark.\n"
            f"Jeg har lige opdateret Codictate på min MacBook Pro til v2.4, og latency ligger nu nede på 99,5 procent stabilitet.\n"
            f"Output {LINES_PER_PROMPT} brand-new lines now:"
        )

    raise ValueError(cat)


# ============================================================================
# DEDUPLICATION MANAGER
# ============================================================================

class CorpusPool:
    def __init__(self, max_internal_ratio=85.0, max_prefix_count=8):
        self.items = []
        self.exact_set = set()
        self.norms = []
        self.prefix_counts = Counter()
        self.max_internal_ratio = max_internal_ratio
        self.max_prefix_count = max_prefix_count

    @staticmethod
    def norm(text: str) -> str:
        return re.sub(r"[^a-zæøå0-9 ]+", "", text.lower()).strip()

    @staticmethod
    def prefix3(text: str) -> str:
        ws = WORD_RE.findall(text.lower())
        return " ".join(ws[:3])

    def try_add(self, item: dict, external_checks: list = None) -> tuple[bool, str]:
        text = item["text"]
        n = self.norm(text)
        if n in self.exact_set:
            return False, "exact_dup"
        p3 = self.prefix3(text)
        if self.prefix_counts[p3] >= self.max_prefix_count:
            return False, "prefix_cap"
        if external_checks:
            for ext_norms, thr in external_checks:
                if ext_norms and process.extractOne(n, ext_norms, scorer=fuzz.ratio, score_cutoff=thr) is not None:
                    return False, f"ext_dup_{int(thr)}"
        if self.norms and process.extractOne(n, self.norms, scorer=fuzz.ratio, score_cutoff=self.max_internal_ratio) is not None:
            return False, "fuzzy_dup"
        self.exact_set.add(n)
        self.norms.append(n)
        self.prefix_counts[p3] += 1
        self.items.append(item)
        return True, "added"


def generate_batch(model, tok, prompts: list[str], max_new_tokens=560, temperature=0.88):
    texts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for p in prompts
    ]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    in_len = enc["input_ids"].shape[1]
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.92,
            repetition_penalty=1.06,
            pad_token_id=tok.pad_token_id,
        )
    decoded = [tok.decode(o[in_len:], skip_special_tokens=True) for o in out]
    del enc, out
    return decoded


def extract_english_terms_llm(model, tok, texts: list[str]) -> list[list[str]]:
    sys_p = (
        "You extract English words and multi-word English phrases from Danish-English (Danglish) text. "
        "Output ONLY a valid JSON array of strings containing the exact English terms/phrases as they appear in the input text. "
        "Include English loanwords, technical terms, product names, English idioms, and English clauses (split long clauses into meaningful English phrases or content words). "
        "NEVER include pure Danish words."
    )
    results = []
    bs = 20
    for start in range(0, len(texts), bs):
        chunk = texts[start:start + bs]
        formatted = []
        for t in chunk:
            u = (
                f'Extract all English words/phrases from this utterance as a JSON array of exact substrings:\n"{t}"\n'
                f'JSON array:'
            )
            formatted.append(
                tok.apply_chat_template(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": u}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        enc = tok(formatted, return_tensors="pt", padding=True).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=200,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for idx, o in enumerate(out):
            raw = tok.decode(o[in_len:], skip_special_tokens=True).strip()
            src = chunk[idx]
            src_low = src.lower()
            terms = []
            m = re.search(r"\[.*?\]", raw, flags=re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, list):
                        for item in parsed:
                            if not isinstance(item, str):
                                continue
                            it = item.strip()
                            if len(it) < 2:
                                continue
                            if it.lower() not in src_low:
                                continue
                            if DANISH_CHAR_RE.search(it) and "-" not in it:
                                continue
                            ws = WORD_RE.findall(it.lower())
                            if len(ws) == 1 and ws[0] in DANISH_EXCLUSIVE:
                                continue
                            if it not in terms:
                                terms.append(it)
                except Exception:
                    pass
            if not terms:
                for w in WORD_RE.findall(src):
                    if classify_token(w) in ("EN", "DANGLISH") and w.lower() not in DANISH_EXCLUSIVE:
                        if w not in terms:
                            terms.append(w)
            results.append(terms)
        del enc, out
    return results


def fill_split(
    model,
    tok,
    targets: dict[str, int],
    pool: CorpusPool,
    is_test: bool,
    external_checks: list,
    raw_f,
    max_rounds: int = 35,
):
    counts = Counter(item["category"] for item in pool.items)
    reject_stats = Counter()

    for rnd in range(1, max_rounds + 1):
        deficits = {c: targets[c] - counts[c] for c in targets if counts[c] < targets[c]}
        if not deficits:
            break

        prompts = []
        prompt_cats = []
        total_def = sum(deficits.values())
        for c, d in sorted(deficits.items(), key=lambda x: -x[1]):
            n_p = max(1, round(BATCH_SIZE * (d / total_def)))
            for _ in range(n_p):
                if len(prompts) < BATCH_SIZE:
                    prompts.append(build_prompt(c, is_test=is_test))
                    prompt_cats.append(c)
        cats_cycle = sorted(deficits.keys(), key=lambda x: -deficits[x])
        ci = 0
        while len(prompts) < BATCH_SIZE:
            c = cats_cycle[ci % len(cats_cycle)]
            prompts.append(build_prompt(c, is_test=is_test))
            prompt_cats.append(c)
            ci += 1

        t0 = time.time()
        temp = 0.86 if rnd <= 12 else 0.94
        outputs = generate_batch(model, tok, prompts, max_new_tokens=560, temperature=temp)
        dt = time.time() - t0

        added_this_round = 0
        raw_lines_this_round = 0
        for p_cat, out_text in zip(prompt_cats, outputs):
            for raw_line in out_text.splitlines():
                line = clean_line(raw_line)
                if not line:
                    continue
                raw_lines_this_round += 1
                raw_f.write(json.dumps({"split": "test" if is_test else "trainval", "cat": p_cat, "text": line}, ensure_ascii=False) + "\n")
                if counts[p_cat] >= targets[p_cat]:
                    continue
                ok, reason = validate_utterance(line, p_cat, is_test=is_test)
                if not ok:
                    reject_stats[reason.split(":")[0]] += 1
                    continue
                lang_label = "en" if p_cat == "cat3b_en_to_da" else "da"
                item = {
                    "text": line,
                    "category": p_cat,
                    "lang_label": lang_label,
                    "word_count": len(WORD_RE.findall(line)),
                }
                added, add_reason = pool.try_add(item, external_checks=external_checks)
                if added:
                    counts[p_cat] += 1
                    added_this_round += 1
                else:
                    reject_stats[add_reason] += 1
        raw_f.flush()
        done_str = " ".join(f"{c.split('_')[0]}:{counts[c]}/{targets[c]}" for c in targets)
        print(
            f"[{'TEST' if is_test else 'MAIN'} rnd={rnd:02d}] +{added_this_round} (from {raw_lines_this_round} raw) "
            f"in {dt:.1f}s | {done_str} | GPU peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
            flush=True,
        )
    return counts, reject_stats


def main():
    t_start = time.time()
    print(f"=== Step 1: Generating 3,200 Danglish Utterances with {MODEL_ID} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"Model loaded in {time.time()-t_start:.1f}s | GPU alloc={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    with open(RAW_LOG, "w", encoding="utf-8") as raw_f:
        print("\n--- Phase A: Generating 80 strictly disjoint test_hard_danglish utterances ---", flush=True)
        test_pool = CorpusPool(max_internal_ratio=78.0, max_prefix_count=3)
        test_counts, test_rejects = fill_split(
            model, tok, TEST_TARGETS, test_pool, is_test=True, external_checks=[], raw_f=raw_f, max_rounds=15
        )
        print(f"Test pool complete: {len(test_pool.items)} items | rejects={dict(test_rejects.most_common(10))}", flush=True)

        print("Extracting verified english_terms for test_hard_danglish...", flush=True)
        test_en_terms = extract_english_terms_llm(model, tok, [x["text"] for x in test_pool.items])
        for item, terms in zip(test_pool.items, test_en_terms):
            item["english_terms"] = terms

        print("\n--- Phase B: Generating 120 val utterances (<72% vs test) ---", flush=True)
        val_pool = CorpusPool(max_internal_ratio=82.0, max_prefix_count=4)
        val_counts, val_rejects = fill_split(
            model, tok, VAL_TARGETS, val_pool, is_test=False,
            external_checks=[(test_pool.norms, 72.0)],
            raw_f=raw_f, max_rounds=15,
        )
        print(f"Val pool complete: {len(val_pool.items)} items | rejects={dict(val_rejects.most_common(10))}", flush=True)

        print("\n--- Phase C: Generating 3,000 train utterances (<72% vs test, <80% vs val, <85% internal) ---", flush=True)
        train_pool = CorpusPool(max_internal_ratio=85.0, max_prefix_count=8)
        train_counts, train_rejects = fill_split(
            model, tok, TRAIN_TARGETS, train_pool, is_test=False,
            external_checks=[(test_pool.norms, 72.0), (val_pool.norms, 80.0)],
            raw_f=raw_f, max_rounds=60,
        )
        print(f"Train pool complete: {len(train_pool.items)} items | rejects={dict(train_rejects.most_common(10))}", flush=True)

    random.shuffle(train_pool.items)
    random.shuffle(val_pool.items)
    random.shuffle(test_pool.items)

    def write_jsonl(path: Path, items: list[dict], prefix: str):
        with open(path, "w", encoding="utf-8") as f:
            for idx, it in enumerate(items):
                rec = {
                    "id": f"{prefix}_{idx:04d}",
                    "text": it["text"],
                    "category": it["category"],
                    "lang_label": it["lang_label"],
                    "word_count": it["word_count"],
                }
                if "english_terms" in it:
                    rec["english_terms"] = it["english_terms"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    write_jsonl(OUT_DIR / "train_texts.jsonl", train_pool.items, "synth_train")
    write_jsonl(OUT_DIR / "val_texts.jsonl", val_pool.items, "synth_val")
    write_jsonl(OUT_DIR / "test_hard_danglish_texts.jsonl", test_pool.items, "eval_hard_dg")

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    stats = {
        "model_id": MODEL_ID,
        "wall_seconds": round(time.time() - t_start, 1),
        "peak_gpu_alloc_gb": round(peak_gb, 2),
        "counts": {
            "train": len(train_pool.items),
            "val": len(val_pool.items),
            "test_hard_danglish": len(test_pool.items),
            "total": len(train_pool.items) + len(val_pool.items) + len(test_pool.items),
        },
        "category_breakdown": {
            "train": dict(Counter(x["category"] for x in train_pool.items)),
            "val": dict(Counter(x["category"] for x in val_pool.items)),
            "test_hard_danglish": dict(Counter(x["category"] for x in test_pool.items)),
        },
        "lang_label_breakdown": {
            "train": dict(Counter(x["lang_label"] for x in train_pool.items)),
            "val": dict(Counter(x["lang_label"] for x in val_pool.items)),
            "test_hard_danglish": dict(Counter(x["lang_label"] for x in test_pool.items)),
        },
        "avg_word_count": {
            "train": round(sum(x["word_count"] for x in train_pool.items) / max(len(train_pool.items), 1), 1),
            "val": round(sum(x["word_count"] for x in val_pool.items) / max(len(val_pool.items), 1), 1),
            "test_hard_danglish": round(sum(x["word_count"] for x in test_pool.items) / max(len(test_pool.items), 1), 1),
        },
    }
    (OUT_DIR / "text_generation_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\n=== TEXT GENERATION STATS ===", flush=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)

    print("\n=== 10 SAMPLE GENERATED UTTERANCES ===", flush=True)
    for sample in (test_pool.items[:4] + train_pool.items[:6]):
        extra = f" | en_terms={sample['english_terms']}" if "english_terms" in sample else ""
        print(f"  [{sample['category']} | {sample['lang_label']}] {sample['text']}{extra}", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\nLLM unloaded cleanly. GPU alloc now: {torch.cuda.memory_allocated()/1e9:.3f} GB", flush=True)


if __name__ == "__main__":
    main()
