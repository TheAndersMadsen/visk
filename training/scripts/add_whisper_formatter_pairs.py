#!/usr/bin/env python3
"""
Tier 3 — Whisper-Aware Voicing & Minimal-Pair Repair Dataset Builder (CPU-only).

Generates ~660 train + ~52 eval ultra-clean Whispered Speech Voicing & Minimal-Pair
Repair pairs aligned 100% to Visk (`codictate-rs`) & Codictate Qwen3-4B ChatML
prompts & JSON schemas, then merges & shuffles them with the existing formatter
datasets into:
  - ~/danglish-asr/data/formatter/train_v2_whisper.jsonl
  - ~/danglish-asr/data/formatter/eval_v2_whisper.jsonl

Covers all 4 required categories (strictly ZERO DA<->EN translation!):
  1. English whispered voicing confusions (p/b, t/d, k/g, f/v, s/z)
  2. Danish whispered acoustic confusions:
     - Voicing/aspiration pairs (b/p, d/t, g/k, f/v)
     - Danish blødt d ([ð̠˕]) lenition drops & neuter -et drops
     - Danish stød minimal pairs disambiguated by sentence context
     - Danish +150-250 Hz F1 front-vowel shift confusions (i <-> e <-> æ)
  3. Danglish whispered tech/dev code-switching pairs (T3 Code, Cursor, Rust,
     Swift, Xcode, Tailscale, Whisper, GitHub, API, deploy, commit, PR, branch,
     Docker, async/await, etc.)
  4. Negative / Identity-preservation whispered examples (~15%, including genuine
     minimal-pair twins like hund/mord/bønder/bakke/coat/bull/lock so the model
     never over-corrects accurate whispered speech!)

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import sys
from collections import Counter
from typing import Any

# Strictly CPU-only — never allocate GPU memory!
os.environ["CUDA_VISIBLE_DEVICES"] = ""

DANGLISH_ROOT = pathlib.Path(os.environ.get("DANGLISH_ROOT", str(pathlib.Path.home() / "danglish-asr")))
DATA_DIR = DANGLISH_ROOT / "data"
FORMATTER_DIR = DATA_DIR / "formatter"
SCRIPTS_DIR = DANGLISH_ROOT / "scripts"

# Import exact Visk/Codictate schema helpers & guardrail validator from build_formatter_dataset.py
sys.path.insert(0, str(SCRIPTS_DIR))
import build_formatter_dataset as bfd  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# EXACT Current Visk (`codictate-rs/crates/codictate-formatter/src/prompts.rs`)
# System Prompts + Optional Whisper-Aware Rule
# ─────────────────────────────────────────────────────────────────────────────

VISK_LATEST_FEW_SHOT_DANGLISH = (
    "<|im_start|>user\n"
    "<transcript>\n"
    "øh jeg skal lige tjekke den her fejl klokken 14 nej undskyld klokken 15. "
    "Vi bruger den model til. Til at have det her. Kontekstuelle overblik over vores pull request. "
    "Fordi ellers fejler staging\n"
    "</transcript><|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n\n</think>\n\n"
    '{"text": "Jeg skal lige tjekke den her fejl klokken 15. Vi bruger den model til at have det her '
    'kontekstuelle overblik over vores pull request, fordi ellers fejler staging."}<|im_end|>\n'
)

VISK_LATEST_FEW_SHOT_ENGLISH = (
    "<|im_start|>user\n"
    "<transcript>\n"
    "um let's review the pull request at 2 pm no sorry 3 pm. Where we check the new flow. "
    "We use that model to. To have this. Contextual thing over it. So that it can fix stuff.\n"
    "</transcript><|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n\n</think>\n\n"
    '{"text": "Let\'s review the pull request at 3 PM, where we check the new flow. '
    'We use that model to have this contextual thing over it so that it can fix stuff."}<|im_end|>\n'
)

VISK_LATEST_SHARED_RULES = (
    "Du er en dansk/engelsk (Danglish) dikteringsformaterer for Visk.\n"
    "Følg disse strenge regler uden undtagelse:\n"
    "1. OVERSÆT ALDRIG dansk til engelsk eller engelsk til dansk. Behold nøjagtigt hvert enkelt dansk og engelsk ord præcis som taleren sagde det.\n"
    "2. Bevar Danglish (blandet dansk og engelsk i samme sætning) ordret — både dansk med engelske fagord og engelsk-start til dansk-slut. Ren engelsk forbliver ren engelsk; ren dansk forbliver ren dansk.\n"
    "3. Bevar præcis stavning af camelCase, snake_case, PascalCase, kebab-case, filstier, CLI-flag, URL'er og skærmtermer.\n"
    "4. Fjern fyldord (øh, øhm, altså, um, uh) og gentagelser uden at miste indhold.\n"
    '5. Løs selvrettelser midt i sætningen så kun talerens endelige ordlyd bevares (fx "klokken 14 nej undskyld klokken 15" -> "klokken 15").\n'
    '6. Reparer falske pause-punktummer og stamme-gentagelser hen over pauser: talegenkendelse indsætter ofte falske punktummer og stort bogstav når taleren tænker midt i en sætning. '
    'Flet brudte fragmenter til én naturlig sætning når et punktum står midt i en sætning (efter fx "to.", "that.", "and.", "til.", "at.", "og.", "som.", "med.", "skal.", "kan.") '
    'ELLER når en fortsættende bisætning står efter et falsk punktum (fx ". Where" -> ", where", ". Which" -> ", which", ". So that" -> " so that", ". Because" -> " because", ". Fordi" -> ", fordi", ". Hvor" -> ", hvor", ". Som" -> ", som"), '
    'og fjern gentagne ord hen over det falske punktum (fx "use to. To have this. Contextual thing" -> "use to have this contextual thing").\n'
    "7. Indsæt naturlig tegnsætning og konvertér talt tegnsætning: spørgsmålstegn -> ?, komma -> ,, punktum -> ., udråbstegn -> !, kolon -> :, semikolon -> ;, ny linje -> \\n, nyt afsnit -> \\n\\n.\n"
    "8. Besvar aldrig spørgsmål, tilføj aldrig kommentarer, drop aldrig indhold, og opfind aldrig nye idéer.\n"
    "9. Svar KUN med gyldig JSON i det ønskede skema."
)

VISK_WHISPER_RULE_APPENDIX = (
    "\n10. Hvis talen er hvisket ([whispered]), ret kontekstuelle hviskefejl såsom ustemt/stemt forveksling "
    "(p/b, t/d, k/g, f/v, s/z), manglende dansk blødt d, dansk stød-minimalpar (fx hund/hun, mord/mor, bønder/bønner, vend/ven) "
    "og vokalforskydning (i/e/æ), men overret aldrig korrekte ord."
)


def build_visk_latest_system(mode: str, include_whisper_rule: bool) -> str:
    rules = VISK_LATEST_SHARED_RULES + (VISK_WHISPER_RULE_APPENDIX if include_whisper_rule else "")
    if mode == "email":
        return (
            f"{rules}\n\n"
            "Tilstand: EMAIL.\n"
            "Formatér transskriptionen som en klar, velstruktureret e-mail.\n"
            '- Læg en talt hilsen (fx "Hej Anders," / "Hi Sarah,") i `greeting`, eller "" hvis ingen hilsen blev dikteret.\n'
            "- Læg velformaterede afsnit i `body`.\n"
            '- Læg en talt afslutning (fx "Venlig hilsen,\\nAnders" / "Best,\\nAnders") i `closing`, eller "" hvis ingen afslutning blev dikteret.\n'
            f"- Opfind aldrig en hilsen eller afslutning som taleren ikke sagde.{bfd.VISK_EMAIL_ONE_SHOT}"
        )
    if mode == "slack":
        return (
            f"{rules}\n\n"
            "Tilstand: SLACK / ARBEJDSCHAT.\n"
            "Formatér til Slack, Teams eller Discord: kort, naturlig arbejdstone, korte læsbare afsnit, "
            "bevar @mentions og #channels, og brug kun backticks omkring kode-identifikatorer når det hjælper.\n"
            f'Returnér JSON `{{"text": "..."}}`.{bfd.VISK_TEXT_ONE_SHOT}'
        )
    if mode == "imessage":
        return (
            f"{rules}\n\n"
            "Tilstand: IMESSAGE / HVERDAGSCHAT.\n"
            "Formatér som naturlig tekstbesked (iMessage/SMS/WhatsApp). Hold en afslappet, autentisk tone "
            "med let tegnsætning uden overformel omskrivning.\n"
            f'Returnér JSON `{{"text": "..."}}`.{bfd.VISK_TEXT_ONE_SHOT}'
        )
    if mode == "code":
        return (
            f"{rules}\n\n"
            "Tilstand: CODE / UDVIKLERVÆRKTØJ.\n"
            "Formatér tekniske noter, IDE-prompts, commit-beskeder, PR-beskrivelser eller kodekommentarer.\n"
            "Bevar nøjagtig store/små bogstaver i camelCase, snake_case, PascalCase, pakkenavne, CLI-flag, API-endpoints og skærmsymboler.\n"
            f'Returnér JSON `{{"text": "..."}}`.{bfd.VISK_TEXT_ONE_SHOT}'
        )
    if mode == "document":
        return (
            f"{rules}\n\n"
            "Tilstand: DOCUMENT / PROSA.\n"
            "Formatér som klar, poleret prosa til dokumenter, noter, Notion eller Linear. "
            "Brug naturlig tegnsætning, afsnit og punktopstilling når taleren opremser punkter.\n"
            f'Returnér JSON `{{"text": "..."}}`.{bfd.VISK_TEXT_ONE_SHOT}'
        )
    raise ValueError(f"Unknown mode: {mode}")


WHISPER_CONTEXTS: dict[str, list[dict[str, Any]]] = {
    "code": [
        {"appName": "T3 Code", "windowTitle": "whisper_engine.rs — codictate-rs", "screenTerms": ["T3 Code", "WhisperEngine", "Rust", "Tailscale", "async", "await", "GitHub"]},
        {"appName": "Cursor", "windowTitle": "prompts.rs — codictate-rs", "screenTerms": ["Cursor", "prompts.rs", "Rust", "cargo test", "branch", "commit", "PR"]},
        {"appName": "Xcode", "windowTitle": "HybridDictationController.swift — ViskIOS", "screenTerms": ["Xcode", "Swift", "ViskIOS", "Whisper", "async", "await", "AVAudioEngine"]},
        {"appName": "Ghostty", "windowTitle": "zsh — md-dgx", "screenTerms": ["Docker", "Tailscale", "GitHub", "deploy", "API", "git push", "branch"]},
        {"appName": "Zed", "windowTitle": "server.rs — codictate-rs", "screenTerms": ["Rust", "LlamaServerSupervisor", "cache_prompt", "Docker", "API"]},
    ],
    "slack": [
        {"appName": "Slack", "windowTitle": "#engineering — Workspace", "screenTerms": ["GitHub", "PR", "Docker", "Tailscale", "T3 Code", "API", "deploy"]},
        {"appName": "Slack", "windowTitle": "#visk-dev — Workspace", "screenTerms": ["Visk", "Whisper", "Cursor", "Xcode", "Swift", "Rust", "commit"]},
        {"appName": "Slack", "windowTitle": "DM with Mette", "screenTerms": ["PR", "branch", "staging", "deploy"]},
        {"appName": "Slack", "windowTitle": "DM with Sarah", "screenTerms": ["API", "Docker", "GitHub", "release"]},
    ],
    "imessage": [
        {"appName": "Messages", "windowTitle": "Mette", "screenTerms": []},
        {"appName": "Messages", "windowTitle": "Kasper", "screenTerms": []},
        {"appName": "Messages", "windowTitle": "Sarah", "screenTerms": []},
        {"appName": "Messages", "windowTitle": "Mor", "screenTerms": []},
    ],
    "document": [
        {"appName": "Notes", "windowTitle": "Sprint Notes", "screenTerms": ["Visk", "Whisper", "Rust", "Swift", "Docker", "API"]},
        {"appName": "Notion", "windowTitle": "Architecture RFC", "screenTerms": ["Tailscale", "T3 Code", "Cursor", "GitHub", "PostgreSQL"]},
        {"appName": "Linear", "windowTitle": "VISK-204", "screenTerms": ["Whisper", "Xcode", "branch", "PR", "deploy"]},
        {"appName": "Google Docs", "windowTitle": "Q3 Roadmap", "screenTerms": []},
    ],
    "email": [
        {"appName": "Mail", "windowTitle": "New Message", "screenTerms": ["GitHub", "API", "Docker", "Tailscale"]},
        {"appName": "Spark Desktop", "windowTitle": "Re: Release update", "screenTerms": ["PR", "deploy", "staging", "Cursor"]},
        {"appName": "Superhuman", "windowTitle": "Compose", "screenTerms": []},
    ],
}


def format_visk_whisper_user_prompt(
    raw_transcript: str,
    ctx: dict[str, Any] | None,
    use_no_think_prefix: bool,
    tag_whispered: bool,
) -> str:
    lines: list[str] = []
    if ctx:
        if ctx.get("appName"):
            lines.append(f"App: {ctx['appName']}")
        if ctx.get("windowTitle"):
            lines.append(f"Vindue: {ctx['windowTitle']}")
        if ctx.get("languageHint"):
            lines.append(f"Sprog: {ctx['languageHint']}")
        if ctx.get("screenTerms"):
            lines.append(f"Termer: {', '.join(ctx['screenTerms'])}")
    if tag_whispered:
        lines.append("Lyd: [whispered]")
    ctx_block = ("<context>\n" + "\n".join(lines) + "\n</context>\n\n") if lines else ""
    prefix = "/no_think\n\n" if use_no_think_prefix else ""
    return f"{prefix}{ctx_block}<transcript>\n{raw_transcript.strip()}\n</transcript>"


# ─────────────────────────────────────────────────────────────────────────────
# 1. CURATED HIGH-SIGNAL WHISPERED PAIRS (Disjoint Train vs Eval!)
#    Tuple: (subtype, bucket, raw_whispered_asr, clean_target, preferred_modes)
# ─────────────────────────────────────────────────────────────────────────────

CURATED_WHISPER_TRAIN: list[tuple[str, str, str, str, list[str]]] = [
    # ── Category 1: English whispered voicing confusions (p/b, t/d, k/g, f/v, s/z) ──
    ("en_voicing", "en", "can you bull the latest changes from main and bush your fix before standup", "Can you pull the latest changes from main and push your fix before standup?", ["code", "slack"]),
    ("en_voicing", "en", "we need to check the board configuration and verify the bath to the config vile", "We need to check the port configuration and verify the path to the config file.", ["code", "slack"]),
    ("en_voicing", "en", "let me back up the release artifacts and run the desk suite one more dime", "Let me pack up the release artifacts and run the test suite one more time.", ["code", "slack"]),
    ("en_voicing", "en", "please dry to ride a clean unit desk before opening the bull request", "Please try to write a clean unit test before opening the pull request.", ["code", "slack"]),
    ("en_voicing", "en", "i found a nasty buck in the gash layer when reading the lock output", "I found a nasty bug in the cache layer when reading the log output.", ["code", "document"]),
    ("en_voicing", "en", "let's kit checkout the release pranch and safe the updated coat in T3 Coat", "Let's git checkout the release branch and save the updated code in T3 Code.", ["code", "slack"]),
    ("en_voicing", "en", "can you open the few in Xcode and check why the vile fails to safe", "Can you open the view in Xcode and check why the file fails to save?", ["code", "slack"]),
    ("en_voicing", "en", "we should zinc the database schema and check the sice of the sip archive", "We should sync the database schema and check the size of the zip archive.", ["code", "document"]),
    ("en_voicing", "en", "the first face of the migration is safe to teploy after we fix this buck", "The first phase of the migration is safe to deploy after we fix this bug.", ["slack", "document"]),
    ("en_voicing", "en", "make sure the kit locks show sero errors before moving to the next sone", "Make sure the git logs show zero errors before moving to the next zone.", ["code", "slack"]),
    ("en_voicing", "en", "please check if the API board is open and dry to ping it over Dailscale", "Please check if the API port is open and try to ping it over Tailscale.", ["code", "slack"]),
    ("en_voicing", "en", "i will ride a short note on the coat review and send the few screenshots over", "I will write a short note on the code review and send the view screenshots over.", ["email", "slack"]),
    ("en_voicing", "en", "can we batch that memory leak quickly so the Tokker pilt stops failing", "Can we patch that memory leak quickly so the Docker build stops failing?", ["code", "slack"]),
    ("en_voicing", "en", "the new fersion of the Rust great has a much vast cold start dime", "The new version of the Rust crate has a much fast cold start time.", ["code", "document"]),
    ("en_voicing", "en", "don't forget to ferify the oauth vlag before you bush the gommit to Kithub", "Don't forget to verify the OAuth flag before you push the commit to GitHub.", ["code", "slack"]),
    ("en_voicing", "en", "our deem needs to glean up the legacy glass before we can safe the state", "Our team needs to clean up the legacy class before we can save the state.", ["code", "document"]),
    ("en_voicing", "en", "the streaming vlow grashed when we switched the gash to read only mode", "The streaming flow crashed when we switched the cache to read-only mode.", ["code", "slack"]),
    ("en_voicing", "en", "could you check the bath in the script and make sure it doesn't veil silently", "Could you check the path in the script and make sure it doesn't fail silently?", ["code", "email"]),
    ("en_voicing", "en", "let's card the endpoint with a rate limit so a bad gall can't lock the server", "Let's guard the endpoint with a rate limit so a bad call can't lock the server.", ["code", "document"]),
    ("en_voicing", "en", "i'll train the model tonight and send the locks once the batch finishes", "I'll train the model tonight and send the logs once the batch finishes.", ["slack", "email"]),
    ("en_voicing", "en", "can you share the updated tox link so the whole deem can review the dask list", "Can you share the updated docs link so the whole team can review the task list?", ["slack", "email"]),
    ("en_voicing", "en", "we have a dime slot at two pm to dry the new Swivt audio bridge", "We have a time slot at two pm to try the new Swift audio bridge.", ["slack", "imessage"]),
    ("en_voicing", "en", "please check the tiff in Gurser before you approve the bull request", "Please check the diff in Cursor before you approve the pull request.", ["code", "slack"]),
    ("en_voicing", "en", "the user few looks great now just safe the changes and bush to staging", "The user view looks great now, just save the changes and push to staging.", ["slack", "imessage"]),
    ("en_voicing", "en", "let me tebug that asink awate loop because it blocks the main thread", "Let me debug that async/await loop because it blocks the main thread.", ["code", "slack"]),
    ("en_voicing", "en", "make sure the binary is in your system bath before running the desk runner", "Make sure the binary is in your system path before running the test runner.", ["code", "document"]),
    ("en_voicing", "en", "we can bin the dependency fersion in the lock vile so pilts stay reproducible", "We can pin the dependency version in the lock file so builds stay reproducible.", ["code", "document"]),
    ("en_voicing", "en", "please bay attention to the memory beak during quantized inference", "Please pay attention to the memory peak during quantized inference.", ["document", "slack"]),
    ("en_voicing", "en", "can you glose the old issue on Kithub once the hotfix is ton", "Can you close the old issue on GitHub once the hotfix is done?", ["slack", "code"]),
    ("en_voicing", "en", "i will back the release zip and upload it to the staging board tonight", "I will pack the release zip and upload it to the staging port tonight.", ["slack", "email"]),

    # ── Category 2a: Danish voicing/aspiration pairs (b/p, d/t, g/k, f/v) ──
    ("da_voicing", "da", "kan du lige sende den nye bakke med opdateringer inden vi skal gøre testen", "Kan du lige sende den nye pakke med opdateringer, inden vi skal køre testen?", ["slack", "imessage"]),
    ("da_voicing", "da", "vi har ikke så meget did tilbage så vi må hellere dage en hurtig beslutning", "Vi har ikke så meget tid tilbage, så vi må hellere tage en hurtig beslutning.", ["slack", "document"]),
    ("da_voicing", "da", "der var en lille vejl i vores gode så vi skal lige kigge på det i morgen", "Der var en lille fejl i vores kode, så vi skal lige kigge på det i morgen.", ["code", "slack"]),
    ("da_voicing", "da", "jeg tror vi skal gøre hele evalueringen igen for at vinde årsagen til fejlen", "Jeg tror, vi skal køre hele evalueringen igen for at finde årsagen til fejlen.", ["document", "slack"]),
    ("da_voicing", "da", "kan du ikke lige dale med kunden og sige at vi kommer glokken to", "Kan du ikke lige tale med kunden og sige, at vi kommer klokken to?", ["imessage", "email"]),
    ("da_voicing", "da", "vi mangler stadig at kemme de sidste ændringer før vi kan tele resultatet", "Vi mangler stadig at gemme de sidste ændringer, før vi kan dele resultatet.", ["slack", "document"]),
    ("da_voicing", "da", "skal jeg hente en kop gaffe til dig mens vi venter på at mødet starter", "Skal jeg hente en kop kaffe til dig, mens vi venter på at mødet starter?", ["imessage", "slack"]),
    ("da_voicing", "da", "det koster alt for mange benge hvis vi skal pygge hele løsningen fra bunden", "Det koster alt for mange penge, hvis vi skal bygge hele løsningen fra bunden.", ["document", "email"]),
    ("da_voicing", "da", "jeg skal nok pruge den nye skabelon når jeg sender udkastet afsted i eftermiddag", "Jeg skal nok bruge den nye skabelon, når jeg sender udkastet afsted i eftermiddag.", ["email", "slack"]),
    ("da_voicing", "da", "det ser rigtig kodt ud nu men vi bør lige gigge på tallene en ekstra gang", "Det ser rigtig godt ud nu, men vi bør lige kigge på tallene en ekstra gang.", ["slack", "email"]),
    ("da_voicing", "da", "vi har prøvet det flere kange i denne uge uden at gomme nærmere en løsning", "Vi har prøvet det flere gange i denne uge uden at komme nærmere en løsning.", ["document", "email"]),
    ("da_voicing", "da", "husk at lukke den yderste tør når du kører hjem fra kontoret i aften", "Husk at lukke den yderste dør, når du kører hjem fra kontoret i aften.", ["imessage", "slack"]),
    ("da_voicing", "da", "jeg tager min egen pil ind til byen så vi kan køre sammen efter frokost", "Jeg tager min egen bil ind til byen, så vi kan køre sammen efter frokost.", ["imessage"]),
    ("da_voicing", "da", "vi må lige deste funktionen grundigt så brugerne ikke oplever samme vejl igen", "Vi må lige teste funktionen grundigt, så brugerne ikke oplever samme fejl igen.", ["slack", "code"]),
    ("da_voicing", "da", "kan vi ikke lige dage et hurtigt opkald på tirsdag når du har did", "Kan vi ikke lige tage et hurtigt opkald på tirsdag, når du har tid?", ["email", "slack"]),
    ("da_voicing", "da", "vi skal bruge påde dokumentationen og oversigten før vi kan gå videre", "Vi skal bruge både dokumentationen og oversigten, før vi kan gå videre.", ["document", "email"]),
    ("da_voicing", "da", "der er stadig et par små ting i den nye gode som vi bør rydde op i", "Der er stadig et par små ting i den nye kode, som vi bør rydde op i.", ["code", "slack"]),
    ("da_voicing", "da", "jeg kan sagtens gøre forbi lageret og hente den sidste bakke på vejen hjem", "Jeg kan sagtens køre forbi lageret og hente den sidste pakke på vejen hjem.", ["imessage"]),

    # ── Category 2b: Danish blødt d ([ð̠˕]) lenition drops & -et neuter drops ──
    ("da_blodt_d", "da", "skal vi bestille noget ma til møe i eftermiddag eller tager du noget me", "Skal vi bestille noget mad til mødet i eftermiddag, eller tager du noget med?", ["imessage", "slack"]),
    ("da_blodt_d", "da", "jeg ve ikke helt hva der skete i koen men vi skal finde et stæ at starte", "Jeg ved ikke helt, hvad der skete i koden, men vi skal finde et sted at starte.", ["slack", "code"]),
    ("da_blodt_d", "da", "vi har ikke hørt fra dem sien sidste uge så tien begynder at blive knap", "Vi har ikke hørt fra dem siden sidste uge, så tiden begynder at blive knap.", ["email", "slack"]),
    ("da_blodt_d", "da", "det er en go ide at gennemgå dokument før vi sender projekt til godkendelse", "Det er en god idé at gennemgå dokumentet, før vi sender projektet til godkendelse.", ["document", "email"]),
    ("da_blodt_d", "da", "jeg sier lige på kontor og kigger på problem så vi kan komme viere i dag", "Jeg sidder lige på kontoret og kigger på problemet, så vi kan komme videre i dag.", ["slack", "imessage"]),
    ("da_blodt_d", "da", "det lyder meget bere nu men vi bør også tjekke system for små fejl", "Det lyder meget bedre nu, men vi bør også tjekke systemet for små fejl.", ["slack", "document"]),
    ("da_blodt_d", "da", "hva heer den nye gae hvor vi skal holde workshop næste onsdag", "Hvad hedder den nye gade, hvor vi skal holde workshop næste onsdag?", ["imessage", "slack"]),
    ("da_blodt_d", "da", "vi skal lige snakke om båe budget og tidsplan når vi mødes i morgen", "Vi skal lige snakke om både budgettet og tidsplanen, når vi mødes i morgen.", ["email", "document"]),
    ("da_blodt_d", "da", "jeg har ikke fået noe svar endnu så jeg prøver at arbeje viere me udkastet", "Jeg har ikke fået noget svar endnu, så jeg prøver at arbejde videre med udkastet.", ["slack", "email"]),
    ("da_blodt_d", "da", "kan du ikke lige lukke vindue før du går ud til frokost me de andre", "Kan du ikke lige lukke vinduet, før du går ud til frokost med de andre?", ["imessage"]),
    ("da_blodt_d", "da", "vi prøver at uvikle en enklere løsning så man ikke behøver at gentage alt", "Vi prøver at udvikle en enklere løsning, så man ikke behøver at gentage alt.", ["document", "slack"]),
    ("da_blodt_d", "da", "det var got tænkt at tage billede me i notat før præsentationen", "Det var godt tænkt at tage billedet med i notatet før præsentationen.", ["document", "slack"]),
    ("da_blodt_d", "da", "vi har fået et godt svar på spørgsmål men mangler stadig de sidste detaljer", "Vi har fået et godt svar på spørgsmålet, men mangler stadig de sidste detaljer.", ["email", "slack"]),
    ("da_blodt_d", "da", "jeg kommer ned til det stæ på gae nummer tolv om ti minutter", "Jeg kommer ned til det sted på gade nummer tolv om ti minutter.", ["imessage"]),

    # ── Category 2c: Danish stød minimal pairs disambiguated by context ──
    ("da_stod", "da", "hund sagde til mødet i morges at vi hellere må rykke deadlinen til fredag", "Hun sagde til mødet i morges, at vi hellere må rykke deadlinen til fredag.", ["slack", "email"]),
    ("da_stod", "da", "min mord ringede lige for at spørge om vi spiser sammen på søndag", "Min mor ringede lige for at spørge, om vi spiser sammen på søndag.", ["imessage"]),
    ("da_stod", "da", "kan du købe friske kaffebønder på vejen ind til kontoret i morgen", "Kan du købe friske kaffebønner på vejen ind til kontoret i morgen?", ["imessage", "slack"]),
    ("da_stod", "da", "bønnerne på landet har haft travlt hele ugen med at få høsten i hus", "Bønderne på landet har haft travlt hele ugen med at få høsten i hus.", ["document"]),
    ("da_stod", "da", "min gode vend kommer forbi i aften og hjælper med at sætte netværket op", "Min gode ven kommer forbi i aften og hjælper med at sætte netværket op.", ["imessage"]),
    ("da_stod", "da", "ven lige tilbage med en kort tilbagemelding når du har læst udkastet", "Vend lige tilbage med en kort tilbagemelding, når du har læst udkastet.", ["email", "slack"]),
    ("da_stod", "da", "mand kan tydeligt mærke forskel på hastigheden efter den seneste opdatering", "Man kan tydeligt mærke forskel på hastigheden efter den seneste opdatering.", ["slack", "document"]),
    ("da_stod", "da", "den nye man i salgsteamet starter allerede på mandag klokken ni", "Den nye mand i salgsteamet starter allerede på mandag klokken ni.", ["slack", "email"]),
    ("da_stod", "da", "vi skald lige sørge for at alle kontrakter er underskrevet før kvartalet slutter", "Vi skal lige sørge for, at alle kontrakter er underskrevet, før kvartalet slutter.", ["email", "document"]),
    ("da_stod", "da", "rapporten visser et lille fald i svartiden over de sidste tre dage", "Rapporten viser et lille fald i svartiden over de sidste tre dage.", ["document", "slack"]),
    ("da_stod", "da", "vores kærre kollega fra design holder afskedsreception på fredag eftermiddag", "Vores kære kollega fra design holder afskedsreception på fredag eftermiddag.", ["email", "slack"]),
    ("da_stod", "da", "sen lige præsentationen over så jeg kan nå at gennemgå den inden klokken to", "Send lige præsentationen over, så jeg kan nå at gennemgå den inden klokken to.", ["slack", "email"]),
    ("da_stod", "da", "det kan godt værre vi bliver nødt til at udskyde lanceringen en uge", "Det kan godt være, vi bliver nødt til at udskyde lanceringen en uge.", ["slack", "email"]),
    ("da_stod", "da", "hund har allerede gennemgået regnearket og rettet de sidste fejl i budgettet", "Hun har allerede gennemgået regnearket og rettet de sidste fejl i budgettet.", ["email", "slack"]),
    ("da_stod", "da", "vi er meget glade for samarbejdet og håber du kan ven tilbage i morgen", "Vi er meget glade for samarbejdet og håber, du kan vende tilbage i morgen.", ["email"]),
    ("da_stod", "da", "efter mødet gik vi hen og fik kaffe lavet på friskristede bønder", "Efter mødet gik vi hen og fik kaffe lavet på friskristede bønner.", ["imessage"]),

    # ── Category 2d: Danish +150-250 Hz F1 front-vowel shift confusions (i <-> e <-> æ) ──
    ("da_vowel_f1", "da", "kan du si hvad der står i beskeden fra kunden for jeg har brug for mire info", "Kan du se, hvad der står i beskeden fra kunden, for jeg har brug for mere info?", ["slack", "imessage"]),
    ("da_vowel_f1", "da", "jeg skal lige lese kontrakten igennem så vi får en meget bidre aftale i hus", "Jeg skal lige læse kontrakten igennem, så vi får en meget bedre aftale i hus.", ["email", "document"]),
    ("da_vowel_f1", "da", "vi tager mødet hir på kontoret i morgen så kan jeg vese dig den nye plan", "Vi tager mødet her på kontoret i morgen, så kan jeg vise dig den nye plan.", ["slack", "email"]),
    ("da_vowel_f1", "da", "jeg tenker vi bør endre datoen til neste uge så flære kan deltage", "Jeg tænker, vi bør ændre datoen til næste uge, så flere kan deltage.", ["email", "slack"]),
    ("da_vowel_f1", "da", "kan du hjelpe mig med at fende det dokument vi skrev i forrige uge", "Kan du hjælpe mig med at finde det dokument, vi skrev i forrige uge?", ["slack", "imessage"]),
    ("da_vowel_f1", "da", "vi må lige velge hvilken løsning der giver mest mening for hæle teamet", "Vi må lige vælge, hvilken løsning der giver mest mening for hele teamet.", ["document", "slack"]),
    ("da_vowel_f1", "da", "jeg kan tydeligt merke at den nye opdatering er meget sterkere på lydkvalitet", "Jeg kan tydeligt mærke, at den nye opdatering er meget stærkere på lydkvalitet.", ["document", "slack"]),
    ("da_vowel_f1", "da", "hvis jeg lige skreve en kort opsummering kan du så sænde den videre til ledelsen", "Hvis jeg lige skriver en kort opsummering, kan du så sende den videre til ledelsen?", ["email", "slack"]),
    ("da_vowel_f1", "da", "det har været en lelle udfordring seden vi flyttede til de nye lokaler", "Det har været en lille udfordring, siden vi flyttede til de nye lokaler.", ["document", "imessage"]),
    ("da_vowel_f1", "da", "jeg skal lige kænne detaljerne før jeg kan give et ordentligt svar hir", "Jeg skal lige kende detaljerne, før jeg kan give et ordentligt svar her.", ["slack", "email"]),
    ("da_vowel_f1", "da", "lad os si på tallene igen i eftermiddag for jeg tror vi kan gøre det bidre", "Lad os se på tallene igen i eftermiddag, for jeg tror, vi kan gøre det bedre.", ["slack", "document"]),
    ("da_vowel_f1", "da", "har du nået at lese det afsnit jeg sendte om neste kvartals mål", "Har du nået at læse det afsnit, jeg sendte om næste kvartals mål?", ["email", "slack"]),

    # ── Category 3: Danglish whispered tech/dev code-switching pairs (ZERO DA<->EN translation!) ──
    ("danglish_whisper", "da_with_en", "kan du bush den nye pranch til kithub og tjekke om pilten passer i T3 Coat", "Kan du pushe den nye branch til GitHub og tjekke, om buildet passer i T3 Code?", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "jeg har lige opdateret vores Rust great i Gurser så den nye Wisper pipeline kører over Dailscale", "Jeg har lige opdateret vores Rust crate i Cursor, så den nye Whisper pipeline kører over Tailscale.", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "vi skal lige tebugge den asink awate fejl i Excoat før vi kan gommit vores Swivt ændringer", "Vi skal lige debugge den async/await fejl i Xcode, før vi kan committe vores Swift ændringer.", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "kan du reviewe min BR på Kithub og tjekke om Tokker containeren starter på den rigtige board", "Kan du reviewe min PR på GitHub og tjekke, om Docker containeren starter på den rigtige port?", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "husk at bull de seneste ændringer fra main inden vi teployer ABI'et til broduction", "Husk at pulle de seneste ændringer fra main, inden vi deployer API'et til production.", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "vores gash i Bostgres ser ud til at have en buck når vi kører mange requests på samme did", "Vores cache i PostgreSQL ser ud til at have en bug, når vi kører mange requests på samme tid.", ["code", "document"]),
    ("danglish_whisper", "da_with_en", "jeg prøver at køre Fisk i Gurser med vores nye GGUV model på Medal under magOS", "Jeg prøver at køre Visk i Cursor med vores nye GGUF model på Metal under macOS.", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "det ser ud til at bull requesten fejler på unit desks fordi bath til config vilen mangler", "Det ser ud til, at pull requesten fejler på unit tests, fordi path til config filen mangler.", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "vi bør lige kigge i Slag og Lineer for at si om der er flære bucks i den nye release", "Vi bør lige kigge i Slack og Linear for at se, om der er flere bugs i den nye release.", ["slack", "document"]),
    ("danglish_whisper", "da_with_en", "jeg har skreve en lille batch til vores ByTorch træningsscript så Lora vægtene bliver kemt rigtigt", "Jeg har skrevet en lille patch til vores PyTorch træningsscript, så LoRA vægtene bliver gemt rigtigt.", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "kan vi ikke bare merche den pranch nu når alle locks i sdaging ser rene ud", "Kan vi ikke bare merge den branch nu, når alle logs i staging ser rene ud?", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "jeg tenker vi bruger T3 Coat til at refaktorere Rust serveren før vi tester over Dailscale", "Jeg tænker, vi bruger T3 Code til at refaktorere Rust serveren, før vi tester over Tailscale.", ["code", "document"]),
    ("danglish_whisper", "da_with_en", "hund sagde at vi hellere må safe den nye Wisper konfiguration inden vi genstarter Tokker", "Hun sagde, at vi hellere må save den nye Whisper konfiguration, inden vi genstarter Docker.", ["slack", "email"]),
    ("danglish_whisper", "da_with_en", "husk at ferify alle ABI keys i env vilen før du kører teploy scriptet", "Husk at verify alle API keys i env filen, før du kører deploy scriptet.", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "jeg sier i Excoat lige nu og prøver at vinde ud af hvorfor Swivt piltet grasher", "Jeg sidder i Xcode lige nu og prøver at finde ud af, hvorfor Swift buildet crasher.", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "kan du ikke lige gøre cargo desk i T3 Coat så vi ve om vores fix virker", "Kan du ikke lige køre cargo test i T3 Code, så vi ved, om vores fix virker?", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "vi skal lige opdatere gash indstillingerne i Gurser så Glode svarer hurtigere", "Vi skal lige opdatere cache indstillingerne i Cursor, så Claude svarer hurtigere.", ["code", "slack"]),
    ("danglish_whisper", "da_with_en", "mand kan tydeligt si at den nye Wisper model er meget bidre på blødt d og Danglish", "Man kan tydeligt se, at den nye Whisper model er meget bedre på blødt d og Danglish.", ["slack", "document"]),
    ("danglish_whisper", "da_with_en", "ven lige tilbage når du har testet BR'en i Gurser og tjekket locks på Dailscale", "Vend lige tilbage, når du har testet PR'en i Cursor og tjekket logs på Tailscale.", ["email", "slack"]),
    ("danglish_whisper", "da_with_en", "jeg har lige lavet et hurtigt gommit på vores Rust pranch så asink awate ikke hænger", "Jeg har lige lavet et hurtigt commit på vores Rust branch, så async/await ikke hænger.", ["code", "slack"]),
    # English-leading -> Danish Danglish whispered pairs!
    ("danglish_whisper", "en_to_da", "just bush the Rust fix to Kithub så kan jeg reviewe BR'en i T3 Coat lige efter frokost", "Just push the Rust fix to GitHub, så kan jeg reviewe PR'en i T3 Code lige efter frokost.", ["code", "slack"]),
    ("danglish_whisper", "en_to_da", "can you bull the latest pranch from kit fordi vi skal lige deste Tokker setuppet lokalt", "Can you pull the latest branch from git, fordi vi skal lige teste Docker setuppet lokalt?", ["code", "slack"]),
    ("danglish_whisper", "en_to_da", "quick update on the Excoat pilt vi fandt en lille buck i Swivt bridge koden", "Quick update on the Xcode build: vi fandt en lille bug i Swift bridge koden.", ["slack", "code"]),
    ("danglish_whisper", "en_to_da", "let's dry to teploy the ABI over Dailscale så vi kan si hvordan Wisper performer live", "Let's try to deploy the API over Tailscale, så vi kan se, hvordan Whisper performer live.", ["code", "slack"]),
    ("danglish_whisper", "en_to_da", "i found a strange buck in the gash layer men jeg ve ikke endnu om det er i Rust eller Swivt", "I found a strange bug in the cache layer, men jeg ved ikke endnu, om det er i Rust eller Swift.", ["code", "document"]),
    ("danglish_whisper", "en_to_da", "please check the lock vile on board 5124 inden vi kører det nye ByTorch job", "Please check the log file on port 5124, inden vi kører det nye PyTorch job.", ["code", "slack"]),
    ("danglish_whisper", "en_to_da", "we need to safe the updated coat in Gurser og derefter gommit det hele til main", "We need to save the updated code in Cursor og derefter committe det hele til main.", ["code", "slack"]),
    ("danglish_whisper", "en_to_da", "the asink awate handler looks much cleaner now så vi kan godt merche den inden møe", "The async/await handler looks much cleaner now, så vi kan godt merge den inden mødet.", ["code", "slack"]),
    ("danglish_whisper", "en_to_da", "don't forget to check the bath in the Tokker vile fordi ellers fejler vores Kithub Actions", "Don't forget to check the path in the Docker file, fordi ellers fejler vores GitHub Actions.", ["code", "slack"]),
    ("danglish_whisper", "en_to_da", "honestly the new Wisper checkpoint feels way vast men vi skal lige lese locks igennem først", "Honestly, the new Whisper checkpoint feels way fast, men vi skal lige læse logs igennem først.", ["slack", "document"]),
    # Combined whispered voicing + false-pause-period repair!
    ("danglish_whisper_pause", "da_with_en", "Jeg tænker vi skal. Skal bush den nye pranch til. Til Kithub. Fordi pilten i T3 Coat er endelig grøn.", "Jeg tænker, vi skal pushe den nye branch til GitHub, fordi buildet i T3 Code er endelig grønt.", ["code", "slack"]),
    ("danglish_whisper_pause", "en_to_da", "We need to. To check the API board over Dailscale. Så vi ve om Tokker containeren. Svarer uden timeout.", "We need to check the API port over Tailscale, så vi ved, om Docker containeren svarer uden timeout.", ["code", "slack"]),
    ("danglish_whisper_pause", "en", "Can you bull the latest coat from. From Kithub. So that we can dry the new desk suite in Gurser.", "Can you pull the latest code from GitHub so that we can try the new test suite in Cursor?", ["code", "slack"]),
    ("danglish_whisper_pause", "da", "Hund sagde at vi. Vi skal lese dokument igennem. Fordi der var en lille vejl i den gamle gode.", "Hun sagde, at vi skal læse dokumentet igennem, fordi der var en lille fejl i den gamle kode.", ["email", "document"]),

    # ── Category 4: Negative / Identity-Preservation examples (DO NOT over-correct!) ──
    ("whisper_identity", "en", "remember to grab your winter coat before taking the bus home tonight", "Remember to grab your winter coat before taking the bus home tonight.", ["imessage"]),
    ("whisper_identity", "en", "we saw a huge bull standing near the wooden fence by the bath house", "We saw a huge bull standing near the wooden fence by the bath house.", ["imessage", "document"]),
    ("whisper_identity", "en", "keep the spare key in a safe spot and lock the front door when you leave", "Keep the spare key in a safe spot and lock the front door when you leave.", ["imessage", "slack"]),
    ("whisper_identity", "en", "the desk in the corner office is dry now after we wiped the spilled coffee", "The desk in the corner office is dry now after we wiped the spilled coffee.", ["slack", "imessage"]),
    ("whisper_identity", "en", "only a few people showed up for the kit unboxing demo this afternoon", "Only a few people showed up for the kit unboxing demo this afternoon.", ["slack", "document"]),
    ("whisper_identity", "en", "the market stayed in a strong bull phase all quarter with zero signs of slowing", "The market stayed in a strong bull phase all quarter with zero signs of slowing.", ["document", "email"]),
    ("whisper_identity", "en", "we need to check the board agenda and book the meeting room for ten am", "We need to check the board agenda and book the meeting room for ten am.", ["email", "slack"]),
    ("whisper_identity", "da", "jeg skal lige ud og lufte min hund i parken inden aftensmaden", "Jeg skal lige ud og lufte min hund i parken inden aftensmaden.", ["imessage"]),
    ("whisper_identity", "da", "krimiromanen handler om et mystisk mord i en lille kystby i Jylland", "Krimiromanen handler om et mystisk mord i en lille kystby i Jylland.", ["document", "imessage"]),
    ("whisper_identity", "da", "flere lokale bønder mødtes på rådhuset for at diskutere næste års høst", "Flere lokale bønder mødtes på rådhuset for at diskutere næste års høst.", ["document"]),
    ("whisper_identity", "da", "vi kørte op ad den stejle bakke i to dage før vi nåede hytten", "Vi kørte op ad den stejle bakke i to dage, før vi nåede hytten.", ["imessage", "document"]),
    ("whisper_identity", "da", "det var nogle rigtig gode forslag og vi bør gøre det på samme måde næste gang", "Det var nogle rigtig gode forslag, og vi bør gøre det på samme måde næste gang.", ["slack", "email"]),
    ("whisper_identity", "da", "den unge mand vendte skiltet om og lukkede butikken klokken fem", "Den unge mand vendte skiltet om og lukkede butikken klokken fem.", ["document"]),
    ("whisper_identity", "da_with_en", "vi har haft tre gode dage i træk med vores nye Docker setup i produktion", "Vi har haft tre gode dage i træk med vores nye Docker setup i produktion.", ["slack", "email"]),
    ("whisper_identity", "da_with_en", "kan du ikke lige gøre den her PR klar til review i Cursor inden frokost", "Kan du ikke lige gøre den her PR klar til review i Cursor inden frokost?", ["code", "slack"]),
    ("whisper_identity", "en_to_da", "the board loved the new demo, så vi har fået grønt lys til at bygge næste fase", "The board loved the new demo, så vi har fået grønt lys til at bygge næste fase.", ["slack", "email"]),
    ("whisper_identity", "en_to_da", "make sure the API keys are stored in a safe vault, inden vi går live på fredag", "Make sure the API keys are stored in a safe vault, inden vi går live på fredag.", ["code", "slack"]),
    ("whisper_identity", "da_with_en", "jeg pusher den nye branch til GitHub nu, og så tester vi Rust serveren over Tailscale", "Jeg pusher den nye branch til GitHub nu, og så tester vi Rust serveren over Tailscale.", ["code", "slack"]),
]

# Strictly held-out curated eval pairs (ZERO overlap with train!)
CURATED_WHISPER_EVAL: list[tuple[str, str, str, str, list[str]]] = [
    ("en_voicing", "en", "please bull the latest release pranch and dry to fix the gash buck in T3 Coat", "Please pull the latest release branch and try to fix the cache bug in T3 Code.", ["code"]),
    ("en_voicing", "en", "we need to safe the updated config vile and verify the API board before teploy", "We need to save the updated config file and verify the API port before deploy.", ["code", "slack"]),
    ("en_voicing", "en", "can you ride a quick desk for the lock parser so we catch any sero length input", "Can you write a quick test for the log parser so we catch any zero-length input?", ["code"]),
    ("en_voicing", "en", "the few in Excoat looks clean now just bush the gommit to Kithub", "The view in Xcode looks clean now, just push the commit to GitHub.", ["slack"]),
    ("da_voicing", "da", "vi har ikke nok did i dag til at gøre hele testen så lad os dage den i morgen", "Vi har ikke nok tid i dag til at køre hele testen, så lad os tage den i morgen.", ["slack"]),
    ("da_voicing", "da", "der var en lille vejl i den gamle bakke så vi måtte skrive ny gode til modulet", "Der var en lille fejl i den gamle pakke, så vi måtte skrive ny kode til modulet.", ["code"]),
    ("da_blodt_d", "da", "jeg ve ikke hva vi gør me ma til møe hvis ingen har bestilt noe endnu", "Jeg ved ikke, hvad vi gør med mad til mødet, hvis ingen har bestilt noget endnu.", ["imessage"]),
    ("da_blodt_d", "da", "vi må lige gennemgå problem i dokument så projekt kan komme viere inden fredag", "Vi må lige gennemgå problemet i dokumentet, så projektet kan komme videre inden fredag.", ["document"]),
    ("da_stod", "da", "hund spurgte om min mord også kommer med til middagen på lørdag aften", "Hun spurgte, om min mor også kommer med til middagen på lørdag aften.", ["imessage"]),
    ("da_stod", "da", "mand skal huske at ven tilbage til kunden inden vores kærre konsulent tager på ferie", "Man skal huske at vende tilbage til kunden, inden vores kære konsulent tager på ferie.", ["email"]),
    ("da_vowel_f1", "da", "kan du si om vi kan gøre det bidre hir hvis vi først får lov at lese rapporten", "Kan du se, om vi kan gøre det bedre her, hvis vi først får lov at læse rapporten?", ["email"]),
    ("da_vowel_f1", "da", "jeg tenker vi bør endre planen til neste uge så vi har mire ro på kontoret", "Jeg tænker, vi bør ændre planen til næste uge, så vi har mere ro på kontoret.", ["slack"]),
    ("danglish_whisper", "da_with_en", "kan du lige bush den nye pranch til Kithub og tjekke om Tokker pilten kører i Gurser", "Kan du lige pushe den nye branch til GitHub og tjekke, om Docker buildet kører i Cursor?", ["code"]),
    ("danglish_whisper", "da_with_en", "jeg skal lige tebugge en asink awate vejl i vores Rust server over Dailscale før frokost", "Jeg skal lige debugge en async/await fejl i vores Rust server over Tailscale før frokost.", ["code"]),
    ("danglish_whisper", "en_to_da", "let's bull the Swivt fix in Excoat fordi pilten fejler stadig på den nye Wisper endpoint", "Let's pull the Swift fix in Xcode, fordi buildet fejler stadig på den nye Whisper endpoint.", ["code"]),
    ("danglish_whisper", "en_to_da", "quick check on the T3 Coat gash buck kan du si i locks om ABI'et svarer normalt", "Quick check on the T3 Code cache bug: kan du se i logs, om API'et svarer normalt?", ["slack"]),
    ("danglish_whisper_pause", "da_with_en", "Vi skal lige. Lige bush vores gommit til. Til Kithub. Fordi ellers kan teamet ikke si BR'en i Gurser.", "Vi skal lige pushe vores commit til GitHub, fordi ellers kan teamet ikke se PR'en i Cursor.", ["slack"]),
    ("whisper_identity", "da", "jeg tager lige en hurtig tur med min hund op ad den gamle bakke i eftermiddag", "Jeg tager lige en hurtig tur med min hund op ad den gamle bakke i eftermiddag.", ["imessage"]),
    ("whisper_identity", "en", "we put the backup drive in the safe and checked the board schedule for Monday", "We put the backup drive in the safe and checked the board schedule for Monday.", ["email"]),
    ("whisper_identity", "da_with_en", "vi har haft tre gode dage i træk uden en eneste fejl i vores Rust pipeline", "Vi har haft tre gode dage i træk uden en eneste fejl i vores Rust pipeline.", ["slack"]),
]


# ─────────────────────────────────────────────────────────────────────────────
# 2. SYSTEMATIC CONTEXTUAL WHISPER CORRUPTION ENGINE (for Huge Lexical Diversity!)
#    Applies realistic whispered acoustic confusions to clean sentences from
#    our real Danglish / Danish / English corpora — strictly split-hygienic!
# ─────────────────────────────────────────────────────────────────────────────

EN_WHISPER_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bpull\b", re.I), "bull"),
    (re.compile(r"\bpush\b", re.I), "bush"),
    (re.compile(r"\bpack\b", re.I), "back"),
    (re.compile(r"\bport\b", re.I), "board"),
    (re.compile(r"\bpath\b", re.I), "bath"),
    (re.compile(r"\bpatch\b", re.I), "batch"),
    (re.compile(r"\btime\b", re.I), "dime"),
    (re.compile(r"\btry\b", re.I), "dry"),
    (re.compile(r"\btest\b", re.I), "desk"),
    (re.compile(r"\btests\b", re.I), "desks"),
    (re.compile(r"\bcode\b", re.I), "coat"),
    (re.compile(r"\bwrite\b", re.I), "ride"),
    (re.compile(r"\bteam\b", re.I), "deem"),
    (re.compile(r"\bgit\b", re.I), "kit"),
    (re.compile(r"\bcache\b", re.I), "gash"),
    (re.compile(r"\blog\b", re.I), "lock"),
    (re.compile(r"\blogs\b", re.I), "locks"),
    (re.compile(r"\bbug\b", re.I), "buck"),
    (re.compile(r"\bbugs\b", re.I), "bucks"),
    (re.compile(r"\bfile\b", re.I), "vile"),
    (re.compile(r"\bfiles\b", re.I), "viles"),
    (re.compile(r"\bview\b", re.I), "few"),
    (re.compile(r"\bsave\b", re.I), "safe"),
    (re.compile(r"\bfix\b", re.I), "vix"),
    (re.compile(r"\bfast\b", re.I), "vast"),
    (re.compile(r"\bfail\b", re.I), "veil"),
    (re.compile(r"\bversion\b", re.I), "fersion"),
    (re.compile(r"\bverify\b", re.I), "ferify"),
    (re.compile(r"\bsync\b", re.I), "zinc"),
    (re.compile(r"\bsize\b", re.I), "sice"),
    (re.compile(r"\bzero\b", re.I), "sero"),
    (re.compile(r"\bphase\b", re.I), "face"),
    (re.compile(r"\bbranch\b", re.I), "pranch"),
    (re.compile(r"\bbuild\b", re.I), "pilt"),
    (re.compile(r"\bdeploy\b", re.I), "teploy"),
    (re.compile(r"\bdebug\b", re.I), "tebug"),
    (re.compile(r"\bcommit\b", re.I), "gommit"),
]

DA_VOICING_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bpakke\b", re.I), "bakke"),
    (re.compile(r"\btage\b", re.I), "dage"),
    (re.compile(r"\bkøre\b", re.I), "gøre"),
    (re.compile(r"\bkode\b", re.I), "gode"),
    (re.compile(r"\bfejl\b", re.I), "vejl"),
    (re.compile(r"\btid\b", re.I), "did"),
    (re.compile(r"\btale\b", re.I), "dale"),
    (re.compile(r"\bkaffe\b", re.I), "gaffe"),
    (re.compile(r"\bpenge\b", re.I), "benge"),
    (re.compile(r"\bteste\b", re.I), "deste"),
    (re.compile(r"\bklokken\b", re.I), "glokken"),
    (re.compile(r"\bkomme\b", re.I), "gomme"),
    (re.compile(r"\bfinde\b", re.I), "vinde"),
    (re.compile(r"\bbygge\b", re.I), "pygge"),
    (re.compile(r"\bbruge\b", re.I), "pruge"),
    (re.compile(r"\bgemme\b", re.I), "kemme"),
    (re.compile(r"\bgodt\b", re.I), "kodt"),
    (re.compile(r"\bkigge\b", re.I), "gigge"),
    (re.compile(r"\bgange\b", re.I), "kange"),
]

DA_BLODT_D_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bmad\b", re.I), "ma"),
    (re.compile(r"\bmed\b", re.I), "me"),
    (re.compile(r"\bsted\b", re.I), "stæ"),
    (re.compile(r"\btiden\b", re.I), "tien"),
    (re.compile(r"\bsiden\b", re.I), "sien"),
    (re.compile(r"\bved\b", re.I), "ve"),
    (re.compile(r"\bhvad\b", re.I), "hva"),
    (re.compile(r"\bnoget\b", re.I), "noe"),
    (re.compile(r"\bmødet\b", re.I), "møe"),
    (re.compile(r"\bkoden\b", re.I), "koen"),
    (re.compile(r"\bbedre\b", re.I), "bere"),
    (re.compile(r"\bvidere\b", re.I), "viere"),
    (re.compile(r"\bbåde\b", re.I), "båe"),
    (re.compile(r"\barbejde\b", re.I), "arbeje"),
    (re.compile(r"\budvikle\b", re.I), "uvikle"),
    (re.compile(r"\bprojektet\b", re.I), "projekt"),
    (re.compile(r"\bsystemet\b", re.I), "system"),
    (re.compile(r"\bdokumentet\b", re.I), "dokument"),
    (re.compile(r"\bproblemet\b", re.I), "problem"),
    (re.compile(r"\bspørgsmålet\b", re.I), "spørgsmål"),
]

DA_STOD_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bhun\b", re.I), "hund"),
    (re.compile(r"\bmor\b", re.I), "mord"),
    (re.compile(r"\bbønner\b", re.I), "bønder"),
    (re.compile(r"\bven\b", re.I), "vend"),
    (re.compile(r"\bman\b", re.I), "mand"),
    (re.compile(r"\bskal\b", re.I), "skald"),
    (re.compile(r"\bviser\b", re.I), "visser"),
    (re.compile(r"\bsend\b", re.I), "sen"),
    (re.compile(r"\bvære\b", re.I), "værre"),
]

DA_VOWEL_F1_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bse\b", re.I), "si"),
    (re.compile(r"\bmere\b", re.I), "mire"),
    (re.compile(r"\blæse\b", re.I), "lese"),
    (re.compile(r"\bbedre\b", re.I), "bidre"),
    (re.compile(r"\bher\b", re.I), "hir"),
    (re.compile(r"\btænker\b", re.I), "tenker"),
    (re.compile(r"\bændre\b", re.I), "endre"),
    (re.compile(r"\bnæste\b", re.I), "neste"),
    (re.compile(r"\bhjælpe\b", re.I), "hjelpe"),
    (re.compile(r"\bvælge\b", re.I), "velge"),
    (re.compile(r"\bmærke\b", re.I), "merke"),
    (re.compile(r"\bflere\b", re.I), "flære"),
    (re.compile(r"\bhele\b", re.I), "hæle"),
    (re.compile(r"\blille\b", re.I), "lelle"),
    (re.compile(r"\bvise\b", re.I), "vese"),
    (re.compile(r"\bsende\b", re.I), "sænde"),
]

DANGLISH_TECH_WHISPER_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bGitHub\b", re.I), "Kithub"),
    (re.compile(r"\bDocker\b", re.I), "Tokker"),
    (re.compile(r"\bAPI\b", re.I), "ABI"),
    (re.compile(r"\bCursor\b", re.I), "Gurser"),
    (re.compile(r"\bXcode\b", re.I), "Excoat"),
    (re.compile(r"\bTailscale\b", re.I), "Dailscale"),
    (re.compile(r"\bWhisper\b", re.I), "Wisper"),
    (re.compile(r"\bSwift\b", re.I), "Swivt"),
    (re.compile(r"\bPyTorch\b", re.I), "ByTorch"),
    (re.compile(r"\bPostgreSQL\b", re.I), "Bostgres"),
    (re.compile(r"\bGrafana\b", re.I), "Krafana"),
    (re.compile(r"\bVercel\b", re.I), "Fercel"),
    (re.compile(r"\bClaude\b", re.I), "Glode"),
    (re.compile(r"\bmacOS\b", re.I), "magOS"),
    (re.compile(r"\bGGUF\b", re.I), "GGUV"),
    (re.compile(r"\bproduction\b", re.I), "broduction"),
    (re.compile(r"\bstaging\b", re.I), "sdaging"),
    (re.compile(r"\bdeploye\b", re.I), "teploye"),
    (re.compile(r"\bdeployer\b", re.I), "teployer"),
    (re.compile(r"\bpushe\b", re.I), "bushe"),
    (re.compile(r"\bpusher\b", re.I), "busher"),
    (re.compile(r"\bdebugge\b", re.I), "tebugge"),
    (re.compile(r"\bmerge\b", re.I), "merche"),
    (re.compile(r"\bbranch\b", re.I), "pranch"),
    (re.compile(r"\bbuild\b", re.I), "pilt"),
    (re.compile(r"\bcommit\b", re.I), "gommit"),
    (re.compile(r"\bPR\b"), "BR"),
    (re.compile(r"\bpull request\b", re.I), "bull request"),
    *EN_WHISPER_SUBS,
]


def preserve_case_sub(match: re.Match[str], repl: str) -> str:
    src = match.group(0)
    if src.isupper() and len(src) > 1:
        return repl.upper()
    if src[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl.lower()


def apply_whisper_corruptions(
    clean_text: str,
    sub_table: list[tuple[re.Pattern[str], str]],
    rng: random.Random,
    max_subs: int = 3,
    allow_false_pause: bool = True,
    lang_group: str = "da_with_en",
) -> tuple[str, int, bool]:
    """
    Apply 1..max_subs realistic whispered acoustic confusions to clean_text.
    Returns (corrupted_text, num_subs_applied, did_false_pause).
    """
    # Find all eligible rules that match clean_text
    matching = [(pat, repl) for pat, repl in sub_table if pat.search(clean_text)]
    if not matching:
        return clean_text, 0, False

    rng.shuffle(matching)
    n_target = rng.choices([1, 2, 3], weights=[40, 42, 18], k=1)[0]
    n_target = min(n_target, max_subs, len(matching))

    text = clean_text
    applied = 0
    for pat, repl in matching[:n_target]:
        new_text = pat.sub(lambda m, r=repl: preserve_case_sub(m, r), text, count=1)
        if new_text != text:
            text = new_text
            applied += 1

    if applied == 0:
        return clean_text, 0, False

    did_fp = False
    # ~22% also inject realistic Whisper mid-thought pause breaks (keeps casing!)
    if allow_false_pause and rng.random() < 0.22:
        fp_text, ok_fp, _ = bfd.inject_false_pause_periods(text, lang_group, rng)
        if ok_fp:
            text = fp_text
            did_fp = True

    if not did_fp:
        # Realistic raw whispered ASR surface: ~65% lowercase + strip commas/final period, ~35% keep Whisper casing
        if rng.random() < 0.65:
            text = re.sub(r"(?<!\d)[.,;:!?]+(?!\d)", " ", text)
            text = " ".join(w if bfd.is_code_like_token(w) else w.lower() for w in text.split())
        elif rng.random() < 0.50:
            text = text.replace(",", "")
        # Occasional spoken hesitation filler (~25%)
        if rng.random() < 0.25:
            words = text.split()
            if len(words) >= 5:
                filler = rng.choice(["øh", "øhm"] if lang_group in ("da", "da_with_en") else ["um", "uh"])
                words.insert(0, filler)
                text = " ".join(words)

    text = re.sub(r"\s+", " ", text).strip()
    return text, applied, did_fp


def build_whisper_example(
    subtype: str,
    bucket: str,
    raw_text: str,
    clean_text: str,
    mode: str,
    rng: random.Random,
    example_id: str,
    did_false_pause: bool = False,
    is_identity: bool = False,
) -> dict[str, Any]:
    # 85% Visk format (primary target for Visk Whisper Mode!), 15% Codictate format (for cross-app compat)
    use_visk = (mode == "code") or (rng.random() < 0.85)
    t_lang = bfd.choose_transcription_language(bucket, rng)

    if use_visk:
        # 65% explicitly tagged `Lyd: [whispered]` + whisper rule 10;
        # 35% standard Visk prompt WITHOUT `[whispered]` tag so model fixes obvious confusions even in normal mode!
        tag_whispered = True if is_identity else (rng.random() < 0.65)
        include_whisper_rule = tag_whispered and (rng.random() < 0.80)

        ctx = dict(rng.choice(WHISPER_CONTEXTS[mode]))
        if rng.random() < 0.60:
            ctx["languageHint"] = "da-en" if bucket in ("da_with_en", "en_to_da") else bucket

        if mode == "email":
            dom_lang = bfd.detect_dominant_lang(clean_text, bucket)
            has_g = rng.random() < 0.50
            has_c = rng.random() < 0.50
            g_raw, g_clean = "", ""
            c_raw, c_clean = "", ""
            if has_g:
                name = rng.choice(bfd.RECIPIENT_NAMES)
                gt, gr = rng.choice(bfd.GREETINGS_DA if dom_lang == "da" else bfd.GREETINGS_EN)
                g_clean = gt.format(name=name) + ","
                g_raw = gr.format(name_l=name.lower())
            if has_c:
                ct, cr = rng.choice(bfd.CLOSINGS_DA if dom_lang == "da" else bfd.CLOSINGS_EN)
                if rng.random() < 0.5:
                    sender = rng.choice(bfd.SENDER_NAMES)
                    c_raw = f"{cr} {sender.lower()}"
                    c_clean = f"{ct},\n{sender}"
                else:
                    c_raw = cr
                    c_clean = f"{ct},"
            full_raw = re.sub(r"\s+", " ", " ".join(p for p in [g_raw, raw_text, c_raw] if p)).strip()
            target_obj = {"greeting": g_clean, "body": clean_text, "closing": c_clean}
            return {
                "id": example_id,
                "format_family": "visk",
                "mode": "email",
                "bucket": bucket,
                "source": f"whisper_{subtype}",
                "transcription_language": t_lang,
                "system_prompt": build_visk_latest_system("email", include_whisper_rule=include_whisper_rule),
                "few_shot_prefix": "",
                "user_prompt": format_visk_whisper_user_prompt(full_raw, ctx, use_no_think_prefix=True, tag_whispered=tag_whispered),
                "raw_transcript": full_raw,
                "target_json": target_obj,
                "assistant_response": json.dumps(target_obj, ensure_ascii=False),
                "assistant_prefix": "<think>\n\n</think>\n\n" if rng.random() < 0.50 else "",
                "corruptions": {
                    "whisper_mode": True,
                    f"whisper_{subtype}": True,
                    "whisper_tagged": tag_whispered,
                    "whisper_identity": is_identity,
                    "false_pause_period": did_false_pause,
                },
            }

        # Single-field Visk modes: code, slack, imessage, document
        use_raw_completion = rng.random() < 0.72
        if use_raw_completion:
            profile = bfd.analyze_language_guardrail(raw_text, strip_spoken_meta=True)
            use_en_anchor = (t_lang == "en" and bucket == "en") or (
                profile["da_markers"] == 0 and profile["en_markers"] >= 2
            )
            few_shot = VISK_LATEST_FEW_SHOT_ENGLISH if use_en_anchor else VISK_LATEST_FEW_SHOT_DANGLISH
            user_prompt = format_visk_whisper_user_prompt(raw_text, ctx, use_no_think_prefix=False, tag_whispered=tag_whispered)
            assistant_prefix = "<think>\n\n</think>\n\n"
        else:
            few_shot = ""
            user_prompt = format_visk_whisper_user_prompt(raw_text, ctx, use_no_think_prefix=True, tag_whispered=tag_whispered)
            assistant_prefix = "<think>\n\n</think>\n\n" if rng.random() < 0.50 else ""

        target_obj = {"text": clean_text}
        return {
            "id": example_id,
            "format_family": "visk",
            "mode": mode,
            "bucket": bucket,
            "source": f"whisper_{subtype}",
            "transcription_language": t_lang,
            "system_prompt": build_visk_latest_system(mode, include_whisper_rule=include_whisper_rule),
            "few_shot_prefix": few_shot,
            "user_prompt": user_prompt,
            "raw_transcript": raw_text,
            "target_json": target_obj,
            "assistant_response": json.dumps(target_obj, ensure_ascii=False),
            "assistant_prefix": assistant_prefix,
            "corruptions": {
                "whisper_mode": True,
                f"whisper_{subtype}": True,
                "whisper_tagged": tag_whispered,
                "whisper_identity": is_identity,
                "false_pause_period": did_false_pause,
            },
        }

    # Codictate format fallback (15% of non-code modes)
    cod_mode = mode if mode in ("email", "slack", "imessage", "document") else "slack"
    return bfd.build_codictate_example(
        cod_mode,
        {"text": clean_text, "bucket": bucket, "source": f"whisper_{subtype}"},
        None,
        rng,
        example_id,
        override_raw=raw_text,
        override_flags={
            "whisper_mode": True,
            f"whisper_{subtype}": True,
            "whisper_tagged": False,
            "whisper_identity": is_identity,
            "false_pause_period": did_false_pause,
        },
    )


def generate_whisper_split(
    pools: dict[str, list[dict[str, Any]]],
    curated: list[tuple[str, str, str, str, list[str]]],
    target_n: int,
    split_name: str,
    rng: random.Random,
    blocked_fps: set[str],
) -> list[dict[str, Any]]:
    """
    Generate `target_n` diverse Whispered Voicing & Minimal-Pair Repair examples:
      - ~21% English voicing (p/b, t/d, k/g, f/v, s/z)
      - ~34% Danish acoustic (voicing, blødt d, stød, F1 vowel shift)
      - ~30% Danglish tech/dev code-switching (da_with_en + en_to_da)
      - ~15% Negative / Identity-preservation (already accurate whispered inputs!)
    """
    examples: list[dict[str, Any]] = []
    used_fps: set[str] = set()
    idx = 0

    # 1. Include all curated gold pairs first!
    for subtype, bucket, raw_w, clean_t, pref_modes in curated:
        fp = bfd.normalize_fingerprint(clean_t)
        if fp in blocked_fps:
            continue
        idx += 1
        mode = rng.choice(pref_modes)
        is_id = subtype == "whisper_identity"
        norm_sub = "identity" if is_id else subtype
        did_fp = subtype == "danglish_whisper_pause"
        ex = build_whisper_example(
            subtype=norm_sub,
            bucket=bucket,
            raw_text=raw_w,
            clean_text=clean_t,
            mode=mode,
            rng=rng,
            example_id=f"{split_name}_whisper_{norm_sub}_{idx:04d}",
            did_false_pause=did_fp,
            is_identity=is_id,
        )
        # Double-check zero accidental translation on every single generated example!
        guard_text = ex["target_json"].get("body") or ex["target_json"].get("text") or ex["target_json"].get("message", "")
        if bfd.detect_accidental_translation(ex["raw_transcript"], guard_text) is None:
            examples.append(ex)
            used_fps.add(fp)

    remaining = max(0, target_n - len(examples))

    # Target quotas for corpus-derived contextual whisper pairs
    quotas = [
        ("en_voicing", "en", EN_WHISPER_SUBS, int(round(remaining * 0.21)), ["code", "slack", "document", "email", "imessage"]),
        ("da_voicing", "da", DA_VOICING_SUBS, int(round(remaining * 0.11)), ["slack", "email", "imessage", "document", "code"]),
        ("da_blodt_d", "da", DA_BLODT_D_SUBS, int(round(remaining * 0.10)), ["imessage", "slack", "email", "document"]),
        ("da_stod", "da", DA_STOD_SUBS, int(round(remaining * 0.07)), ["slack", "email", "imessage", "document"]),
        ("da_vowel_f1", "da", DA_VOWEL_F1_SUBS, int(round(remaining * 0.08)), ["slack", "email", "document", "imessage"]),
        ("danglish_da_en", "da_with_en", DANGLISH_TECH_WHISPER_SUBS + DA_VOICING_SUBS + DA_BLODT_D_SUBS + DA_VOWEL_F1_SUBS, int(round(remaining * 0.19)), ["code", "slack", "document", "email", "imessage"]),
        ("danglish_en_da", "en_to_da", DANGLISH_TECH_WHISPER_SUBS + DA_VOICING_SUBS + DA_BLODT_D_SUBS, int(round(remaining * 0.10)), ["code", "slack", "document", "email", "imessage"]),
    ]
    used_q = sum(q[3] for q in quotas)
    id_quota = max(0, remaining - used_q)

    # 2. Generate corpus-derived contextual whispered repair pairs
    for subtype, bucket, sub_table, count, modes in quotas:
        pool = list(pools[bucket])
        rng.shuffle(pool)
        added = 0
        for item in pool:
            if added >= count:
                break
            clean_t = item["text"]
            # Real whispered dictation is 5-26 words (keeps full ChatML + few-shot well under 1280 tokens!)
            if len(clean_t.split()) > 26:
                continue
            fp = bfd.normalize_fingerprint(clean_t)
            if fp in blocked_fps or fp in used_fps:
                continue
            raw_w, n_subs, did_fp = apply_whisper_corruptions(
                clean_t, sub_table, rng, max_subs=3, allow_false_pause=True, lang_group=bucket
            )
            if n_subs == 0:
                continue
            # Ensure zero accidental translation alert under Visk guardrail!
            if bfd.detect_accidental_translation(raw_w, clean_t) is not None:
                continue
            idx += 1
            mode = rng.choice(modes)
            ex = build_whisper_example(
                subtype=subtype,
                bucket=bucket,
                raw_text=raw_w,
                clean_text=clean_t,
                mode=mode,
                rng=rng,
                example_id=f"{split_name}_whisper_{subtype}_{idx:04d}",
                did_false_pause=did_fp,
                is_identity=False,
            )
            guard_text = ex["target_json"].get("body") or ex["target_json"].get("text") or ex["target_json"].get("message", "")
            if bfd.detect_accidental_translation(ex["raw_transcript"], guard_text) is not None:
                continue
            examples.append(ex)
            used_fps.add(fp)
            added += 1

    # 3. Generate Negative / Identity-Preservation whispered examples (~15% total)
    id_buckets = ["da_with_en", "en_to_da", "da", "en"]
    id_modes = ["code", "slack", "imessage", "document", "email"]
    id_added = 0
    for b_idx in range(id_quota * 4):
        if id_added >= id_quota:
            break
        bucket = id_buckets[b_idx % len(id_buckets)]
        pool = pools[bucket]
        if not pool:
            continue
        item = rng.choice(pool)
        clean_t = item["text"]
        if len(clean_t.split()) > 26:
            continue
        fp = bfd.normalize_fingerprint(clean_t)
        if fp in blocked_fps or fp in used_fps:
            continue
        # Light realistic raw surface (no acoustic word errors! only weak casing/missing commas or already clean!)
        if rng.random() < 0.55:
            raw_w = re.sub(r"(?<!\d)[.,;:!?]+(?!\d)", " ", clean_t)
            raw_w = " ".join(w if bfd.is_code_like_token(w) else w.lower() for w in raw_w.split())
            raw_w = re.sub(r"\s+", " ", raw_w).strip()
        else:
            raw_w = clean_t
        if bfd.detect_accidental_translation(raw_w, clean_t) is not None:
            continue
        idx += 1
        ex = build_whisper_example(
            subtype="identity",
            bucket=bucket,
            raw_text=raw_w,
            clean_text=clean_t,
            mode=rng.choice(id_modes),
            rng=rng,
            example_id=f"{split_name}_whisper_identity_{idx:04d}",
            did_false_pause=False,
            is_identity=True,
        )
        guard_text = ex["target_json"].get("body") or ex["target_json"].get("text") or ex["target_json"].get("message", "")
        if bfd.detect_accidental_translation(ex["raw_transcript"], guard_text) is not None:
            continue
        examples.append(ex)
        used_fps.add(fp)
        id_added += 1

    rng.shuffle(examples)
    return examples


def extract_target_text(ex: dict[str, Any]) -> str:
    if ex["mode"] == "s1":
        return ex["assistant_response"]
    tj = ex["target_json"]
    if "body" in tj:
        return tj["body"]
    return tj.get("text") or tj.get("message") or ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Add Whispered Voicing & Minimal-Pair Repair pairs to formatter dataset")
    parser.add_argument("--train-whisper-n", type=int, default=660)
    parser.add_argument("--eval-whisper-n", type=int, default=52)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--base-train", type=str, default=str(FORMATTER_DIR / "train.jsonl"))
    parser.add_argument("--base-eval", type=str, default=str(FORMATTER_DIR / "eval.jsonl"))
    parser.add_argument("--out-train", type=str, default=str(FORMATTER_DIR / "train_v2_whisper.jsonl"))
    parser.add_argument("--out-eval", type=str, default=str(FORMATTER_DIR / "eval_v2_whisper.jsonl"))
    parser.add_argument("--stats-out", type=str, default=str(FORMATTER_DIR / "dataset_stats_v2_whisper.json"))
    args = parser.parse_args()

    rng = random.Random(args.seed)

    base_train = bfd.load_jsonl(pathlib.Path(args.base_train))
    base_eval = bfd.load_jsonl(pathlib.Path(args.base_eval))
    print(f"Loaded existing base datasets: train={len(base_train)}, eval={len(base_eval)}")

    # Build clean train & eval source pools (already strictly disjoint!)
    train_pools, eval_pools = bfd.build_pools(rng)

    # Block all base eval texts from appearing in new train pairs, and all base train texts from new eval pairs!
    base_train_fps = {bfd.normalize_fingerprint(extract_target_text(r)) for r in base_train}
    base_eval_fps = {bfd.normalize_fingerprint(extract_target_text(r)) for r in base_eval}
    curated_eval_fps = {bfd.normalize_fingerprint(x[3]) for x in CURATED_WHISPER_EVAL}
    curated_train_fps = {bfd.normalize_fingerprint(x[3]) for x in CURATED_WHISPER_TRAIN}
    assert len(curated_train_fps & curated_eval_fps) == 0, "Curated train/eval overlap!"

    new_eval = generate_whisper_split(
        pools=eval_pools,
        curated=CURATED_WHISPER_EVAL,
        target_n=args.eval_whisper_n,
        split_name="eval",
        rng=rng,
        blocked_fps=base_train_fps | curated_train_fps,
    )
    new_eval_fps = {bfd.normalize_fingerprint(extract_target_text(r)) for r in new_eval}

    new_train = generate_whisper_split(
        pools=train_pools,
        curated=CURATED_WHISPER_TRAIN,
        target_n=args.train_whisper_n,
        split_name="train",
        rng=rng,
        blocked_fps=base_eval_fps | new_eval_fps | curated_eval_fps,
    )

    print(f"Generated new Whisper-mode pairs: train={len(new_train)}, eval={len(new_eval)}")

    # Validate new pairs standalone first
    new_train_stats = bfd.validate_examples(new_train, "whisper_train_only")
    new_eval_stats = bfd.validate_examples(new_eval, "whisper_eval_only")

    # Merge & shuffle deterministically
    merged_train = base_train + new_train
    merged_eval = base_eval + new_eval
    rng.shuffle(merged_train)
    rng.shuffle(merged_eval)

    # Strict cross-split disjointness check on final merged datasets
    final_train_fps = {bfd.normalize_fingerprint(extract_target_text(r)) for r in merged_train}
    final_eval_fps = {bfd.normalize_fingerprint(extract_target_text(r)) for r in merged_eval}
    cross_overlap = final_train_fps & final_eval_fps
    assert len(cross_overlap) == 0, f"Cross-split train/eval overlap detected: {len(cross_overlap)}"

    # Full validation of merged v2 datasets (0 JSON errors, 0 accidental translations!)
    merged_train_stats = bfd.validate_examples(merged_train, "train_v2_whisper")
    merged_eval_stats = bfd.validate_examples(merged_eval, "eval_v2_whisper")

    out_train = pathlib.Path(args.out_train)
    out_eval = pathlib.Path(args.out_eval)
    with out_train.open("w", encoding="utf-8") as fh:
        for ex in merged_train:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with out_eval.open("w", encoding="utf-8") as fh:
        for ex in merged_eval:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Detailed whisper subtype breakdown
    whisper_train_subtypes = Counter(r["source"] for r in new_train)
    whisper_eval_subtypes = Counter(r["source"] for r in new_eval)

    summary = {
        "seed": args.seed,
        "base_counts": {"train": len(base_train), "eval": len(base_eval)},
        "added_whisper_counts": {
            "train": len(new_train),
            "eval": len(new_eval),
            "train_subtypes": dict(whisper_train_subtypes),
            "eval_subtypes": dict(whisper_eval_subtypes),
            "train_buckets": new_train_stats["bucket_dist"],
            "eval_buckets": new_eval_stats["bucket_dist"],
            "train_modes": new_train_stats["mode_dist"],
            "eval_modes": new_eval_stats["mode_dist"],
        },
        "final_train_eval_overlap": len(cross_overlap),
        "train_v2_whisper": merged_train_stats,
        "eval_v2_whisper": merged_eval_stats,
    }
    pathlib.Path(args.stats_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nWrote {len(merged_train)} train examples -> {out_train}")
    print(f"Wrote {len(merged_eval)} eval examples  -> {out_eval}")
    print(json.dumps(summary["added_whisper_counts"], ensure_ascii=False, indent=2))
    print(
        f"\nFINAL VALIDATION: train={len(merged_train)} (schema_errors={merged_train_stats['schema_errors']}, "
        f"accidental_translations={merged_train_stats['accidental_translations']}), "
        f"eval={len(merged_eval)} (schema_errors={merged_eval_stats['schema_errors']}, "
        f"accidental_translations={merged_eval_stats['accidental_translations']}), "
        f"train_eval_overlap={len(cross_overlap)}"
    )


if __name__ == "__main__":
    main()
