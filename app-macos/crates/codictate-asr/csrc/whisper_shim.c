// ABI-safe C11 shim compiled directly against native-libs/include/whisper.h.
// Keeps Rust completely insulated from upstream whisper_full_params / whisper_context_params
// struct layout changes while exposing zero-overhead in-process Metal Whisper & Silero VAD.

#include "whisper.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t     beam_size;            // <= 1 => GREEDY, > 1 => BEAM_SEARCH
    int32_t     n_threads;            // CPU threads for auxiliary ops
    int32_t     max_tokens;           // 0 = unlimited
    int32_t     audio_ctx;            // 0 = model default (1500)
    int32_t     offset_ms;
    int32_t     duration_ms;
    bool        no_timestamps;
    bool        single_segment;
    bool        no_context;
    bool        suppress_blank;
    bool        suppress_nst;
    bool        carry_initial_prompt;
    bool        use_vad;
    float       vad_threshold;
    int32_t     vad_min_speech_ms;
    int32_t     vad_min_silence_ms;
    float       vad_max_speech_s;
    int32_t     vad_speech_pad_ms;
    float       vad_samples_overlap;
    float       no_speech_thold;      // 0.0f or NaN => keep whisper.cpp default
    float       logprob_thold;        // 0.0f or NaN => keep whisper.cpp default
    float       entropy_thold;        // 0.0f or NaN => keep whisper.cpp default
    float       temperature_inc;      // 0.0f or NaN => keep whisper.cpp default
    const char *language;             // NULL / "" / "auto" => auto-detect
    const char *initial_prompt;       // NULL / "" => none
    const char *vad_model_path;       // NULL / "" => disabled
} codictate_whisper_run_config;

typedef struct {
    float t0_cs; // centiseconds (10ms units)
    float t1_cs; // centiseconds (10ms units)
} codictate_vad_segment;

static void codictate_quiet_log_cb(enum ggml_log_level level, const char *text, void *user_data) {
    (void)level;
    (void)text;
    (void)user_data;
}

void codictate_whisper_set_quiet_logs(bool quiet) {
    if (quiet) {
        whisper_log_set(codictate_quiet_log_cb, NULL);
    } else {
        whisper_log_set(NULL, NULL);
    }
}

const char *codictate_whisper_system_info(void) {
    return whisper_print_system_info();
}

const char *codictate_whisper_version(void) {
    return whisper_version();
}

struct whisper_context *codictate_whisper_init_from_file(
    const char *model_path,
    bool use_gpu,
    bool flash_attn
) {
    if (model_path == NULL || model_path[0] == '\0') {
        return NULL;
    }
    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = use_gpu;
    cparams.flash_attn = flash_attn;
    return whisper_init_from_file_with_params_no_state(model_path, cparams);
}

struct whisper_state *codictate_whisper_init_state(struct whisper_context *ctx) {
    if (ctx == NULL) {
        return NULL;
    }
    return whisper_init_state(ctx);
}

void codictate_whisper_free_state(struct whisper_state *state) {
    if (state != NULL) {
        whisper_free_state(state);
    }
}

void codictate_whisper_free(struct whisper_context *ctx) {
    if (ctx != NULL) {
        whisper_free(ctx);
    }
}

int32_t codictate_whisper_is_multilingual(struct whisper_context *ctx) {
    if (ctx == NULL) {
        return 0;
    }
    return whisper_is_multilingual(ctx);
}

const char *codictate_whisper_lang_str(int32_t lang_id) {
    return whisper_lang_str(lang_id);
}

int32_t codictate_whisper_lang_id(const char *lang) {
    if (lang == NULL || lang[0] == '\0') {
        return -1;
    }
    return whisper_lang_id(lang);
}

// Runs mel extraction + Whisper language auto-detection on an already-warm context/state
// (zero model reload). Processes up to the first 30 seconds of audio.
int32_t codictate_whisper_detect_language(
    struct whisper_context *ctx,
    struct whisper_state *state,
    const float *pcm,
    int32_t n_samples,
    int32_t n_threads,
    int32_t *out_best_lang_id,
    float *out_p_da,
    float *out_p_en,
    float *out_best_prob
) {
    if (ctx == NULL || state == NULL || pcm == NULL || n_samples <= 0) {
        return -1;
    }

    int32_t max_lid_samples = WHISPER_SAMPLE_RATE * WHISPER_CHUNK_SIZE; // 30s = 480,000 samples
    int32_t lid_samples = n_samples < max_lid_samples ? n_samples : max_lid_samples;

    int32_t rc = whisper_pcm_to_mel_with_state(ctx, state, pcm, lid_samples, n_threads);
    if (rc != 0) {
        return -2;
    }

    int32_t max_id = whisper_lang_max_id();
    if (max_id < 0) {
        return -3;
    }

    size_t n_langs = (size_t)(max_id + 1);
    float *probs = (float *)calloc(n_langs, sizeof(float));
    if (probs == NULL) {
        return -4;
    }

    int32_t best_id = whisper_lang_auto_detect_with_state(ctx, state, 0, n_threads, probs);
    if (best_id < 0 || best_id > max_id) {
        free(probs);
        return -5;
    }

    int32_t da_id = whisper_lang_id("da");
    int32_t en_id = whisper_lang_id("en");

    if (out_best_lang_id != NULL) {
        *out_best_lang_id = best_id;
    }
    if (out_p_da != NULL) {
        *out_p_da = (da_id >= 0 && da_id <= max_id) ? probs[da_id] : 0.0f;
    }
    if (out_p_en != NULL) {
        *out_p_en = (en_id >= 0 && en_id <= max_id) ? probs[en_id] : 0.0f;
    }
    if (out_best_prob != NULL) {
        *out_best_prob = probs[best_id];
    }

    free(probs);
    return 0;
}

int32_t codictate_whisper_run_full(
    struct whisper_context *ctx,
    struct whisper_state *state,
    const codictate_whisper_run_config *cfg,
    const float *pcm,
    int32_t n_samples
) {
    if (ctx == NULL || state == NULL || cfg == NULL || pcm == NULL || n_samples <= 0) {
        return -1;
    }

    enum whisper_sampling_strategy strategy =
        (cfg->beam_size > 1) ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY;

    struct whisper_full_params wparams = whisper_full_default_params(strategy);
    wparams.n_threads = cfg->n_threads > 0 ? cfg->n_threads : 4;
    wparams.offset_ms = cfg->offset_ms;
    wparams.duration_ms = cfg->duration_ms;
    wparams.translate = false;
    wparams.no_context = cfg->no_context;
    wparams.no_timestamps = cfg->no_timestamps;
    wparams.single_segment = cfg->single_segment;
    wparams.print_special = false;
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_timestamps = false;
    wparams.max_tokens = cfg->max_tokens;
    wparams.audio_ctx = cfg->audio_ctx;
    wparams.suppress_blank = cfg->suppress_blank;
    wparams.suppress_nst = cfg->suppress_nst;
    wparams.carry_initial_prompt = cfg->carry_initial_prompt;

    if (!isnan(cfg->no_speech_thold) && cfg->no_speech_thold > 0.0f) {
        wparams.no_speech_thold = cfg->no_speech_thold;
    }
    if (!isnan(cfg->logprob_thold) && cfg->logprob_thold != 0.0f) {
        wparams.logprob_thold = cfg->logprob_thold;
    }
    if (!isnan(cfg->entropy_thold) && cfg->entropy_thold > 0.0f) {
        wparams.entropy_thold = cfg->entropy_thold;
    }
    if (!isnan(cfg->temperature_inc) && cfg->temperature_inc > 0.0f) {
        wparams.temperature_inc = cfg->temperature_inc;
    }

    if (strategy == WHISPER_SAMPLING_BEAM_SEARCH) {
        wparams.beam_search.beam_size = cfg->beam_size;
    } else {
        wparams.greedy.best_of = 1;
    }

    if (cfg->language != NULL && cfg->language[0] != '\0' && strcmp(cfg->language, "auto") != 0) {
        wparams.language = cfg->language;
        wparams.detect_language = false;
    } else {
        wparams.language = NULL;
        wparams.detect_language = false;
    }

    if (cfg->initial_prompt != NULL && cfg->initial_prompt[0] != '\0') {
        wparams.initial_prompt = cfg->initial_prompt;
    } else {
        wparams.initial_prompt = NULL;
    }

    if (cfg->use_vad && cfg->vad_model_path != NULL && cfg->vad_model_path[0] != '\0') {
        wparams.vad = true;
        wparams.vad_model_path = cfg->vad_model_path;
        wparams.vad_params = whisper_vad_default_params();
        if (cfg->vad_threshold > 0.0f) {
            wparams.vad_params.threshold = cfg->vad_threshold;
        }
        if (cfg->vad_min_speech_ms > 0) {
            wparams.vad_params.min_speech_duration_ms = cfg->vad_min_speech_ms;
        }
        if (cfg->vad_min_silence_ms > 0) {
            wparams.vad_params.min_silence_duration_ms = cfg->vad_min_silence_ms;
        }
        if (cfg->vad_max_speech_s > 0.0f) {
            wparams.vad_params.max_speech_duration_s = cfg->vad_max_speech_s;
        }
        if (cfg->vad_speech_pad_ms >= 0) {
            wparams.vad_params.speech_pad_ms = cfg->vad_speech_pad_ms;
        }
        if (cfg->vad_samples_overlap >= 0.0f) {
            wparams.vad_params.samples_overlap = cfg->vad_samples_overlap;
        }
    } else {
        wparams.vad = false;
        wparams.vad_model_path = NULL;
    }

    return whisper_full_with_state(ctx, state, wparams, pcm, n_samples);
}

int32_t codictate_whisper_n_segments(struct whisper_state *state) {
    if (state == NULL) {
        return 0;
    }
    return whisper_full_n_segments_from_state(state);
}

const char *codictate_whisper_segment_text(struct whisper_state *state, int32_t i) {
    if (state == NULL) {
        return NULL;
    }
    return whisper_full_get_segment_text_from_state(state, i);
}

int64_t codictate_whisper_segment_t0(struct whisper_state *state, int32_t i) {
    if (state == NULL) {
        return 0;
    }
    return whisper_full_get_segment_t0_from_state(state, i);
}

int64_t codictate_whisper_segment_t1(struct whisper_state *state, int32_t i) {
    if (state == NULL) {
        return 0;
    }
    return whisper_full_get_segment_t1_from_state(state, i);
}

float codictate_whisper_segment_no_speech_prob(struct whisper_state *state, int32_t i) {
    if (state == NULL) {
        return 0.0f;
    }
    return whisper_full_get_segment_no_speech_prob_from_state(state, i);
}

int32_t codictate_whisper_full_lang_id(struct whisper_state *state) {
    if (state == NULL) {
        return -1;
    }
    return whisper_full_lang_id_from_state(state);
}

// Persistent Silero VAD context wrappers for long-audio speech segmentation (> 28s).
struct whisper_vad_context *codictate_vad_init_from_file(const char *vad_model_path, int32_t n_threads) {
    if (vad_model_path == NULL || vad_model_path[0] == '\0') {
        return NULL;
    }
    struct whisper_vad_context_params vparams = whisper_vad_default_context_params();
    vparams.n_threads = n_threads > 0 ? n_threads : 4;
    vparams.use_gpu = false; // Silero VAD is tiny (864 KB) and runs in <2ms on Apple Silicon CPU.
    return whisper_vad_init_from_file_with_params(vad_model_path, vparams);
}

void codictate_vad_free(struct whisper_vad_context *vctx) {
    if (vctx != NULL) {
        whisper_vad_free(vctx);
    }
}

// Segments PCM speech using Silero VAD. Caller must free *out_segments with codictate_vad_free_array.
int32_t codictate_vad_detect_segments(
    struct whisper_vad_context *vctx,
    const float *pcm,
    int32_t n_samples,
    float threshold,
    int32_t min_speech_ms,
    int32_t min_silence_ms,
    float max_speech_s,
    int32_t speech_pad_ms,
    codictate_vad_segment **out_segments,
    int32_t *out_count
) {
    if (vctx == NULL || pcm == NULL || n_samples <= 0 || out_segments == NULL || out_count == NULL) {
        return -1;
    }
    *out_segments = NULL;
    *out_count = 0;

    struct whisper_vad_params vp = whisper_vad_default_params();
    if (threshold > 0.0f) vp.threshold = threshold;
    if (min_speech_ms > 0) vp.min_speech_duration_ms = min_speech_ms;
    if (min_silence_ms > 0) vp.min_silence_duration_ms = min_silence_ms;
    if (max_speech_s > 0.0f) vp.max_speech_duration_s = max_speech_s;
    if (speech_pad_ms >= 0) vp.speech_pad_ms = speech_pad_ms;

    struct whisper_vad_segments *segs = whisper_vad_segments_from_samples(vctx, vp, pcm, n_samples);
    if (segs == NULL) {
        return -2;
    }

    int32_t n = whisper_vad_segments_n_segments(segs);
    if (n <= 0) {
        whisper_vad_free_segments(segs);
        return 0;
    }

    codictate_vad_segment *arr = (codictate_vad_segment *)calloc((size_t)n, sizeof(codictate_vad_segment));
    if (arr == NULL) {
        whisper_vad_free_segments(segs);
        return -3;
    }

    for (int32_t i = 0; i < n; ++i) {
        arr[i].t0_cs = whisper_vad_segments_get_segment_t0(segs, i);
        arr[i].t1_cs = whisper_vad_segments_get_segment_t1(segs, i);
    }

    whisper_vad_free_segments(segs);
    *out_segments = arr;
    *out_count = n;
    return 0;
}

void codictate_vad_free_array(codictate_vad_segment *arr) {
    if (arr != NULL) {
        free(arr);
    }
}
