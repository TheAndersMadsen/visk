//! Low-level FFI bindings to `csrc/whisper_shim.c` plus RAII lifetime guards.
//! `use_gpu` picks the GPU backend whisper.cpp was built with; the VAD always runs on the CPU.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float, c_int};
use std::path::Path;
use std::ptr::NonNull;

use anyhow::{anyhow, Context, Result};

#[repr(C)]
pub struct WhisperContextRaw {
    _private: [u8; 0],
}

#[repr(C)]
pub struct WhisperStateRaw {
    _private: [u8; 0],
}

#[repr(C)]
pub struct WhisperVadContextRaw {
    _private: [u8; 0],
}

#[repr(C)]
pub struct CodictateWhisperRunConfig {
    pub beam_size: i32,
    pub n_threads: i32,
    pub max_tokens: i32,
    pub audio_ctx: i32,
    pub offset_ms: i32,
    pub duration_ms: i32,
    pub no_timestamps: bool,
    pub single_segment: bool,
    pub no_context: bool,
    pub suppress_blank: bool,
    pub suppress_nst: bool,
    pub carry_initial_prompt: bool,
    pub use_vad: bool,
    pub vad_threshold: f32,
    pub vad_min_speech_ms: i32,
    pub vad_min_silence_ms: i32,
    pub vad_max_speech_s: f32,
    pub vad_speech_pad_ms: i32,
    pub vad_samples_overlap: f32,
    pub no_speech_thold: f32,
    pub logprob_thold: f32,
    pub entropy_thold: f32,
    pub temperature_inc: f32,
    pub language: *const c_char,
    pub initial_prompt: *const c_char,
    pub vad_model_path: *const c_char,
    pub abort_flag: *const std::ffi::c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CodictateVadSegment {
    pub t0_cs: c_float,
    pub t1_cs: c_float,
}

unsafe extern "C" {
    pub fn codictate_whisper_set_quiet_logs(quiet: bool);
    pub fn codictate_whisper_system_info() -> *const c_char;
    pub fn codictate_whisper_version() -> *const c_char;

    pub fn codictate_whisper_init_from_file(
        model_path: *const c_char,
        use_gpu: bool,
        flash_attn: bool,
    ) -> *mut WhisperContextRaw;
    pub fn codictate_whisper_init_state(ctx: *mut WhisperContextRaw) -> *mut WhisperStateRaw;
    pub fn codictate_whisper_free_state(state: *mut WhisperStateRaw);
    pub fn codictate_whisper_free(ctx: *mut WhisperContextRaw);

    pub fn codictate_whisper_is_multilingual(ctx: *mut WhisperContextRaw) -> i32;
    pub fn codictate_whisper_lang_str(lang_id: i32) -> *const c_char;
    #[allow(dead_code)]
    pub fn codictate_whisper_lang_id(lang: *const c_char) -> i32;

    #[allow(dead_code)]
    pub fn codictate_whisper_detect_language(
        ctx: *mut WhisperContextRaw,
        state: *mut WhisperStateRaw,
        pcm: *const c_float,
        n_samples: i32,
        n_threads: i32,
        out_best_lang_id: *mut i32,
        out_p_da: *mut c_float,
        out_p_en: *mut c_float,
        out_best_prob: *mut c_float,
    ) -> i32;

    pub fn codictate_whisper_run_full(
        ctx: *mut WhisperContextRaw,
        state: *mut WhisperStateRaw,
        cfg: *const CodictateWhisperRunConfig,
        pcm: *const c_float,
        n_samples: i32,
    ) -> i32;

    pub fn codictate_whisper_n_segments(state: *mut WhisperStateRaw) -> i32;
    pub fn codictate_whisper_segment_text(state: *mut WhisperStateRaw, i: i32) -> *const c_char;
    pub fn codictate_whisper_segment_t0(state: *mut WhisperStateRaw, i: i32) -> i64;
    pub fn codictate_whisper_segment_t1(state: *mut WhisperStateRaw, i: i32) -> i64;
    pub fn codictate_whisper_segment_no_speech_prob(state: *mut WhisperStateRaw, i: i32) -> c_float;
    pub fn codictate_whisper_full_lang_id(state: *mut WhisperStateRaw) -> i32;

    pub fn codictate_vad_init_from_file(
        vad_model_path: *const c_char,
        n_threads: i32,
    ) -> *mut WhisperVadContextRaw;
    pub fn codictate_vad_free(vctx: *mut WhisperVadContextRaw);
    pub fn codictate_vad_detect_segments(
        vctx: *mut WhisperVadContextRaw,
        pcm: *const c_float,
        n_samples: i32,
        threshold: c_float,
        min_speech_ms: c_int,
        min_silence_ms: c_int,
        max_speech_s: c_float,
        speech_pad_ms: c_int,
        out_segments: *mut *mut CodictateVadSegment,
        out_count: *mut i32,
    ) -> i32;
    pub fn codictate_vad_free_array(arr: *mut CodictateVadSegment);
}

pub fn whisper_system_info() -> String {
    unsafe {
        let ptr = codictate_whisper_system_info();
        if ptr.is_null() {
            String::new()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

pub fn whisper_library_version() -> String {
    unsafe {
        let ptr = codictate_whisper_version();
        if ptr.is_null() {
            String::new()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

pub fn set_quiet_logs(quiet: bool) {
    unsafe {
        codictate_whisper_set_quiet_logs(quiet);
    }
}

pub fn path_to_cstring(path: &Path) -> Result<CString> {
    let s = path
        .to_str()
        .ok_or_else(|| anyhow!("path is not valid UTF-8: {}", path.display()))?;
    CString::new(s).with_context(|| format!("path contains interior NUL byte: {}", path.display()))
}

pub fn lang_id_to_str(lang_id: i32) -> Option<String> {
    if lang_id < 0 {
        return None;
    }
    unsafe {
        let ptr = codictate_whisper_lang_str(lang_id);
        if ptr.is_null() {
            None
        } else {
            Some(CStr::from_ptr(ptr).to_string_lossy().into_owned())
        }
    }
}

pub struct WhisperContextGuard {
    ptr: NonNull<WhisperContextRaw>,
}

unsafe impl Send for WhisperContextGuard {}

impl WhisperContextGuard {
    pub fn from_file(model_path: &Path, use_gpu: bool, flash_attn: bool) -> Result<Self> {
        if !model_path.exists() {
            return Err(anyhow!(
                "Whisper model file does not exist: {}",
                model_path.display()
            ));
        }
        let c_path = path_to_cstring(model_path)?;
        let raw = unsafe { codictate_whisper_init_from_file(c_path.as_ptr(), use_gpu, flash_attn) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            anyhow!(
                "whisper_init_from_file_with_params_no_state failed for {}",
                model_path.display()
            )
        })?;
        Ok(Self { ptr })
    }

    pub fn as_ptr(&self) -> *mut WhisperContextRaw {
        self.ptr.as_ptr()
    }

    #[allow(dead_code)]
    pub fn is_multilingual(&self) -> bool {
        unsafe { codictate_whisper_is_multilingual(self.ptr.as_ptr()) != 0 }
    }
}

impl Drop for WhisperContextGuard {
    fn drop(&mut self) {
        unsafe {
            codictate_whisper_free(self.ptr.as_ptr());
        }
    }
}

pub struct WhisperStateGuard {
    ptr: NonNull<WhisperStateRaw>,
}

unsafe impl Send for WhisperStateGuard {}

impl WhisperStateGuard {
    pub fn new(ctx: &WhisperContextGuard) -> Result<Self> {
        let raw = unsafe { codictate_whisper_init_state(ctx.as_ptr()) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| anyhow!("whisper_init_state failed to allocate state"))?;
        Ok(Self { ptr })
    }

    pub fn as_ptr(&self) -> *mut WhisperStateRaw {
        self.ptr.as_ptr()
    }
}

impl Drop for WhisperStateGuard {
    fn drop(&mut self) {
        unsafe {
            codictate_whisper_free_state(self.ptr.as_ptr());
        }
    }
}

pub struct WhisperVadGuard {
    ptr: NonNull<WhisperVadContextRaw>,
}

unsafe impl Send for WhisperVadGuard {}

impl WhisperVadGuard {
    pub fn from_file(vad_model_path: &Path, n_threads: i32) -> Result<Self> {
        if !vad_model_path.exists() {
            return Err(anyhow!(
                "Silero VAD model file does not exist: {}",
                vad_model_path.display()
            ));
        }
        let c_path = path_to_cstring(vad_model_path)?;
        let raw = unsafe { codictate_vad_init_from_file(c_path.as_ptr(), n_threads) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            anyhow!(
                "whisper_vad_init_from_file_with_params failed for {}",
                vad_model_path.display()
            )
        })?;
        Ok(Self { ptr })
    }

    pub fn detect_speech_seconds(
        &self,
        pcm_16k: &[f32],
        threshold: f32,
        min_speech_ms: i32,
        min_silence_ms: i32,
        max_speech_s: f32,
        speech_pad_ms: i32,
    ) -> Result<Vec<(f64, f64)>> {
        if pcm_16k.is_empty() {
            return Ok(Vec::new());
        }
        let n_samples = i32::try_from(pcm_16k.len())
            .context("PCM buffer exceeds i32::MAX samples for Silero VAD")?;
        let mut raw_ptr: *mut CodictateVadSegment = std::ptr::null_mut();
        let mut count: i32 = 0;

        let rc = unsafe {
            codictate_vad_detect_segments(
                self.ptr.as_ptr(),
                pcm_16k.as_ptr(),
                n_samples,
                threshold,
                min_speech_ms,
                min_silence_ms,
                max_speech_s,
                speech_pad_ms,
                &mut raw_ptr,
                &mut count,
            )
        };
        if rc != 0 {
            return Err(anyhow!("Silero VAD segmentation failed with code {rc}"));
        }
        if count <= 0 || raw_ptr.is_null() {
            if !raw_ptr.is_null() {
                unsafe { codictate_vad_free_array(raw_ptr) };
            }
            return Ok(Vec::new());
        }

        let segments = unsafe {
            let slice = std::slice::from_raw_parts(raw_ptr, count as usize);
            let out: Vec<(f64, f64)> = slice
                .iter()
                .map(|seg| (f64::from(seg.t0_cs) * 0.01, f64::from(seg.t1_cs) * 0.01))
                .collect();
            codictate_vad_free_array(raw_ptr);
            out
        };
        Ok(segments)
    }
}

impl Drop for WhisperVadGuard {
    fn drop(&mut self) {
        unsafe {
            codictate_vad_free(self.ptr.as_ptr());
        }
    }
}
