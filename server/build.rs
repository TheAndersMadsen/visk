use std::env;
use std::path::PathBuf;

fn main() {
    // whisper.cpp checkout and build; defaults to ./whisper.cpp next to this crate.
    let whisper_root = env::var("VISK_WHISPER_ROOT").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR")).join("whisper.cpp")
    });
    let whisper_build = PathBuf::from(
        env::var("VISK_WHISPER_BUILD")
            .unwrap_or_else(|_| whisper_root.join("build").to_string_lossy().into_owned()),
    );

    let include_whisper = whisper_root.join("include");
    let include_ggml = whisper_root.join("ggml").join("include");
    let lib_bin = whisper_build.join("bin");
    let lib_src = whisper_build.join("src");
    let lib_ggml = whisper_build.join("ggml").join("src");

    println!("cargo:rerun-if-changed=csrc/whisper_shim.c");
    println!("cargo:rerun-if-env-changed=VISK_WHISPER_ROOT");
    println!("cargo:rerun-if-env-changed=VISK_WHISPER_BUILD");
    println!(
        "cargo:rerun-if-changed={}",
        include_whisper.join("whisper.h").display()
    );

    cc::Build::new()
        .file("csrc/whisper_shim.c")
        .include(&include_whisper)
        .include(&include_ggml)
        .flag_if_supported("-std=c11")
        .flag_if_supported("-O3")
        .warnings(true)
        .compile("visk_whisper_shim");

    for dir in [&lib_bin, &lib_src, &lib_ggml] {
        if dir.exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
        }
    }

    println!("cargo:rustc-link-lib=dylib=whisper");
    println!("cargo:rustc-link-lib=dylib=ggml");
    println!("cargo:rustc-link-lib=dylib=ggml-base");
    println!("cargo:rustc-link-lib=dylib=ggml-cpu");

    // Optional backends: link them when the selected whisper.cpp build has them
    // (OpenBLAS for the CPU, Vulkan for the GPU).
    for backend in ["ggml-blas", "ggml-vulkan"] {
        let file = format!("lib{backend}.so");
        if lib_bin.join(&file).exists() || lib_ggml.join(backend).join(&file).exists() {
            println!("cargo:rustc-link-lib=dylib={backend}");
        }
    }
}
