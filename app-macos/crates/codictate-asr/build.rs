use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("codictate-asr must reside under <workspace>/crates/codictate-asr");

    let native_include = workspace_root.join("native-libs").join("include");
    let native_lib = workspace_root.join("native-libs").join("lib");

    println!("cargo:rerun-if-changed=csrc/whisper_shim.c");
    println!(
        "cargo:rerun-if-changed={}",
        native_include.join("whisper.h").display()
    );

    cc::Build::new()
        .file("csrc/whisper_shim.c")
        .include(&native_include)
        .flag_if_supported("-std=c11")
        .flag_if_supported("-O3")
        .warnings(true)
        .compile("codictate_whisper_shim");

    println!("cargo:rustc-link-search=native={}", native_lib.display());
    println!("cargo:rustc-link-lib=dylib=whisper");
    println!("cargo:rustc-link-lib=dylib=ggml");
    println!("cargo:rustc-link-lib=dylib=ggml-base");
    println!("cargo:rustc-link-lib=dylib=ggml-metal");
    println!("cargo:rustc-link-lib=dylib=ggml-cpu");
    println!("cargo:rustc-link-lib=dylib=ggml-blas");

    // Allow both packaged .app bundles (Contents/Frameworks) and cargo test/run binaries to locate dylibs.
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Frameworks");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", native_lib.display());
}
