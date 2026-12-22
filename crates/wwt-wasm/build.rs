//! With atomics, the translator runs on several threads that share its
//! memory (`src/threads.rs`). The compiler leaves it to the linker's caller
//! to ask for a shared memory and for what a thread's start needs.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let wasm = std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32");
    if wasm && features.split(',').any(|f| f == "atomics") {
        for arg in [
            "--shared-memory",
            "--import-memory",
            "--max-memory=4294967296",
            "--export=__stack_pointer",
            "--export=__tls_size",
            "--export=__tls_align",
            "--export=__wasm_init_tls",
        ] {
            println!("cargo:rustc-cdylib-link-arg={arg}");
        }
    }
}
