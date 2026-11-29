fn main() {
    #[cfg(target_env = "msvc")]
    {
        // Delay-load DirectML.dll (18.5 MiB) so non-inference engine processes (health,
        // project load, extraction, cleanup) do not map it into memory at startup.
        println!("cargo:rustc-link-lib=delayimp");
        println!("cargo:rustc-link-arg=/DELAYLOAD:DirectML.dll");
    }
}
