fn main() {
    println!("cargo:rerun-if-changed=assets/icons/icon.ico");
    #[cfg(target_env = "msvc")]
    {
        // Delay-load DirectML.dll (18.5 MiB) so UI startup stays fast and missing DLL yields Vietnamese error.
        println!("cargo:rustc-link-lib=delayimp");
        println!("cargo:rustc-link-arg-bin=frameforge=/DELAYLOAD:DirectML.dll");
    }
    #[cfg(target_os = "windows")]
    {
        let ico = std::path::Path::new("assets/icons/icon.ico");
        if ico.is_file() {
            // Task Manager lists programs by this description, so the command line gets its own.
            for (binary, description) in [
                ("frameforge", "FrameForge Dataset Workstation"),
                ("frameforge-cli", "FrameForge CLI"),
            ] {
                let mut res = winresource::WindowsResource::new();
                res.set_icon("assets/icons/icon.ico");
                res.set("ProductName", "FrameForge");
                res.set("FileDescription", description);
                if let Err(err) = res.compile_for(binary) {
                    println!("cargo:warning=Failed to embed Windows icon: {err}");
                }
            }
        }
    }
}
