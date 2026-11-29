fn main() {
    println!("cargo:rerun-if-changed=../src-tauri/icons/icon.ico");
    #[cfg(target_env = "msvc")]
    {
        // Delay-load DirectML.dll (18.5 MiB) so UI startup stays fast and missing DLL yields Vietnamese error.
        println!("cargo:rustc-link-lib=delayimp");
        println!("cargo:rustc-link-arg-bin=frameforge=/DELAYLOAD:DirectML.dll");
    }
    #[cfg(target_os = "windows")]
    {
        let ico = std::path::Path::new("../src-tauri/icons/icon.ico");
        if ico.is_file() {
            let mut res = winresource::WindowsResource::new();
            res.set_icon(ico.to_str().unwrap_or("../src-tauri/icons/icon.ico"));
            res.set("ProductName", "FrameForge");
            res.set("FileDescription", "FrameForge Dataset Workstation");
            if let Err(err) = res.compile() {
                println!("cargo:warning=Failed to embed Windows icon: {err}");
            }
        }
    }
}
