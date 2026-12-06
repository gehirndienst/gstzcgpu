// Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
// SPDX-License-Identifier: Apache-2.0

fn main() {
    let mut emitted_rpath = std::collections::HashSet::new();
    for mod_ in ["gstreamer-1.0", "gstreamer-base-1.0", "gstreamer-video-1.0"] {
        pkg_config_link(mod_, &mut emitted_rpath);
    }

    let ver = std::process::Command::new("pkg-config")
        .args(["--modversion", "gstreamer-1.0"])
        .output()
        .expect("pkg-config must be installed")
        .stdout;
    let ver = String::from_utf8_lossy(&ver).trim().to_string();
    let mut it = ver.split('.');
    let maj: u32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let min: u32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    if (maj, min) < (1, 20) {
        panic!("gstreamer >= 1.20 required, found {ver}");
    }
    println!("cargo:rustc-env=ZCGPU_GST_VERSION={ver}");
    println!("cargo:rerun-if-env-changed=ZCGPU_CUDA_HOME");

    #[cfg(feature = "cuda")]
    {
        println!("cargo:rustc-link-lib=gstcuda-1.0");
        println!("cargo:rustc-link-lib=gstallocators-1.0");
        println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
        println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
        let cuda_home =
            std::env::var("ZCGPU_CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
        println!("cargo:rustc-link-search=native={cuda_home}/lib64");
        println!("cargo:rustc-link-lib=cudart");
    }

    #[cfg(feature = "nvmm")]
    {
        println!("cargo:rustc-link-lib=nvbufsurface");
        println!("cargo:rustc-link-lib=cuda");
        println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu/nvidia");
        println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu/tegra");
        // the NVMM headers are C but the library links stdc++ on JP6.
        println!("cargo:rustc-link-lib=stdc++");
    }
}

/// `pkg-config --cflags --libs <mod>` -> cargo:rustc-link-{lib,search,arg}
fn pkg_config_link(mod_: &str, emitted_rpath: &mut std::collections::HashSet<String>) {
    let out = std::process::Command::new("pkg-config")
        .args(["--cflags", "--libs", mod_])
        .output()
        .unwrap_or_else(|e| panic!("pkg-config probe failed for {mod_}: {e}"));
    if !out.status.success() {
        panic!(
            "pkg-config probe failed for {mod_}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let flags = String::from_utf8_lossy(&out.stdout);
    let mut tokens = flags.split_whitespace();
    while let Some(flag) = tokens.next() {
        if let Some(lib) = flag.strip_prefix("-l")
            && !lib.is_empty()
        {
            println!("cargo:rustc-link-lib={lib}");
        } else if let Some(dir) = flag.strip_prefix("-L")
            && !dir.is_empty()
        {
            println!("cargo:rustc-link-search=native={dir}");
        } else if let Some(path) = flag.strip_prefix("-Wl,-rpath,") {
            if !path.is_empty() && emitted_rpath.insert(path.to_string()) {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{path}");
            }
        } else if flag == "-Wl,-rpath"
            && let Some(path) = tokens.next()
            && emitted_rpath.insert(path.to_string())
        {
            println!("cargo:rustc-link-arg=-Wl,-rpath");
            println!("cargo:rustc-link-arg={path}");
        }
    }
}
