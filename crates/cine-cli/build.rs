use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.join("../..").canonicalize().unwrap();
    let native_dir = repo_root.join("native");
    let src_mm = native_dir.join("src/cine_native.mm");
    let include_dir = native_dir.join("include");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed={}", src_mm.display());
    println!(
        "cargo:rerun-if-changed={}",
        include_dir.join("cine_native.h").display()
    );

    let obj_path = out_dir.join("cine_native.o");
    let lib_path = out_dir.join("libcine_native.a");

    let status = Command::new("clang++")
        .args([
            "-ObjC++",
            "-std=c++20",
            "-O3",
            "-fobjc-arc",
            "-c",
        ])
        .arg(&src_mm)
        .arg("-I")
        .arg(&include_dir)
        .args(["-I/opt/homebrew/include", "-I/opt/homebrew/opt/mlx/include"])
        .arg("-o")
        .arg(&obj_path)
        .status()
        .expect("Failed to invoke clang++ for cine_native.mm");
    assert!(status.success(), "clang++ failed compiling cine_native.mm");

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("Failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating libcine_native.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=cine_native");
    println!("cargo:rustc-link-lib=c++");

    // Link Homebrew C++ MLX runtime directly
    println!("cargo:rustc-link-search=native=/opt/homebrew/opt/mlx/lib");
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/opt/homebrew/opt/mlx/lib");

    // Link Apple native GPU & Hardware Media frameworks
    for fw in [
        "AVFoundation",
        "VideoToolbox",
        "CoreVideo",
        "CoreMedia",
        "CoreGraphics",
        "Metal",
        "IOSurface",
        "Foundation",
    ] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
}
