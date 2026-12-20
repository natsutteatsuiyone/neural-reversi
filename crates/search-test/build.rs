use std::{path::Path, process::Command};

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    // Record the source revision even when the binary runs outside the checkout.
    let Ok(output) = Command::new("git")
        .args([
            "rev-parse",
            "HEAD",
            "--git-path",
            "HEAD",
            "--git-common-dir",
            "--symbolic-full-name",
            "HEAD",
        ])
        .output()
    else {
        return;
    };
    if !output.status.success() {
        return;
    }
    let info = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<_> = info.lines().collect();
    if let [commit, head, common, reference] = lines.as_slice() {
        println!("cargo::rustc-env=SEARCH_TEST_GIT_COMMIT={commit}");
        println!("cargo::rerun-if-changed={head}");
        if *reference != "HEAD" {
            let branch = Path::new(common).join(reference);
            println!("cargo::rerun-if-changed={}", branch.display());
        }
    }
}
