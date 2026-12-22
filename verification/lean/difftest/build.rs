use std::path::{Path, PathBuf};

#[allow(dead_code)]
#[path = "../../../crates/reversi-core/build.rs"]
mod engine_build;

const CORE: &str = "../../../crates/reversi-core";

fn read_core(rel: &str) -> String {
    let path = format!("{CORE}/{rel}");
    println!("cargo::rerun-if-changed={path}");
    std::fs::read_to_string(path).unwrap().replace("\r\n", "\n")
}

fn slice_fn<'a>(source: &'a str, start: &str, end_fn: Option<&str>) -> &'a str {
    let begin = source.find(start).unwrap();
    let anchor = end_fn.map_or(begin, |m| begin + source[begin..].find(m).unwrap());
    let end = anchor + source[anchor..].find("\n}\n").unwrap() + 3;
    &source[begin..end]
}

fn write_out(out: &Path, name: &str, contents: impl AsRef<[u8]>) {
    std::fs::write(out.join(name), contents).unwrap();
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(feature, values(\"probcut-trace\"))");
    println!("cargo::rerun-if-changed={CORE}/build.rs");
    println!("cargo::rerun-if-changed={CORE}/src/eval/pattern_table_data.rs");
    println!("cargo::rerun-if-env-changed=CARGO_CFG_TARGET_ARCH");
    println!("cargo::rerun-if-env-changed=CARGO_CFG_TARGET_FEATURE");
    engine_build::generate_tables();

    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());

    let rows = read_core("src/search/root_move.rs");
    let midgame = read_core("src/search/midgame.rs");
    let row = slice_fn(&rows, "pub struct RootMove {", Some("impl RootMove {"));
    let window = slice_fn(&midgame, "fn aspiration_window(", None);
    write_out(&out, "midgame_window_source.rs", format!("{row}\n{window}"));

    let pvs_lmr = read_core("src/search/midgame/pvs/lmr.rs");
    let lmr = slice_fn(
        &pvs_lmr,
        "pub const LMR_MIN_DEPTH:",
        Some("\nfn lmr_max_reduction("),
    );
    write_out(&out, "lmr_source.rs", lmr);
    let pvs_abdada = read_core("src/search/endgame/pvs/abdada.rs");
    let guess = slice_fn(&pvs_abdada, "fn unique_even_disc_score(", None);
    write_out(&out, "speculation_guess_source.rs", guess);

    let endgame = read_core("src/search/endgame.rs");
    let leaf_depth = endgame
        .lines()
        .find(|line| line.starts_with("pub const DEPTH_TO_NWS:"))
        .unwrap();
    let max_nws_empties = endgame
        .lines()
        .find(|line| line.starts_with("const MAX_NWS_EMPTIES:"))
        .unwrap();
    write_out(
        &out,
        "nws_depth_source.rs",
        format!("{leaf_depth}\n{max_nws_empties}"),
    );
    let small_moves = read_core("src/search/endgame/small_move_list.rs");
    let (_, definitions) = small_moves
        .split_once("use crate::square::Square;\n")
        .unwrap();
    let (generation_and_iter, _) = definitions
        .split_once("    #[inline(always)]\n    fn iter_mut(")
        .unwrap();
    write_out(
        &out,
        "small_move_generation_source.rs",
        format!("{generation_and_iter}}}\n"),
    );
    let pvs_pre_leaf = read_core("src/search/endgame/pvs/pre_leaf.rs");
    let capacity = pvs_pre_leaf
        .lines()
        .find(|line| line.starts_with("const MAX_PRE_LEAF_MOVES:"))
        .unwrap();
    let selection = slice_fn(
        &pvs_pre_leaf,
        "#[derive(Clone, Copy)]\nstruct PreLeafMove {",
        Some("fn take_best_pre_leaf("),
    );
    write_out(
        &out,
        "pre_leaf_source.rs",
        format!(
            "mod endgame {{ use crate::search::Depth; {leaf_depth} }}\n{capacity}\n{selection}"
        ),
    );
    let delta = endgame
        .lines()
        .find(|l| l.starts_with("const ASPIRATION_DELTA:"))
        .unwrap();
    let asp = slice_fn(&endgame, "fn aspiration_search(", None);
    write_out(
        &out,
        "endgame_aspiration_source.rs",
        format!("{delta}\n{asp}"),
    );

    let large_pages = read_core("src/util/large_pages.rs");
    let (_, windows) = large_pages.split_once("#[cfg(windows)]\n").unwrap();
    let (windows, _) = windows.split_once("#[cfg(target_os = \"linux\")]").unwrap();
    write_out(&out, "windows_large_pages.rs", windows);

    let move_list = read_core("src/move_list.rs");
    let (_, move_list) = move_list
        .split_once("mod iterator;\nmod move_array;\nmod ordering;\n")
        .unwrap();
    let (before, after) = move_list
        .split_once("pub(crate) use ordering::{TT_MOVE_VALUE, fast_move_value};\n")
        .unwrap();
    let (after, _) = after.split_once("\n#[cfg(test)]\nmod tests;").unwrap();
    let iterator = std::fs::canonicalize(format!("{CORE}/src/move_list/iterator.rs")).unwrap();
    let array = std::fs::canonicalize(format!("{CORE}/src/move_list/move_array.rs")).unwrap();
    let move_list_src = format!(
        "#[path = {iterator:?}]\nmod iterator;\n#[path = {array:?}]\nmod move_array;\n{before}{after}"
    );
    write_out(&out, "move_list_source.rs", move_list_src);

    let tt = read_core("src/transposition_table.rs");
    let first = tt
        .find("/// Size of each cluster in the transposition table.")
        .unwrap();
    let (slot, _) = tt[first..]
        .split_once("\n#[cfg(test)]\nimpl TTEntry {")
        .unwrap();
    let (before, after) = slot
        .split_once(
            "// SAFETY: an all-zero `TTEntry` represents an empty entry.\nunsafe impl Zeroable for TTEntry {}\n",
        )
        .unwrap();
    write_out(&out, "tt_slot_source.rs", format!("{before}{after}"));

    let placement = read_core("src/search/threading/placement.rs");
    let cpu = slice_fn(&placement, "#[derive(Clone, Copy)]\nstruct Cpu {", None);
    let fill_order = slice_fn(&placement, "fn fill_order(", None);
    write_out(&out, "placement_source.rs", format!("{cpu}\n{fill_order}"));

    let stability = read_core("src/stability.rs");
    let first = stability.find("use crate::{").unwrap();
    let (production, _) = stability[first..].split_once("\n#[cfg(test)]").unwrap();
    write_out(&out, "stability_source.rs", production);
}
