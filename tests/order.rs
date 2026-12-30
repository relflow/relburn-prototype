//! The order of the crate's modules, in which none needs one that comes later, and one meaning for each type name.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Every module, each after all that it uses.
const ORDER: [&str; 11] =
    ["connect", "query", "settings", "schema", "tensors", "nn", "leaftypes", "data", "model", "serve", "python"];

fn files(folder: &Path) -> Vec<PathBuf> {
    let entries = fs::read_dir(folder).unwrap().map(|entry| entry.unwrap().path());
    let found = entries.flat_map(|path| if path.is_dir() { files(&path) } else { vec![path] });
    found.filter(|path| path.extension().is_some_and(|kind| kind == "rs")).collect()
}

/// Each source file by its path in `src`, without its tests and comments, which may name anything.
fn sources() -> BTreeMap<String, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let read = |path: PathBuf| {
        let text = fs::read_to_string(&path).unwrap();
        let code = text.split("\n#[cfg(test)]\n").next().unwrap();
        let code = code.lines().map(|line| line.split("//").next().unwrap()).collect::<Vec<_>>().join("\n");
        (path.strip_prefix(&root).unwrap().to_str().unwrap().replace('\\', "/"), code)
    };
    files(&root).into_iter().map(read).collect()
}

fn module(file: &str) -> &str {
    file.split('/').next().unwrap().trim_end_matches(".rs")
}

#[test]
fn no_module_uses_a_later_one() {
    let place = |name: &str| ORDER.iter().position(|module| *module == name);
    let mut wrong = Vec::new();
    for (file, code) in sources() {
        let Some(own) = place(module(&file)) else { continue };
        for (at, _) in code.match_indices("crate::") {
            let used: String = code[at + "crate::".len()..]
                .chars()
                .take_while(|letter| letter.is_alphanumeric() || *letter == '_')
                .collect();
            if place(&used).is_some_and(|other| other > own) {
                wrong.push(format!("src/{file} uses {used}, which comes after {}", ORDER[own]));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn every_module_has_a_place_in_the_order() {
    let known = |file: &String| file == "lib.rs" || ORDER.contains(&module(file));
    let strangers: Vec<String> = sources().into_keys().filter(|file| !known(file)).collect();
    assert!(strangers.is_empty(), "give each a place in ORDER: {strangers:?}");
}

/// What every data type calls its parts, each in the file of its own type.
const PARTS: [&str; 6] = ["Settings", "Learned", "Field", "Input", "Truth", "Answer"];
/// What Python sees under the name of the type it wraps.
const WRAPPERS: [&str; 6] = ["Model", "Predictor", "Profile", "Server", "Source", "Writer"];

/// The type a line declares, if it declares one. An associated type is indented, and belongs to its trait.
fn declared(line: &str) -> Option<&str> {
    let words: Vec<&str> =
        line.split_whitespace().filter(|word| !word.starts_with("pub") && *word != "output").collect();
    let [kind, name, ..] = words[..] else { return None };
    let whole = matches!(kind, "struct" | "enum" | "trait") || kind == "type" && !line.starts_with(' ');
    let name = name.split(|letter: char| !letter.is_alphanumeric()).next()?;
    (whole && name.starts_with(char::is_uppercase)).then_some(name)
}

#[test]
fn a_type_name_is_declared_once() {
    let sources = sources();
    let mut places: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (file, code) in &sources {
        code.lines().filter_map(declared).for_each(|name| places.entry(name).or_default().push(file));
    }
    let twice = places.into_iter().filter(|(name, files)| {
        let of_types = PARTS.contains(name) && files.iter().all(|file| module(file) == "leaftypes");
        let wraps = WRAPPERS.contains(name) && files.iter().filter(|file| module(file) != "python").count() == 1;
        files.len() > 1 && !of_types && !wraps
    });
    let twice: Vec<String> = twice.map(|(name, files)| format!("{name} in {}", files.join(" and "))).collect();
    assert!(twice.is_empty(), "give each a name of its own, of two words if need be:\n{}", twice.join("\n"));
}
