//! The parser of the query language, whose grammar is in `query.pest`.

use anyhow::{Context, Result, anyhow, bail, ensure};
use pest::Parser;
use pest::error::{Error, InputLocation};
use pest::iterators::Pair;

use super::{Atom, Path, PathStep, Query, Scope, StepKind};

#[derive(pest_derive::Parser)]
#[grammar = "query/query.pest"]
struct Grammar;

/// What a query lacks, by the names of the grammar's rules.
fn named(rule: &Rule) -> String {
    match rule {
        Rule::query | Rule::path | Rule::member | Rule::name => "a name that begins with a letter",
        Rule::quoted | Rule::string => "a name in quotes, as in [\"display name\"]",
        Rule::bracket => "a bracket, such as [0], [-3:] or [*]",
        Rule::branch => "a branch and a /",
        Rule::start | Rule::stop | Rule::integer => "an integer",
        Rule::boolean => "true or false",
        Rule::every => "*",
        Rule::close => "]",
        Rule::EOI => "the end",
        rule => return format!("{rule:?}"),
    }
    .into()
}

/// Where a query goes wrong, and what was expected there.
fn refused(written: &str, error: Error<Rule>) -> anyhow::Error {
    let at = match error.location {
        InputLocation::Pos(at) | InputLocation::Span((at, _)) => at,
    };
    let place = if at == written.len() { "its end".into() } else { format!("'{}'", &written[at..]) };
    anyhow!("invalid query '{written}' at {place}: {}", error.renamed_rules(named).variant.message())
}

fn step(pair: Pair<Rule>) -> Result<PathStep> {
    let segment = pair.as_str().to_string();
    let inner = pair.into_inner().next().context("a step holds what it reads")?;
    let integer = |pair: &Pair<Rule>| -> Result<i64> {
        pair.as_str().parse().with_context(|| format!("integer {} does not fit in 64 bits", pair.as_str()))
    };
    let kind = match inner.as_rule() {
        Rule::name => StepKind::Member(inner.as_str().into()),
        Rule::string => StepKind::Literal(Atom::Text(serde_json::from_str(inner.as_str())?)),
        Rule::integer => StepKind::Literal(Atom::Integer(integer(&inner)?)),
        Rule::boolean => StepKind::Literal(Atom::Boolean(inner.as_str() == "true")),
        Rule::every => StepKind::Traverse,
        Rule::slice => {
            let (mut start, mut stop) = (None, None);
            for bound in inner.into_inner() {
                *(if bound.as_rule() == Rule::start { &mut start } else { &mut stop }) = Some(integer(&bound)?);
            }
            StepKind::Slice { start, stop }
        }
        rule => bail!("{rule:?} is no step"),
    };
    Ok(PathStep { kind, segment })
}

impl Query {
    /// Read a query: its scope, then its path, or say what is wrong with it.
    pub fn parse(written: &str) -> Result<Query> {
        let mut parsed = Grammar::parse(Rule::query, written).map_err(|error| refused(written, error))?;
        let (mut up, mut branches, mut path) = (0, Vec::new(), None);
        for part in parsed.next().context("a query was parsed")?.into_inner() {
            match part.as_rule() {
                Rule::up => up += 1,
                Rule::branch => branches.push(part.as_str().to_string()),
                Rule::path => {
                    let text = part.as_str().to_string();
                    let steps = part.into_inner().map(step).collect::<Result<_>>();
                    let steps = steps.with_context(|| format!("invalid query '{written}'"))?;
                    path = Some(Path { text, steps });
                }
                _ => {}
            }
        }
        let scope = if written.starts_with('/') { Scope::Absolute(branches) } else { Scope::Up(up) };
        Ok(Query { written: written.into(), scope, path: path.context("a query has a path")? })
    }

    /// Read a query that has to start from the record at hand.
    pub fn local(written: &str) -> Result<Path> {
        let query = Self::parse(written)?;
        ensure!(
            query.scope == Scope::Up(0),
            "invalid query '{written}': it starts from the record at hand, without '../' or '/'"
        );
        Ok(query.path)
    }

    /// Read the path to what holds a branch's records, or a model's own: one list in each record above, or one object
    /// in each row, so it goes through the elements of no list.
    pub fn single(written: &str) -> Result<Path> {
        let path = Self::local(written)?;
        if path.steps.iter().any(|step| step.kind == StepKind::Traverse) {
            bail!(
                "[*] goes through every element, which never gives one for each record above. Take a slice, such as \
                 [-10:], or leave [*] to a field"
            );
        }
        Ok(path)
    }

    /// How many branches up from the field at `address` the query starts.
    pub fn origin(&self, address: &str) -> Result<usize> {
        let names: Vec<&str> = address.trim_matches('/').split('/').collect();
        let branches = &names[..names.len() - 1];
        let written = &self.written;
        match &self.scope {
            Scope::Absolute(owner) => {
                let named =
                    branches.len() >= owner.len() && branches.iter().zip(owner).all(|(branch, name)| branch == name);
                if !named {
                    bail!(
                        "absolute source query '{written}' at '{address}' must name the current branch or an ancestor"
                    );
                }
                Ok(branches.len() - owner.len())
            }
            &Scope::Up(owner) if owner > branches.len() => bail!(
                "source query '{written}' at '{address}' ascends {owner} owner branches, but only {} ancestor branches \
                 exist; keep the source within the model root",
                branches.len()
            ),
            &Scope::Up(owner) => Ok(owner),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(name: &str) -> PathStep {
        PathStep { kind: StepKind::Member(name.into()), segment: name.into() }
    }

    fn literal(atom: Atom, segment: &str) -> PathStep {
        PathStep { kind: StepKind::Literal(atom), segment: segment.into() }
    }

    fn slice(start: Option<i64>, stop: Option<i64>, segment: &str) -> PathStep {
        PathStep { kind: StepKind::Slice { start, stop }, segment: segment.into() }
    }

    fn every() -> PathStep {
        PathStep { kind: StepKind::Traverse, segment: "[*]".into() }
    }

    fn text(text: &str) -> Atom {
        Atom::Text(text.into())
    }

    fn refusal(written: &str) -> String {
        Query::parse(written).expect_err(written).to_string()
    }

    /// relflow's `test_compile_structural_path` and `test_compile_index_and_slice`, then every kind of step.
    #[test]
    fn paths_parse_as_relflow_parses_them() {
        for (written, steps) in [
            (
                r#"customers[*].profile["display name"]"#,
                vec![
                    named("customers"),
                    every(),
                    named("profile"),
                    literal(text("display name"), r#"["display name"]"#),
                ],
            ),
            (
                "events[-10:][*].legs[0]",
                vec![
                    named("events"),
                    slice(Some(-10), None, "[-10:]"),
                    every(),
                    named("legs"),
                    literal(Atom::Integer(0), "[0]"),
                ],
            ),
            (
                r#"a_1.b2["c d"][-1][2:][:3][*][true][false][""]"#,
                vec![
                    named("a_1"),
                    named("b2"),
                    literal(text("c d"), r#"["c d"]"#),
                    literal(Atom::Integer(-1), "[-1]"),
                    slice(Some(2), None, "[2:]"),
                    slice(None, Some(3), "[:3]"),
                    every(),
                    literal(Atom::Boolean(true), "[true]"),
                    literal(Atom::Boolean(false), "[false]"),
                    literal(text(""), r#"[""]"#),
                ],
            ),
            ("a[-0]", vec![named("a"), literal(Atom::Integer(0), "[-0]")]),
            ("ab²", vec![named("ab²")]),
            ("a²b", vec![named("a²b")]),
            (r#"["a/b"]"#, vec![literal(text("a/b"), r#"["a/b"]"#)]),
            ("a[:]", vec![named("a"), slice(None, None, "[:]")]),
        ] {
            let path = Query::local(written).expect(written);
            assert_eq!(path.text, written);
            assert_eq!(path.steps, steps, "{written}");
        }
    }

    /// relflow's `test_scoped_query_retains_the_parsed_local_path`.
    #[test]
    fn scopes_parse_as_relflow_parses_them() {
        let up = Scope::Up;
        let absolute = |names: &[&str]| Scope::Absolute(names.iter().map(ToString::to_string).collect());
        for (written, scope, local) in [
            ("amount", up(0), "amount"),
            ("../amount", up(1), "amount"),
            ("../../records[-2:][*].value", up(2), "records[-2:][*].value"),
            (r#"/["a/b"]"#, absolute(&[]), r#"["a/b"]"#),
            (r#"/groups/_2/["a/b"]"#, absolute(&["groups", "_2"]), r#"["a/b"]"#),
            (r#"/groups/events/éclair["a\"/b"]"#, absolute(&["groups", "events"]), r#"éclair["a\"/b"]"#),
            ("/groups/events/flags[true]", absolute(&["groups", "events"]), "flags[true]"),
            ("../é²z", up(1), "é²z"),
        ] {
            let query = Query::parse(written).expect(written);
            assert_eq!((&query.scope, query.path.text.as_str()), (&scope, local), "{written}");
            assert_eq!(query.path, Query::local(local).expect(local));
            let address = match &scope {
                Scope::Up(_) => "/groups/events/value".to_string(),
                Scope::Absolute(names) => format!("/{}", [names.as_slice(), &["value".into()]].concat().join("/")),
            };
            query.origin(&address).expect(&address);
        }
    }

    #[test]
    fn origins_resolve_as_relflow_resolves_them() {
        for (written, address, origin) in [("/b/a", "/b/c/v", 1), ("../a", "/x/y/v", 1), ("/a", "v", 0)] {
            assert_eq!(Query::parse(written).unwrap().origin(address).unwrap(), origin, "{written} at {address}");
        }
        for (written, address, message) in [
            (
                "../../a",
                "/x/v",
                "source query '../../a' at '/x/v' ascends 2 owner branches, but only 1 ancestor branches exist; keep \
                 the source within the model root",
            ),
            ("/b/a", "/c/v", "absolute source query '/b/a' at '/c/v' must name the current branch or an ancestor"),
        ] {
            assert_eq!(Query::parse(written).unwrap().origin(address).unwrap_err().to_string(), message);
        }
    }

    /// A refusal quotes what is left of the query where it stops making sense, and says what could stand there.
    #[test]
    fn refusals_say_what_was_expected_and_where() {
        for (written, place, expected) in [
            ("", "its end", "a name that begins with a letter"),
            ("a..b", "'.b'", "a name that begins with a letter"),
            ("a[1:2:3]", "':3]'", "]"),
            ("a[x]", "'x]'", "an integer"),
            ("a b", "' b'", "the end"),
            ("/a/", "its end", "a branch and a /"),
        ] {
            let said = refusal(written);
            assert!(said.contains(&format!(" at {place}: expected")) && said.contains(expected), "{written:?}: {said}");
        }
        for written in
            ["  ", " a", "a ", "[*].value", "$.a", "a.", "a[", "a[\"x", "a['x']", "a[]", "a|b", "../", "../[1]"]
        {
            assert!(Query::parse(written).is_err(), "{written:?}");
        }
    }

    /// Names are what Rust calls letters, digits and `_`: all that relflow takes, and a few it refuses.
    #[test]
    fn names_hold_letters_and_digits_of_any_script() {
        for name in ["éclair", "x²", "x٣", "ǅx", "ª", "हिन", "éⅫz", "Ⅻ"] {
            assert_eq!(Query::local(name).expect(name).steps, [named(name)], "{name}");
        }
        for written in ["²", "٣x", "x\u{301}", "a-b"] {
            assert!(Query::parse(written).is_err(), "{written}");
        }
    }

    #[test]
    fn local_paths_refuse_a_scope() {
        for written in ["../a", "/a", "/b/a"] {
            assert!(Query::local(written).unwrap_err().to_string().contains("starts from the record at hand"));
        }
    }

    /// Where relflow reads what Rust does not hold (the spec's questions 6 and 7): an integer past 64 bits and a
    /// string with a lone surrogate are refused.
    #[test]
    fn integers_past_64_bits_and_lone_surrogates_are_refused() {
        let smallest = Query::local("a[-9223372036854775808]").unwrap();
        assert_eq!(smallest.steps[1].kind, StepKind::Literal(Atom::Integer(i64::MIN)));
        for written in ["a[9223372036854775808]", "a[1:99999999999999999999]", r#"a["\ud800"]"#] {
            assert!(Query::parse(written).is_err(), "{written}");
        }
        let paired = Query::local(r#"a["\ud83d\ude00"]"#).unwrap();
        assert_eq!(paired.steps[1].kind, StepKind::Literal(text("😀")));
    }
}
