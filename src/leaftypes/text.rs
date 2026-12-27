//! Text read through bert-base-uncased's WordPieces, whose rows every `Text` field of a model shares.
//!
//! A text is split into 30,522 WordPieces (`assets/wordpiece.json`, embedded when the crate is built). Each distinct
//! token weighs its count times how rare the field's training texts make it, and the text is embedded as the weighted
//! sum of its tokens' rows, through a linear layer of the field's own. The rows are one table that every `Text` field
//! of the model reads.

use anyhow::{Context, Result, anyhow};
use arrow::datatypes::DataType as Arrow;
use burn::tensor::Tensor;
use itertools::Itertools;
use rand::RngCore;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;
use tokenizers::{EncodeOptions, Tokenizer};

use super::contract::{self, FieldBuilder, Fingerprint, Head, Kind};
use super::helpers::digest::Digest;
use super::helpers::drift::{self, Drift};
use super::{
    Cell, Cells, Column, Encoded, Floats, Init, LinearLayer, NoTensors, OnHost, Rows, Skipped, TableLayer, VectorLayer,
};
use crate::settings::{JsonSchema, Validate};

/// Text, read through bert-base-uncased's WordPieces.
pub struct Text;

/// How many WordPieces there are: the rows of the table every `Text` field shares.
const TOKENS: usize = 30_522;

/// The table every `Text` field shares, as a saved model names it.
const TABLE: &str = "wordpiece";

/// bert-base-uncased's tokenizer, as `scripts/wordpiece.py` wrote it from all-MiniLM-L6-v2's.
static TOKENIZER: LazyLock<Result<Tokenizer, String>> = LazyLock::new(|| {
    let read = tokenizers::from_bytes(include_bytes!("../../assets/wordpiece.json"));
    read.map_err(|error| error.to_string())
});

fn tokenizer() -> Result<&'static Tokenizer> {
    TOKENIZER.as_ref().map_err(|error| anyhow!("the embedded WordPiece tokenizer could not be read: {error}"))
}

/// The WordPieces of a text by their numbers, in order, without those that BERT marks a text's start and end with.
fn split(text: &str) -> Result<Vec<u32>> {
    let mut tokens = Vec::new();
    let split = tokenizer()?.encode_into(text, &EncodeOptions::no_specials(), &mut tokens);
    split.map_err(|error| anyhow!("could not split a text into WordPieces: {error}"))?;
    Ok(tokens.iter().map(|token| token.id()).collect())
}

/// Each distinct WordPiece of a text, in the order of their numbers, and how often it occurs.
fn counted(pieces: &[u32]) -> impl Iterator<Item = (u32, usize)> {
    pieces.iter().copied().sorted_unstable().dedup_with_count().map(|(count, token)| (token, count))
}

/// How rare a token is, as scikit-learn's smoothed inverse document frequency:
/// `ln((1 + texts) / (1 + texts holding it)) + 1`.
fn idf(documents: u64, frequency: u64) -> f64 {
    ((1 + documents) as f64 / (1 + frequency) as f64).ln() + 1.0
}

/// Text, read through bert-base-uncased's WordPieces, in one table that every Text field shares.
///
/// A text splits into the 30,522 WordPieces that all-MiniLM-L6-v2 reads: in lower case, without
/// accents, at spaces and punctuation, then into the longest pieces the vocabulary holds. Each
/// distinct token weighs its count in the text times ``ln((1 + texts) / (1 + texts holding it)) + 1``
/// over the field's training texts, and a text's weights are scaled to unit length. Tokens no
/// training text of the field held are left out, and a text without any other reads as a learned
/// vector of its own. A text is the weighted sum of its tokens' rows, through a linear layer of the
/// field's own. Blank text, empty or only spaces, is missing, as a null is. Text cannot be predicted.
#[derive(Default, Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
pub struct Settings {}

impl Kind for Text {
    type Settings = Settings;
    type Learned = Learned;
    type Field = Field;

    const WANTS: &'static str = "text";

    fn accepts(column: &Arrow) -> bool {
        match column {
            Arrow::Dictionary(_, values) => Self::accepts(values),
            column => matches!(column, Arrow::Utf8 | Arrow::LargeUtf8 | Arrow::Utf8View | Arrow::Null),
        }
    }

    fn arrow(_: &Settings) -> Arrow {
        Arrow::Utf8
    }

    /// Threads share the texts: splitting them is most of a profile's work.
    fn learn(_: &Settings, learned: &mut Learned, column: &Column) -> Result<Skipped> {
        let texts = column.texts(0)?;
        let (blanks, texts): (Vec<&str>, Vec<&str>) = texts.iter().flatten().partition(|text| blank(text));
        let split = texts.par_iter().map(|text| split(text)).collect::<Result<Vec<_>>>()?;
        for (token, count) in split.iter().flat_map(|pieces| counted(pieces)) {
            let (texts, terms) = learned.tokens.entry(token).or_default();
            *texts += 1;
            *terms += count as u64;
        }
        learned.documents += texts.len() as u64;
        learned.lengths.update(&split.iter().map(|pieces| pieces.len() as f64).collect::<Vec<_>>());
        Ok(Skipped { nulls: blanks.len() as u64, ..Skipped::default() })
    }

    fn bind(_: Settings, learned: Learned, builder: &mut FieldBuilder) -> Result<Field> {
        let mut weights = vec![0.0; TOKENS];
        for (token, (texts, _)) in learned.tokens {
            let weight = weights.get_mut(token as usize);
            *weight.with_context(|| format!("token {token} is not one of the {TOKENS} WordPieces"))? =
                idf(learned.documents, texts);
        }
        let (width, layers) = (builder.width, &mut builder.layers);
        Ok(Field {
            idf: weights,
            table: layers.shared(TABLE, TOKENS, width, Init::Normal(1.0)),
            project: layers.linear("project", width, width),
            unknown: layers.vector("unknown", width, Init::Constant(0.0)),
        })
    }
}

/// What a profile learned of a field of text. The occurrences of tokens and the lengths of texts are its fingerprint.
#[derive(Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Learned {
    /// How many texts there were.
    documents: u64,
    /// How many of them held each token, which weighs it, and how often it occurred.
    tokens: BTreeMap<u32, (u64, u64)>,
    /// How many tokens each text held.
    lengths: Digest,
}

impl Fingerprint for Learned {
    fn merge(&mut self, other: Self) {
        self.documents += other.documents;
        for (token, (more_texts, more_terms)) in other.tokens {
            let (texts, terms) = self.tokens.entry(token).or_default();
            *texts += more_texts;
            *terms += more_terms;
        }
        self.lengths.merge(&other.lengths);
    }

    /// How far the shares of tokens moved, or the lengths of texts, whichever is more.
    fn drift(&self, current: &Self) -> Option<Drift> {
        let all: BTreeSet<&u32> = self.tokens.keys().chain(current.tokens.keys()).collect();
        let terms = |side: &Self| -> Vec<u64> {
            all.iter().map(|token| side.tokens.get(token).map_or(0, |(_, terms)| *terms)).collect()
        };
        let tokens = drift::counts(&terms(self), &terms(current));
        Drift::most([("tokens", tokens), ("lengths", drift::numbers(&self.lengths, &current.lengths))])
    }
}

/// Whether text is empty or only spaces, which reads as missing.
fn blank(text: &str) -> bool {
    text.trim().is_empty()
}

crate::tensors! {
    /// What each text reads as.
    pub struct Input {
        /// The rows of its known tokens in the table every `Text` field shares, and what each weighs.
        tokens: Rows,
        /// 1 for a text without a known token.
        unknown: Floats,
    }
}

/// A text field, ready to read, bound to how rare its training texts made each token.
pub struct Field {
    /// How much each token weighs where it occurs once: 0 for tokens no training text held.
    idf: Vec<f64>,
    /// A vector for each token, which every `Text` field shares.
    table: TableLayer,
    /// The field's own linear layer over the sum of its tokens' vectors.
    project: LinearLayer,
    /// The vector of a text without a known token.
    unknown: VectorLayer,
}

impl Field {
    /// The known tokens of a text, each with its weight, all of them scaled to unit length.
    fn weigh(&self, text: &str) -> Result<Vec<(i64, f32)>> {
        let weigh = |(token, count): (u32, usize)| (i64::from(token), count as f64 * self.idf[token as usize]);
        let weights: Vec<(i64, f64)> = counted(&split(text)?).map(weigh).filter(|(_, weight)| *weight > 0.0).collect();
        let length = weights.iter().map(|(_, weight)| weight * weight).sum::<f64>().sqrt();
        Ok(weights.into_iter().map(|(token, weight)| (token, (weight / length) as f32)).collect())
    }
}

impl contract::Field for Field {
    type Input = Input;

    fn encode(&self, column: &Column, _: Option<&mut dyn RngCore>) -> Result<Encoded<Input<OnHost>>> {
        let (mut bounds, mut tokens) = (vec![0], Vec::new());
        let cell = |text: &str| {
            if blank(text) {
                return Ok(Cell::Missing);
            }
            let known = self.weigh(text)?;
            tokens.extend(&known);
            bounds.push(tokens.len() as u32);
            Ok(Cell::Known(f32::from(u8::from(known.is_empty()))))
        };
        let unknown = column.texts(0)?.iter().flatten().map(cell).collect::<Result<Vec<_>>>()?;
        let unknown = Encoded::sort(unknown);
        let (rows, weights) = tokens.into_iter().unzip();
        let tokens = Rows::many(&self.table, rows, bounds).weighted(weights);
        Ok(unknown.map(|unknown| Input { tokens, unknown: Floats::one(unknown) }))
    }

    /// The weighted sum of the rows of a text's tokens through the field's linear layer, plus the
    /// vector of a text without a known token.
    fn embed(&self, cells: &Cells, Input { tokens, unknown }: Input) -> Result<Tensor<2>> {
        let pooled = cells.look(&self.table, &tokens)?;
        Ok(cells.linear(&self.project, pooled)? + unknown * cells.vector(&self.unknown)?)
    }
}

impl Head for Field {
    const PREDICTS: bool = false;

    type Truth = NoTensors;
}

#[cfg(test)]
mod tests {
    use super::contract::Field as _;
    use super::*;
    use arrow::array::{ArrayRef, StringArray};
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// The WordPieces tokenizers' Python binding at 1.0.0 split texts into, and the weights this type
    /// gives them, as `tests/fixtures/wordpiece.py` wrote them.
    const FIXTURE: &str = include_str!("../../tests/fixtures/wordpiece.json");

    fn strings(values: &Value) -> Vec<&str> {
        values.as_array().unwrap().iter().map(|text| text.as_str().unwrap()).collect()
    }

    fn texts(values: &Value) -> [ArrayRef; 1] {
        [Arc::new(StringArray::from(strings(values)))]
    }

    /// What a profile of these texts learns, and how many of them are missing.
    fn learned(values: &Value) -> (Learned, u64) {
        let mut learned = Learned::default();
        let skipped = Text::learn(&Settings {}, &mut learned, &Column::new("/text", &texts(values))).unwrap();
        (learned, skipped.nulls)
    }

    fn field(learned: Learned) -> Field {
        Text::bind(Settings {}, learned, &mut FieldBuilder::new(4)).unwrap()
    }

    #[test]
    fn tokens_and_weights_are_those_of_tokenizers_python_binding() {
        let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
        let mut all = strings(&fixture["train"]);
        all.extend(strings(&fixture["predict"]));
        for (text, expected) in all.iter().zip(fixture["tokens"].as_array().unwrap()) {
            let theirs: Vec<u32> = serde_json::from_value(expected.clone()).unwrap();
            assert_eq!(split(text).unwrap(), theirs, "the WordPieces of {text:?}");
        }

        let (learned, blanks) = learned(&fixture["train"]);
        let texts_read = strings(&fixture["train"]).len() as u64;
        assert_eq!(learned.documents, texts_read - blanks, "blank text is no document");
        let expected: Vec<(u32, u64)> = serde_json::from_value(fixture["held"].clone()).unwrap();
        let held: Vec<(u32, u64)> = learned.tokens.iter().map(|(&token, &(texts, _))| (token, texts)).collect();
        assert_eq!(held, expected, "the texts holding each token");

        let encoded = field(learned).encode(&Column::new("/text", &texts(&fixture["predict"])), None).unwrap();
        let covered = encoded.cells.clone().unwrap();
        let Rows { rows, bounds: Some(bounds), weights: Some(weights), .. } = &encoded.content.tokens else {
            panic!("a text has many rows, each with its weight")
        };
        let unknown = &encoded.content.unknown.values;
        let mut compared = 0;
        for (cell, expected) in fixture["weights"].as_array().unwrap().iter().enumerate() {
            // Blank text is missing: it has no weights, and the content leaves it out.
            if expected.is_null() {
                assert!(encoded.nulls.contains(&(cell as u32)), "blank text {cell} reads as null");
                continue;
            }
            let text = covered.iter().position(|&at| at == cell as u32).unwrap();
            let span = bounds.run(text);
            let theirs: Vec<(i64, f64)> = serde_json::from_value(expected.clone()).unwrap();
            let rows_expected: Vec<i64> = theirs.iter().map(|(row, _)| *row).collect();
            assert_eq!(rows[span.clone()], rows_expected[..], "the tokens of text {text}");
            assert_eq!(unknown[text] == 1.0, theirs.is_empty(), "whether text {text} is unknown");
            for (ours, (_, theirs)) in weights[span].iter().zip(&theirs) {
                assert!((f64::from(*ours) - theirs).abs() < 1e-6, "text {text}: {ours} against {theirs}");
                compared += 1;
            }
        }
        assert!(compared > 20, "{compared} weights compared");
    }

    #[test]
    fn a_profile_counts_texts_tokens_and_lengths_and_merges_them() {
        let (mut learned, blanks) = learned(&json!(["cats and cats", " ", "and"]));
        let [cats, and] = ["cats", "and"].map(|word| split(word).unwrap()[0]);
        assert_eq!((learned.documents, blanks), (2, 1));
        assert_eq!((learned.tokens[&cats], learned.tokens[&and]), ((1, 2), (2, 2)));
        learned.merge(self::learned(&json!(["and"])).0);
        assert_eq!((learned.documents, learned.tokens[&and]), (3, (3, 3)));
        assert_eq!(learned.lengths.quantile(&[0.0, 1.0]), [Some(1.0), Some(3.0)]);
        assert_eq!(learned.drift(&learned).unwrap().score, 0.0);
    }

    #[test]
    fn text_takes_no_options() {
        for options in [json!({"max_features": 100}), json!({"ngrams": 2}), json!({"stop_words": "english"})] {
            let error = crate::settings::parse::<Settings>(options.as_object().unwrap()).err().unwrap();
            assert!(error.to_string().contains("unknown field"), "{error}");
        }
    }

    #[test]
    fn text_without_training_data_reads_as_unknown() {
        let texts = texts(&json!(["anything at all", "and more"]));
        let encoded = field(learned(&json!([])).0).encode(&Column::new("/text", &texts), None).unwrap();
        assert_eq!(encoded.content.unknown.values, [1.0, 1.0]);
    }

    #[test]
    fn blank_text_reads_as_null_and_is_no_training_text() {
        let (learned, blanks) = learned(&json!(["a cat", "", " \t\n"]));
        assert_eq!((learned.documents, blanks), (1, 2));
        let texts = texts(&json!(["", "a cat", "   "]));
        let encoded = field(learned).encode(&Column::new("/text", &texts), None).unwrap();
        assert_eq!((encoded.cells, encoded.nulls), (Some(vec![1]), vec![0, 2]));
        assert_eq!(encoded.content.unknown.values, [0.0]);
    }
}
