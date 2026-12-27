//! The mixers of a list whose records are one token each, against relflow 0.7's own.

use burn::tensor::Device;
use relflow::nn::mixer::{self, Lists, Site};
use relflow::nn::ops;
use relflow::nn::weights::{Builder, Weights};
use relflow::schema::BranchShape;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Tokens and weights of relflow's layers and what they made of them, which `tests/python/test_series.py` wrote.
const FIXTURE: &str = include_str!("fixtures/series.json");

#[derive(Deserialize)]
struct Fixture {
    width: usize,
    heads: usize,
    expand: usize,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    kind: String,
    #[serde(default)]
    causal: bool,
    #[serde(default)]
    layers: usize,
    weights: BTreeMap<String, Vec<f32>>,
    tokens: Vec<Vec<Vec<f32>>>,
    present: Vec<Vec<bool>>,
    out: Vec<Vec<Vec<f32>>>,
}

#[test]
fn series_mix_as_relflows_do() {
    let Fixture { width, heads, expand, cases } = serde_json::from_str(FIXTURE).unwrap();
    let mut mixers = 0;
    for case in cases.iter().filter(|case| case.kind != "pool") {
        let Case { kind, causal, layers, weights, tokens, present, out } = case;
        let site = Site { width, heads, expand, capacity: 7, dropout: 0.0, causal: *causal };
        let mut builder = Builder::default();
        let mixer = serde_json::from_value(kind.as_str().into()).unwrap();
        let shape = BranchShape { mixer, layers: Some(*layers), ..BranchShape::default() };
        let mix = mixer::build(&shape, &site, &mut builder).unwrap();
        let values = builder.specs.iter().map(|spec| weights[&spec.parts[0].name].clone()).collect();
        // The tokens there are, each at its place in its list.
        let (mut bounds, mut steps, mut x, mut want) = (vec![0], Vec::new(), Vec::new(), Vec::new());
        for ((tokens, present), out) in tokens.iter().zip(present).zip(out) {
            for (step, _) in present.iter().enumerate().filter(|(_, there)| **there) {
                steps.push(step as u32);
                x.extend_from_slice(&tokens[step]);
                want.extend_from_slice(&out[step]);
            }
            bounds.push(steps.len() as u32);
        }
        let steps = Arc::new(steps);
        let fill = Arc::new(vec![1.0; tokens.len()]);
        let positions = Arc::new(steps.iter().map(|&step| step as f32).collect());
        let lists = Lists { bounds: bounds.into(), positions, fill, steps: Some(steps) };
        let weights = Weights::new(&values, &Device::flex());
        let got = mix.run(&weights, ops::floats(x, width, &weights.device), &lists).unwrap();
        let got = got.into_data().try_to_vec::<f32>().unwrap();
        let gap = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        // relflow's convolution norms by an epsilon of 1.2e-7 where every norm here has 1e-5.
        assert!(got.len() == want.len() && gap < 3e-5, "{kind}, causal {causal}: off by {gap}");
        mixers += 1;
    }
    assert_eq!(mixers, 4);
}
