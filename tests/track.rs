//! What training tells about each step, and what an evaluation measures.
// Its models read the shop's customers, whose fields are Numbers, Categories and Booleans.
mod common;

use common::{customers, declaration, source};
use relflow::model::Model;
use relflow::model::fit::{Checkpoint, Fit, Keep};
use relflow::model::train::TrainingStep;
use relflow::schema::rules::Split;

#[test]
fn every_step_is_told_with_its_losses() {
    let mut model = Model::new(declaration()).unwrap();
    let fit = Fit { epochs: 2, batch_size: 50, ..Fit::default() };
    let mut told = Vec::new();
    let mut hear = |step: &TrainingStep| {
        told.push((step.step, step.epoch, step.rows, step.loss()?.unwrap(), step.metrics()?));
        Ok(true)
    };
    let reports = model.fit(&source(customers(200, 1)), None, &fit, &mut hear).unwrap();
    assert_eq!(told.iter().map(|step| (step.0, step.1, step.2)).collect::<Vec<_>>(), {
        (1..=8).map(|step| (step, (step - 1) / 4, 50)).collect::<Vec<_>>()
    });
    let named = |metrics: &[(String, f64)], name: &str| metrics.iter().find(|(own, _)| own == name).unwrap().1;
    for step in &told {
        assert_eq!(named(&step.4, "loss/train"), step.3);
        for leaf in model.schema.targets() {
            let group = model.schema.leaves[leaf].address.replace('/', ".");
            assert!(named(&step.4, &format!("{group}/train.loss.state")).is_finite());
        }
    }
    // The epoch's loss is the mean of its steps', each weighted by its rows, which are equal here.
    let mean = told[..4].iter().map(|step| step.3).sum::<f64>() / 4.0;
    assert!((mean - reports[0].loss).abs() < 1e-5 * mean.abs(), "{mean} {}", reports[0].loss);
}

#[test]
fn an_evaluation_scores_the_whole_and_every_target() {
    let mut model = Model::new(declaration()).unwrap();
    let fit = Fit { epochs: 1, steps: Some(3), batch_size: 50, ..Fit::default() };
    model.fit(&source(customers(200, 1)), None, &fit, &mut ()).unwrap();
    let held = source(customers(120, 2));
    let found = model.evaluate(&held, &fit, Split::Validate).unwrap();
    assert_eq!((found.rows, found.batches), (120, 3));
    let tested = model.evaluate(&held, &fit, Split::Test).unwrap();
    assert!((found.loss - tested.loss).abs() < 1e-9 && found.metrics.len() == tested.metrics.len());
    for leaf in model.schema.targets() {
        let group = model.schema.leaves[leaf].address.replace('/', ".");
        for key in ["loss.state", "accuracy.state", "loss.content"] {
            let value = |metrics: &[(String, f64)], pass| {
                let name = format!("{group}/{pass}.{key}");
                metrics.iter().find(|(own, _)| *own == name).unwrap_or_else(|| panic!("no {name}")).1
            };
            let (one, other) = (value(&found.metrics, "validate"), value(&tested.metrics, "test"));
            assert!(one.is_finite() && one == other, "{group} {key}: {one} {other}");
        }
    }
}

#[test]
fn an_epoch_reports_what_evaluating_its_weights_measures_and_any_of_it_can_choose_the_best() {
    let mut model = Model::new(declaration()).unwrap();
    let held = source(customers(120, 2));
    let auc = ".churn/validate.auc.content";
    let best_by = |monitor: &str| Checkpoint { monitor: monitor.into(), keep: Keep::Best, ..Checkpoint::default() };
    let fit = Fit { epochs: 4, batch_size: 50, checkpoint: best_by(auc), ..Fit::default() };
    let reports = model.fit(&source(customers(200, 1)), Some(&held), &fit, &mut ()).unwrap();
    let scores: Vec<f64> = reports.iter().map(|report| report.get(auc).unwrap()).collect();
    let best = scores.iter().copied().fold(0.0, f64::max);
    assert!(scores.iter().any(|&score| score < best), "the epochs differ: {scores:?}");
    let kept = model.evaluate(&held, &fit, Split::Validate).unwrap();
    let first = reports.iter().find(|report| report.get(auc) == Some(best)).unwrap();
    assert_eq!(kept.metrics, first.metrics, "the weights kept are those of the first epoch of the highest AUROC");
    let unknown = Fit { checkpoint: best_by(".churn/validate.auroc"), ..fit };
    let refused = model.fit(&held, Some(&held), &unknown, &mut ());
    let error = refused.unwrap_err().to_string();
    assert!(error.contains("no epoch reports '.churn/validate.auroc'") && error.contains(auc), "{error}");
}
