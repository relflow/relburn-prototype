//! Training controls: several devices, accumulation, resuming, and what a pass reads.
// Its models read the shop's customers, whose fields are Numbers, Categories and Booleans.
mod common;

use burn::tensor::Device;
use common::{customers, declaration, source};
use relflow::data::load::SampleSize;
use relflow::model::Model;
use relflow::model::fit::{Checkpoint, Fit, Keep, Mode, SplitSamples};
use relflow::model::train::{Listener, Report};
use relflow::nn::adam::AdamSettings;
use std::path::Path;

fn model() -> Model {
    let mut model = Model::new(declaration()).unwrap();
    model.adopt(model.profile(&source(customers(300, 0)), SampleSize::All, 1).unwrap(), 1).unwrap();
    model
}

fn train(model: &mut Model, rows: usize, fit: &Fit) -> Vec<Report> {
    model.fit(&source(customers(rows, 1)), None, fit, &mut ()).unwrap()
}

/// Largest difference between two lists of weights.
fn gap(left: &Model, right: &Model) -> f32 {
    let (left, right) = (left.ready().unwrap().values.concat(), right.ready().unwrap().values.concat());
    assert_eq!(left.len(), right.len());
    left.iter().zip(&right).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
fn several_devices_give_what_one_device_gives_accumulating_their_batches() {
    let rule = AdamSettings { learning_rate: 3e-3, ..AdamSettings::default() };
    for (devices, accumulate) in [(2, 1), (3, 2)] {
        let base = Fit { epochs: 2, batch_size: 16, optimizer: rule, seed: 3, ..Fit::default() };
        let replicas = vec![Device::flex(); devices - 1];
        let (mut spread, mut alone) = (model(), model());
        let shared = train(&mut spread, 400, &Fit { replicas, accumulate: Some(accumulate), ..base.clone() });
        let single = train(&mut alone, 400, &Fit { accumulate: Some(devices * accumulate), ..base });
        assert_eq!(shared.last().unwrap().steps, single.last().unwrap().steps);
        assert_eq!(shared.last().unwrap().steps, 2 * 400usize.div_ceil(16 * devices * accumulate));
        let gap = gap(&spread, &alone);
        println!("{devices} devices accumulating {accumulate}: largest weight difference {gap:e}");
        assert!(gap < 1e-5, "{gap}");
        for (one, other) in shared.iter().zip(&single) {
            assert!((one.loss - other.loss).abs() < 1e-5, "{} {}", one.loss, other.loss);
        }
    }
}

#[test]
fn accumulating_batches_steps_less_often_and_learns_otherwise() {
    let rule = AdamSettings { learning_rate: 3e-3, ..AdamSettings::default() };
    let base = Fit { epochs: 1, batch_size: 16, optimizer: rule, seed: 3, ..Fit::default() };
    let (mut one, mut two) = (model(), model());
    let single = train(&mut one, 200, &base);
    let double = train(&mut two, 200, &Fit { accumulate: Some(2), ..base });
    assert_eq!((single[0].steps, double[0].steps), (13, 7));
    assert_eq!(single[0].rows, double[0].rows);
    assert!(gap(&one, &two) > 1e-4);
}

/// Hears which files a run is saved to.
#[derive(Default)]
struct Saved(Vec<String>);

impl Listener for Saved {
    fn saved(&mut self, path: &Path) -> anyhow::Result<()> {
        self.0.push(path.file_name().unwrap().to_string_lossy().into_owned());
        Ok(())
    }
}

/// A run saved in `folder`.
fn saved_in(folder: &Path) -> Checkpoint {
    Checkpoint { path: Some(folder.to_path_buf()), ..Checkpoint::default() }
}

/// A run cut at `cut` steps and resumed from its checkpoint, against the same run uncut.
fn resumed(cut: usize, fit: Fit) -> (f32, Vec<Report>, Vec<Report>) {
    resumed_as(cut, fit.clone(), fit)
}

/// A run cut at `cut` steps and resumed from its checkpoint with `again`, against the same run uncut.
fn resumed_as(cut: usize, fit: Fit, again: Fit) -> (f32, Vec<Report>, Vec<Report>) {
    let folder = tempfile::tempdir().unwrap();
    let mut whole = model();
    let reports = train(&mut whole, 300, &fit);
    let (mut first, mut saved) = (model(), Saved::default());
    let cut_fit = Fit { steps: Some(cut), checkpoint: saved_in(folder.path()), ..fit.clone() };
    first.fit(&source(customers(300, 1)), None, &cut_fit, &mut saved).unwrap();
    assert!(saved.0.iter().all(|name| name == "last.rf") && !saved.0.is_empty(), "{:?}", saved.0);
    let mut resumed = Model::new(declaration()).unwrap();
    let checkpoint = Checkpoint { resume: true, ..saved_in(folder.path()) };
    let later = train(&mut resumed, 300, &Fit { checkpoint, ..again });
    (gap(&whole, &resumed), reports, later)
}

/// A run that found how many rows to train at once resumes with them: given its batch and no `accumulate`, a
/// resumed run adds up as many batches a step as its checkpoint's run did, of as many rows. Given `accumulate`,
/// its batch is the rows trained at once, as in the run it resumes.
#[test]
fn a_resumed_run_trains_as_many_rows_at_once_as_its_checkpoint_s_run_did() {
    let rule = AdamSettings { learning_rate: 3e-3, average: 0.9, ..AdamSettings::default() };
    let found = Fit {
        epochs: 2,
        steps: Some(20),
        batch_size: 8,
        accumulate: Some(2),
        optimizer: rule,
        seed: 7,
        ..Fit::default()
    };
    for asked in [Fit { batch_size: 16, accumulate: None, ..found.clone() }, found.clone()] {
        let (gap, whole, later) = resumed_as(13, found.clone(), asked);
        assert!(gap < 1e-4, "{gap}");
        let (end, again) = (whole.last().unwrap(), later.last().unwrap());
        assert_eq!((end.epoch, end.steps, end.rows), (again.epoch, again.steps, again.rows));
    }
    // Given another `accumulate`, the batches differ from the checkpoint's, and the run says so.
    let folder = tempfile::tempdir().unwrap();
    train(&mut model(), 100, &Fit { steps: Some(3), checkpoint: saved_in(folder.path()), ..found.clone() });
    let checkpoint = Checkpoint { resume: true, ..saved_in(folder.path()) };
    let other = Fit { accumulate: Some(1), checkpoint, ..found };
    let error = model().fit(&source(customers(100, 1)), None, &other, &mut ()).unwrap_err().to_string();
    assert!(error.contains("same seed"), "{error}");
}

#[test]
fn a_resumed_run_carries_on_as_if_it_had_never_stopped() {
    let rule = AdamSettings { learning_rate: 3e-3, average: 0.9, ..AdamSettings::default() };
    let fit = Fit { epochs: 3, steps: Some(40), batch_size: 16, optimizer: rule, seed: 7, ..Fit::default() };
    // 300 rows make 19 batches an epoch: cut inside the second epoch, and at the end of the first.
    for cut in [25, 19] {
        let (gap, whole, later) = resumed(cut, fit.clone());
        println!("resumed after {cut} of 40 steps: largest weight difference {gap:e}");
        assert!(gap < 1e-4, "{gap}");
        let (end, again) = (whole.last().unwrap(), later.last().unwrap());
        assert_eq!((end.epoch, end.steps, end.rows), (again.epoch, again.steps, again.rows));
        assert!((end.loss - again.loss).abs() < 1e-4, "{} {}", end.loss, again.loss);
    }
}

#[test]
fn a_run_resumes_only_with_the_settings_that_ordered_its_batches() {
    let folder = tempfile::tempdir().unwrap();
    // Resuming starts afresh where there is nothing to carry on from.
    let checkpoint = Checkpoint { every: Some(2), resume: true, ..saved_in(folder.path()) };
    let fit = Fit { epochs: 1, steps: Some(3), batch_size: 16, checkpoint, ..Fit::default() };
    train(&mut model(), 100, &fit);
    let other = Fit { seed: 9, ..fit };
    let error = model().fit(&source(customers(100, 1)), None, &other, &mut ()).unwrap_err().to_string();
    assert!(error.contains("same seed"), "{error}");
    // A checkpoint is also a model: the one its run would predict with.
    let (loaded, _) = Model::load(&folder.path().join("last.rf")).unwrap();
    assert!(loaded.is_ready());
}

#[test]
fn a_pass_reads_its_sample_up_to_its_size() {
    let base = Fit { epochs: 1, batch_size: 16, ..Fit::default() };
    let read = |train: SampleSize| {
        train_rows(&Fit { sample: SplitSamples { train, ..SplitSamples::default() }, ..base.clone() })
    };
    assert_eq!(read(SampleSize::All), 1000);
    // Binomial(1000, 0.3) lies within 6 standard deviations of 300.
    let sampled = read(SampleSize::Share(0.3));
    assert!((sampled as f64 - 300.0).abs() < 6.0 * (1000.0f64 * 0.3 * 0.7).sqrt(), "{sampled}");
    assert_eq!(read(SampleSize::Rows(100)), 100);
}

fn train_rows(fit: &Fit) -> usize {
    train(&mut model(), 1000, fit)[0].rows
}

#[test]
fn rollback_keeps_the_best_epoch_and_watching_what_no_epoch_reports_fails() {
    // Watching for the highest training loss picks an early epoch, whose average the run ends with.
    let mut trained = model();
    let rule = AdamSettings { learning_rate: 3e-3, ..AdamSettings::default() };
    let best_by =
        |monitor: &str, mode| Checkpoint { monitor: monitor.into(), mode, keep: Keep::Best, ..Checkpoint::default() };
    let checkpoint = best_by("loss", Some(Mode::Max));
    let fit = Fit { epochs: 3, batch_size: 32, optimizer: rule, seed: 2, checkpoint, ..Fit::default() };
    let reports = train(&mut trained, 200, &fit);
    let worst = (0..3).max_by(|&a, &b| reports[a].loss.total_cmp(&reports[b].loss)).unwrap();
    assert!(worst < 2, "{reports:?}");
    let mut shorter = model();
    train(&mut shorter, 200, &Fit { epochs: worst + 1, checkpoint: Checkpoint::default(), ..fit });
    assert!(gap(&trained, &shorter) < 1e-5);
    let missing = Fit { checkpoint: best_by("validation", None), ..Fit::default() };
    let error = model().fit(&source(customers(50, 1)), None, &missing, &mut ()).unwrap_err().to_string();
    assert!(error.contains("validate="), "{error}");
    let unknown = Fit { checkpoint: best_by("accuracy", None), ..Fit::default() };
    let rows = source(customers(50, 1));
    let error = model().fit(&rows, Some(&rows), &unknown, &mut ()).unwrap_err().to_string();
    assert!(error.contains("no epoch reports 'accuracy'"), "{error}");
}
