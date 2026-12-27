//! What a data type computes with: the cells of one or more fields, and the weights it asked for.
//!
//! A type asks for its weights once, when a field is bound, through [`Layers`](crate::tensors::Layers). Each layer
//! comes with a handle of its kind, a [`TableLayer`], a [`LinearLayer`] or a [`VectorLayer`], which the field keeps.
//! Fields that are alike run as one batch. Their cells are one flat run cut by field, and each layer holds every
//! field's weights side by side. The three ways to read a weight here ([`Cells::linear`], [`Cells::look`] and
//! [`Cells::vector`]) take a handle and give each cell its own field's, so a type is written as if it had a single
//! field.

use anyhow::{Context, Result, bail, ensure};
use burn::tensor::{DType, Device, Tensor, TensorData};
use std::collections::HashMap;
use std::sync::Arc;

use crate::nn::ops;
use crate::nn::weights::{Builder, Id, WeightPart, Weights};
pub use crate::tensors::Init;
use crate::tensors::{
    Bounds, Classes, Content, Floats, Host, Layer, LinearLayer, Rows, TableLayer, VectorLayer, Wides,
};

/// Where the weights of one layer are, for every field of a bundle.
#[derive(Debug)]
enum Slot {
    Linear { weight: Id<3>, bias: Option<Id<3>> },
    Table(Id<2>),
}

/// The layers of fields that run as one batch, by name.
#[derive(Debug, Default)]
pub struct Bundle(HashMap<String, Slot>);

impl Bundle {
    /// Allocate layers for `fields`, each given by the path its weights are saved under.
    pub fn new(builder: &mut Builder, fields: &[(String, Vec<Layer>)]) -> Result<Self> {
        let mut bundle = Bundle::default();
        let Some((lead, layers)) = fields.first() else { return Ok(bundle) };
        for (path, others) in fields {
            ensure!(
                layers.iter().map(Layer::shape).eq(others.iter().map(Layer::shape)),
                "'{lead}' and '{path}' run as one batch but ask for different layers: {layers:?} and {others:?}"
            );
        }
        let count = fields.len();
        for (at, layer) in layers.iter().enumerate() {
            let parts = fields.iter().map(|(path, layers)| parts(&layers[at], path)).collect::<Result<Vec<_>>>()?;
            // One weight of the layer, or its other one, for every field.
            let every = |weight: usize| parts.iter().map(|parts| parts[weight].clone()).collect::<Vec<_>>();
            let slot = match layer {
                Layer::Linear { inputs, outputs, bias, .. } => Slot::Linear {
                    weight: builder.stack(every(0), [count, *inputs, outputs.count()], true),
                    bias: bias.is_some().then(|| builder.stack(every(1), [count, 1, outputs.count()], false)),
                },
                Layer::Table { name, rows, width, init, shared: true } => {
                    Slot::Table(builder.share(name, [rows.count(), *width], init.clone())?)
                }
                Layer::Table { width, .. } => {
                    let rows = parts.iter().map(|parts| parts[0].shape[0]).sum();
                    Slot::Table(builder.stack(every(0), [rows, *width], false))
                }
            };
            let twice = bundle.0.insert(layer.name().to_string(), slot);
            ensure!(twice.is_none(), "'{lead}' declares the layer '{}' twice. Rename one of them", layer.name());
        }
        Ok(bundle)
    }
}

/// The weights of a layer for the field whose weights are saved under `path`.
fn parts(layer: &Layer, path: &str) -> Result<Vec<WeightPart>> {
    let name = format!("{path}.{}", layer.name());
    let part = |name: String, shape: &[usize], init: &Init| {
        let part = WeightPart { name, shape: shape.to_vec(), init: init.clone() };
        if let Init::Values(values) = init {
            ensure!(
                values.len() == part.size(),
                "layer '{}' starts from {} values but holds {}. Give it one value per weight",
                part.name,
                values.len(),
                part.size()
            );
        }
        Ok(part)
    };
    match layer {
        Layer::Linear { inputs, outputs, weight, bias, .. } => {
            let weight = part(format!("{name}.weight"), &[*inputs, outputs.count()], weight);
            let bias = bias.iter().map(|bias| part(format!("{name}.bias"), &[outputs.count()], bias));
            std::iter::once(weight).chain(bias).collect()
        }
        Layer::Table { rows, width, init, .. } => Ok(vec![part(name, &[rows.count(), *width], init)?]),
    }
}

/// The rows of a table that each cell reads, where the network can look them up.
#[derive(Clone, Debug)]
pub struct Reads {
    rows: Arc<Vec<i64>>,
    bounds: Option<Bounds>,
    /// `[rows, 1]`.
    weights: Option<Tensor<2>>,
}

impl Reads {
    /// A mark of 1 at each number that a cell holds, and 0 at the others of `size`: `[cells, size]`.
    pub fn marks(&self, size: usize, device: &Device) -> Tensor<2> {
        let ones = Bounds::even(self.rows.len(), 1);
        let bounds = self.bounds.as_ref().unwrap_or(&ones);
        let mut marks = vec![0.0; bounds.len() * size];
        for (cell, &number) in bounds.run_ids().zip(self.rows.iter()) {
            marks[cell * size + number as usize] = 1.0;
        }
        ops::floats(marks, size, device)
    }
}

/// One tensor of a batch's content where the network can read it.
#[derive(Clone, Debug)]
pub enum Loaded {
    Floats(Tensor<2>),
    Wides(Tensor<2>),
    Classes(Arc<Vec<i64>>),
    Rows(Reads),
}

/// Content of the cells of one batch of fields, by name.
#[derive(Clone, Debug, Default)]
pub struct Contents(Vec<(String, Loaded)>);

impl Contents {
    /// Move encoded content to a device.
    pub fn new(content: Content, device: &Device) -> Self {
        let load = |host| match host {
            Host::Floats(Floats { width, values }) => Loaded::Floats(ops::floats(values, width, device)),
            Host::Wides(Wides { width, values }) => {
                let data = TensorData::new(values.clone(), [values.len() / width.max(1), width]);
                let kind = if device.supports_dtype(DType::F64) { DType::F64 } else { DType::F32 };
                Loaded::Wides(Tensor::from_data(data, (device, kind)))
            }
            Host::Classes(Classes(classes)) => Loaded::Classes(Arc::new(classes)),
            Host::Rows(Rows { rows, bounds, weights, .. }) => Loaded::Rows(Reads {
                rows: Arc::new(rows),
                bounds,
                weights: weights.map(|weights| ops::floats(weights, 1, device)),
            }),
        };
        Contents(content.tensors.into_iter().map(|(name, host)| (name, load(host))).collect())
    }

    /// Whether there is a tensor called `name`.
    pub(crate) fn holds(&self, name: &str) -> bool {
        self.0.iter().any(|(own, _)| own == name)
    }

    /// The tensor called `name`.
    pub(crate) fn get(&self, name: &str) -> Result<&Loaded> {
        let found = self.0.iter().find(|(own, _)| own == name).map(|(_, loaded)| loaded);
        found.with_context(|| {
            let names: Vec<_> = self.0.iter().map(|(name, _)| name.as_str()).collect();
            format!("there is no content '{name}'. Encoding made: {}", names.join(", "))
        })
    }
}

/// The cells of one batch of fields, and the weights of their layers.
pub struct Cells<'a> {
    pub weights: &'a Weights,
    pub bundle: &'a Bundle,
    /// Cells of field `f`: `bounds[f]..bounds[f + 1]`.
    pub bounds: &'a Bounds,
    pub contents: &'a Contents,
}

impl Cells<'_> {
    /// Cells in the batch.
    pub fn len(&self) -> usize {
        self.bounds.total()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn device(&self) -> &Device {
        &self.weights.device
    }

    /// The row of `table` that each cell reads, `[cells, width]`. A cell with many gets their sum, weighted if they
    /// are.
    pub fn look(&self, table: &TableLayer, reads: &Reads) -> Result<Tensor<2>> {
        let name = table.name();
        let Some(Slot::Table(values)) = self.bundle.0.get(name) else {
            bail!("the field has no table '{name}'. Its handle came from the builder of another field");
        };
        let table = self.weights.get(*values);
        if reads.rows.is_empty() {
            // Such as sets of which none holds a label.
            return Ok(ops::zeros(self.len(), table.dims()[1], self.device()));
        }
        let found = ops::take(table, &reads.rows);
        let found = match &reads.weights {
            Some(weights) => found * weights.clone(),
            None => found,
        };
        Ok(match &reads.bounds {
            Some(bounds) => ops::sum_lists(found, bounds),
            None => found,
        })
    }

    /// `x @ weight + bias` through `layer`, with the weights of each cell's field.
    pub fn linear(&self, layer: &LinearLayer, x: Tensor<2>) -> Result<Tensor<2>> {
        let name = layer.name();
        let Some(Slot::Linear { weight, bias }) = self.bundle.0.get(name) else {
            bail!("the field has no linear layer '{name}'. Its handle came from the builder of another field");
        };
        let weight = self.weights.get(*weight);
        let ([rows, width], [_, inputs, _]) = (x.dims(), weight.dims());
        ensure!(
            rows == self.len() && width == inputs,
            "linear layer '{name}' takes [{}, {inputs}], got [{rows}, {width}]",
            self.len()
        );
        let bias = bias.map(|bias| self.weights.get(bias));
        Ok(ops::linear_by_field(x, weight, bias, self.bounds))
    }

    /// The `vector` of each cell's field, `[cells, width]`: every field has one row of the table.
    pub fn vector(&self, vector: &VectorLayer) -> Result<Tensor<2>> {
        let rows = self.bounds.run_ids().map(|field| field as i64).collect();
        self.look(&vector.0, &Reads { rows: Arc::new(rows), bounds: None, weights: None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::weights::start;
    use crate::tensors::{Init, Layers, Rooms, Size, starts};

    #[test]
    fn every_cell_gets_its_own_fields_weights() {
        let field = |rows: usize, scale: f32| {
            let mut layers = Layers::default();
            let label = layers.table_with("label", rows, 2, Init::Constant(scale));
            let up = layers.linear_with("up", 1, 2, Init::Constant(scale), Some(Init::Constant(0.5)));
            let shift = layers.vector("shift", 2, Init::Constant(-scale));
            (layers.sized(Rooms::default()), (label, up, shift))
        };
        let ((a, (label, up, shift)), (b, _)) = (field(3, 1.0), field(2, 10.0));
        let mut builder = Builder::default();
        let fields = [("/a".to_string(), a), ("/b".to_string(), b)];
        let bundle = Bundle::new(&mut builder, &fields).unwrap();
        let layers = fields.map(|(_, layers)| layers);
        // A vector is a table of one row.
        assert_eq!(starts(&layers), [("label".to_string(), vec![0, 3]), ("shift".to_string(), vec![0, 1])]);
        assert_eq!(builder.specs[0].parts[1].name, "/b.label");
        let weights = Weights::new(&start(&builder.specs, 0), &Device::flex());
        let contents = Contents::default();
        let cells = Cells { weights: &weights, bundle: &bundle, bounds: &vec![0, 2, 3].into(), contents: &contents };
        let read = |tensor: Tensor<2>| tensor.into_data().try_to_vec::<f32>().unwrap();
        let reads = Reads { rows: Arc::new(vec![2, 0, 4]), bounds: None, weights: None };
        assert_eq!(read(cells.look(&label, &reads).unwrap()), vec![1.0, 1.0, 1.0, 1.0, 10.0, 10.0]);
        assert_eq!(read(cells.vector(&shift).unwrap()), vec![-1.0, -1.0, -1.0, -1.0, -10.0, -10.0]);
        let x = ops::floats(vec![1.0, 2.0, 3.0], 1, &Device::flex());
        assert_eq!(read(cells.linear(&up, x).unwrap()), vec![1.5, 1.5, 2.5, 2.5, 30.5, 30.5]);
        // A handle of layers the field did not return.
        let elsewhere = Layers::default().table("other", 1, 2);
        assert!(cells.look(&elsewhere, &reads).unwrap_err().to_string().contains("no table 'other'"));
    }

    #[test]
    fn sizes_that_follow_the_room_are_settled_when_built() {
        let mut layers = Layers::default();
        layers.table("label", Size::Room, 4);
        layers.linear("label_out", 4, Size::Room);
        layers.vector("unknown", 4, Init::Constant(0.0));
        layers.shared("word", Size::Room, 4, Init::Constant(0.0));
        let sized = layers.sized(Rooms { own: 7, shared: 9 });
        assert!(matches!(sized[0], Layer::Table { rows: Size::Fixed(7), width: 4, .. }), "{sized:?}");
        assert!(matches!(sized[1], Layer::Linear { inputs: 4, outputs: Size::Fixed(7), .. }), "{sized:?}");
        assert!(matches!(sized[3], Layer::Table { rows: Size::Fixed(9), width: 4, shared: true, .. }), "{sized:?}");
        assert_eq!((layers.growing().count(), layers.lexicon()), (3, Some("word")));
        // A table's rows tell no fields apart, but its width does.
        let mut fixed = Layers::default();
        fixed.table("label", 3, 4);
        assert_eq!(fixed.shapes()[0], layers.shapes()[0]);
        let mut wide = Layers::default();
        wide.table("label", Size::Room, 5);
        assert_ne!(wide.shapes()[0], layers.shapes()[0]);
    }

    #[test]
    fn a_shared_table_is_held_once_and_read_without_offsets() {
        let field = |rows: usize| {
            let mut layers = Layers::default();
            let words = layers.shared("words", rows, 2, Init::Constant(1.0));
            layers.table_with("label", 2, 2, Init::Constant(5.0));
            (layers.sized(Rooms::default()), words)
        };
        let ((a, words), (b, _)) = (field(4), field(4));
        let mut builder = Builder::default();
        let fields = [("/a".to_string(), a), ("/b".to_string(), b)];
        let bundle = Bundle::new(&mut builder, &fields).unwrap();
        // Another batch of fields asks for the same table, and gets it.
        let (c, _) = field(4);
        let other = Bundle::new(&mut builder, &[("/c".to_string(), c)]).unwrap();
        let names: Vec<Vec<&str>> =
            builder.specs.iter().map(|spec| spec.parts.iter().map(|part| part.name.as_str()).collect()).collect();
        assert_eq!(names, vec![vec!["words"], vec!["/a.label", "/b.label"], vec!["/c.label"]]);
        let (Some(Slot::Table(one)), Some(Slot::Table(two))) = (bundle.0.get("words"), other.0.get("words")) else {
            panic!("both batches read a table called words");
        };
        assert_eq!(format!("{one:?}"), format!("{two:?}"));
        // Rows of a shared table are not offset by field; those of a field's own table are.
        let layers = fields.map(|(_, layers)| layers);
        assert_eq!(starts(&layers), vec![("label".to_string(), vec![0, 2])]);
        let weights = Weights::new(&start(&builder.specs, 0), &Device::flex());
        let contents = Contents::default();
        let cells = Cells { weights: &weights, bundle: &bundle, bounds: &vec![0, 1, 2].into(), contents: &contents };
        let read = |tensor: Tensor<2>| tensor.into_data().try_to_vec::<f32>().unwrap();
        let reads = Reads { rows: Arc::new(vec![3, 3]), bounds: None, weights: None };
        assert_eq!(read(cells.look(&words, &reads).unwrap()), vec![1.0; 4]);
        // A field that asks for it with another shape is refused.
        let (d, _) = field(5);
        let error = Bundle::new(&mut builder, &[("/d".to_string(), d)]).unwrap_err().to_string();
        assert!(error.contains("share the table 'words' as [4, 2] and as [5, 2]"), "{error}");
    }

    #[test]
    fn fields_of_one_batch_must_agree_on_layers() {
        let field = |inputs| {
            let mut layers = Layers::default();
            layers.linear("up", inputs, 4);
            layers.sized(Rooms::default())
        };
        let error = Bundle::new(&mut Builder::default(), &[("/a".into(), field(2)), ("/b".into(), field(3))]);
        let error = error.unwrap_err().to_string();
        assert!(error.contains("'/a' and '/b' run as one batch but ask for different layers"), "{error}");
    }
}
