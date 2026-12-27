//! A model's weights as one list, so that optimizing, averaging and saving them never walk a tree of layers.
//!
//! While a network is put together, each layer asks a [`Builder`] for its weights and keeps their handles ([`Id`]). To
//! compute, it hands them to [`Weights`], which hold the values on a device. So one network can run with several sets of
//! weights at once: one on each card, or the averages beside those that train.

use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, DispatchTensor, Gradients, Tensor};
use hashbrown::HashMap;
use ndarray::{ArrayD, ArrayViewD, Slice};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use crate::nn::read;
use crate::tensors::Init;

/// One named tensor as a saved model holds it.
#[derive(Clone, Debug)]
pub struct WeightPart {
    pub name: String,
    pub shape: Vec<usize>,
    pub init: Init,
}

/// One weight as the network computes with it: its parts laid end to end.
///
/// Fields that run as one batch share a weight, but a saved model names each field's part. How
/// fields are batched is therefore free to change without breaking saved models.
#[derive(Clone, Debug)]
pub struct Spec {
    pub parts: Vec<WeightPart>,
    pub shape: Vec<usize>,
    /// Whether weight decay applies.
    pub decay: bool,
}

/// Handle of a weight: its position among the network's, and the shape in which layers compute with it.
#[derive(Clone, Copy, Debug)]
pub struct Id<const D: usize> {
    at: usize,
    shape: [usize; D],
}

/// Collects the weights of a network while it is put together.
#[derive(Debug, Default)]
pub struct Builder {
    pub specs: Vec<Spec>,
    path: String,
    /// The spec of each shared table, by name.
    shared: HashMap<String, usize>,
}

impl Builder {
    /// Add a weight called `name` within the current path.
    pub fn add<const D: usize>(&mut self, name: &str, shape: [usize; D], init: Init, decay: bool) -> Id<D> {
        let part = WeightPart { name: self.name(name), shape: shape.to_vec(), init };
        self.stack(vec![part], shape, decay)
    }

    /// Add a weight that is broadcast along rows, such as a bias. It does not decay. Layers compute with it in `E`
    /// dimensions, ones before its own. So a card can merge adding a bias with the product before it, which a reshape
    /// between the two would keep apart.
    pub fn broadcast<const D: usize, const E: usize>(&mut self, name: &str, shape: [usize; D], init: Init) -> Id<E> {
        let part = WeightPart { name: self.name(name), shape: shape.to_vec(), init };
        let mut whole = [1; E];
        whole[E - D..].copy_from_slice(&shape);
        self.stack(vec![part], whole, false)
    }

    /// Add a weight made of parts laid end to end. Their names are complete paths.
    pub fn stack<const D: usize>(&mut self, parts: Vec<WeightPart>, shape: [usize; D], decay: bool) -> Id<D> {
        debug_assert_eq!(parts.iter().map(WeightPart::size).sum::<usize>(), shape.iter().product::<usize>());
        self.specs.push(Spec { parts, shape: shape.to_vec(), decay });
        Id { at: self.specs.len() - 1, shape }
    }

    /// The table called `name` that fields share: added when the first of them asks for it, and saved
    /// under `name` alone. It does not decay.
    ///
    /// # Errors
    /// If a field asked for it before with another shape.
    pub fn share(&mut self, name: &str, shape: [usize; 2], init: Init) -> Result<Id<2>> {
        if let Some(&at) = self.shared.get(name) {
            let had = &self.specs[at].shape;
            ensure!(
                had[..] == shape[..],
                "fields share the table '{name}' as {had:?} and as {shape:?}. Give it one shape"
            );
            return Ok(Id { at, shape });
        }
        let id = self.stack(vec![WeightPart { name: name.into(), shape: shape.to_vec(), init }], shape, false);
        self.shared.insert(name.into(), id.at);
        Ok(id)
    }

    /// Name everything `build` adds under `name`.
    pub fn within<T>(&mut self, name: &str, build: impl FnOnce(&mut Self) -> T) -> T {
        let length = self.path.len();
        self.path.push_str(name);
        self.path.push('.');
        let built = build(self);
        self.path.truncate(length);
        built
    }

    /// The complete path of a weight called `name` here.
    pub fn name(&self, name: &str) -> String {
        format!("{}{name}", self.path)
    }
}

/// The values of every weight on the host, in the order of their specs.
pub type Values = Vec<Vec<f32>>;

/// Weights by the names a saved model gives them, with their shapes and values.
pub type Named = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

impl WeightPart {
    /// How many values it has.
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// Starting values for this part, drawn from `rng`.
    pub fn start(&self, rng: &mut StdRng) -> Vec<f32> {
        self.init.fill(self.size(), rng)
    }
}

/// Starting values for a list of weights.
pub fn start(specs: &[Spec], seed: u64) -> Values {
    let mut rng = StdRng::seed_from_u64(seed);
    specs.iter().map(|spec| spec.parts.iter().flat_map(|part| part.start(&mut rng)).collect()).collect()
}

/// Every part, with the position of its weight among `specs` and where its values lie in that.
pub fn ranges(specs: &[Spec]) -> impl Iterator<Item = (usize, Range<usize>, &WeightPart)> {
    specs.iter().enumerate().flat_map(|(weight, spec)| {
        spec.parts.iter().scan(0, move |end, part| {
            let start = std::mem::replace(end, *end + part.size());
            Some((weight, start..*end, part))
        })
    })
}

/// Every part with its values, as a saved model lists them.
pub fn parts<'a>(specs: &'a [Spec], values: &'a Values) -> impl Iterator<Item = (&'a WeightPart, &'a [f32])> {
    ranges(specs).map(|(weight, range, part)| (part, &values[weight][range]))
}

/// Every part by name, with its shape and values.
pub fn named(specs: &[Spec], values: &Values) -> Named {
    parts(specs, values).map(|(part, values)| (part.name.clone(), (part.shape.clone(), values.to_vec()))).collect()
}

/// Where the part called `name` is, as [`ranges`] tells it.
pub(crate) fn locate<'a>(specs: &'a [Spec], name: &str) -> Result<(usize, Range<usize>, &'a WeightPart)> {
    ranges(specs).find(|(.., part)| part.name == name).with_context(|| format!("there is no weight '{name}'"))
}

/// Values for `specs`, which differ from `before` only in parts that grew, as a vocabulary's tables grow when it makes
/// room. A part keeps its values, in the leading corner of a part that grew along any axis, and the rest of a grown part
/// comes from `fresh`, given the part and its size. A part new to `specs` comes from `fresh` alone.
pub fn regrow(
    before: &[Spec],
    values: &Values,
    specs: &[Spec],
    mut fresh: impl FnMut(&WeightPart, usize) -> Result<Vec<f32>>,
) -> Result<Values> {
    let old: HashMap<&str, _> = parts(before, values).map(|(part, data)| (part.name.as_str(), (part, data))).collect();
    let mut grow = |part: &WeightPart| match old.get(part.name.as_str()) {
        None => fresh(part, part.size()),
        Some((was, data)) if was.shape == part.shape => Ok(data.to_vec()),
        Some((was, data)) => {
            ensure!(
                was.shape.len() == part.shape.len() && was.shape.iter().zip(&part.shape).all(|(was, is)| was <= is),
                "weight '{}' cannot change from shape {:?} to {:?}. Only room for more rows grows",
                part.name,
                was.shape,
                part.shape
            );
            let mut grown = ArrayD::from_shape_vec(part.shape.as_slice(), fresh(part, part.size())?)?;
            let corner = |axis: ndarray::AxisDescription| Slice::from(..was.shape[axis.axis.index()]);
            grown.slice_each_axis_mut(corner).assign(&ArrayViewD::from_shape(was.shape.as_slice(), data)?);
            Ok(grown.into_raw_vec_and_offset().0)
        }
    };
    let weight = |spec: &Spec| Ok(spec.parts.iter().map(&mut grow).collect::<Result<Vec<_>>>()?.concat());
    specs.iter().map(weight).collect()
}

/// Weights on a device, ready to compute with. A clone shares their memory.
#[derive(Clone)]
pub struct Weights {
    pub device: Device,
    /// The values of each, end to end, as an optimizer moves them.
    list: Vec<Tensor<1>>,
    /// Each in the shape layers compute with. It is made at its first use, and collects the gradient of all.
    shaped: Arc<Vec<OnceLock<DispatchTensor>>>,
}

impl Weights {
    /// Move values to a device. On an autodiff device each weight collects a gradient.
    pub fn new(values: &Values, device: &Device) -> Self {
        let mut weights = Self { device: device.clone(), list: Vec::new(), shaped: Arc::default() };
        weights.change(|_| values.iter().map(|values| on(device, values)).collect());
        weights
    }

    pub fn get<const D: usize>(&self, id: Id<D>) -> Tensor<D> {
        let shaped = self.shaped[id.at].get_or_init(|| {
            let weight = self.list[id.at].clone().reshape(id.shape);
            if self.device.is_autodiff() { weight.autodiff().require_grad() } else { weight }.into_dispatch()
        });
        Tensor::from_dispatch(shaped.clone())
    }

    /// A table by its name in a saved model, without a gradient, to look at.
    pub(crate) fn table(&self, specs: &[Spec], name: &str) -> Result<Tensor<2>> {
        let (weight, range, part) = locate(specs, name)?;
        Ok(self.list[weight].clone().slice([range]).reshape([part.shape[0], part.shape[1]]))
    }

    /// Replace all weights at once, in order. Nothing else refers to the tensors handed over, so they can change in
    /// place.
    pub fn change(&mut self, change: impl FnOnce(Vec<Tensor<1>>) -> Vec<Tensor<1>>) {
        self.shaped = Arc::default();
        self.list = change(std::mem::take(&mut self.list));
        self.shaped = Arc::new(self.list.iter().map(|_| OnceLock::new()).collect());
    }

    /// Take the gradient of every weight out of `grads`, end to end, on the device it was computed on.
    pub fn grads(&self, grads: &mut Gradients) -> Vec<Option<Tensor<1>>> {
        let mut flat = |weight: &OnceLock<DispatchTensor>| {
            let grad = Tensor::<1>::from_dispatch(weight.get()?.clone()).grad_remove(grads)?;
            let size = grad.shape().num_elements();
            Some(grad.reshape([size]))
        };
        self.shaped.iter().map(&mut flat).collect()
    }

    /// How many weights there are.
    pub fn len(&self) -> usize {
        self.list.len()
    }

    /// Whether there is no weight at all.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Copy one weight back to the host.
    ///
    /// # Errors
    /// If the device failed in the work behind the weight, as when the card ran out of memory ([`read::failed`]).
    pub fn value(&self, weight: usize) -> Result<Vec<f32>> {
        read::values(self.list[weight].clone())
    }

    /// Copy every weight back to the host.
    ///
    /// # Errors
    /// As [`Weights::value`].
    pub fn values(&self) -> Result<Values> {
        self.list.iter().cloned().map(read::values).collect()
    }
}

/// `values` on `device`, without a gradient.
fn on(device: &Device, values: &[f32]) -> Tensor<1> {
    Tensor::from_floats(values, &device.clone().inner())
}

/// A gradient or a loss on another device, by way of the host. Burn's own copy between cards goes the same way, and
/// panics where the work that made the tensor failed.
pub fn moved(tensor: Tensor<1>, device: &Device) -> Result<Tensor<1>> {
    Ok(if tensor.device() == *device { tensor } else { Tensor::from_data(read::data(tensor)?, device) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn specs() -> (Vec<Spec>, Id<2>) {
        let mut builder = Builder::default();
        builder.within("a", |builder| builder.add("bias", [3], Init::Constant(2.0), false));
        let part =
            |name: &str, rows: usize| WeightPart { name: name.into(), shape: vec![rows, 2], init: Init::Normal(1.0) };
        let table = builder.stack(vec![part("/x.label", 2), part("/y.label", 1)], [3, 2], false);
        (builder.specs, table)
    }

    #[test]
    fn parts_that_grew_keep_their_values_in_their_leading_corner() {
        let spec = |rows: usize, outputs: usize| {
            let table = WeightPart { name: "/x.label".into(), shape: vec![rows, 2], init: Init::Constant(7.0) };
            let head = WeightPart { name: "/y.head".into(), shape: vec![3, outputs], init: Init::Constant(-1.0) };
            vec![
                Spec { parts: vec![table], shape: vec![rows, 2], decay: false },
                Spec { parts: vec![head], shape: vec![3, outputs], decay: true },
            ]
        };
        let (before, after) = (spec(1, 2), spec(3, 4));
        let values = vec![vec![1.0, 2.0], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]];
        let mut rng = StdRng::seed_from_u64(0);
        let grown = regrow(&before, &values, &after, |part, _| Ok(part.start(&mut rng))).unwrap();
        assert_eq!(grown[0], [1.0, 2.0, 7.0, 7.0, 7.0, 7.0]);
        assert_eq!(grown[1], [1.0, 2.0, -1.0, -1.0, 3.0, 4.0, -1.0, -1.0, 5.0, 6.0, -1.0, -1.0]);
        let zeros = regrow(&before, &values, &after, |_, size| Ok(vec![0.0; size])).unwrap();
        assert_eq!(zeros[0], [1.0, 2.0, 0.0, 0.0, 0.0, 0.0]);
        let same = regrow(&before, &values, &before, |_, _| unreachable!("nothing grew")).unwrap();
        assert_eq!(same, values);
        let shrunk = regrow(&after, &grown, &before, |_, size| Ok(vec![0.0; size])).unwrap_err().to_string();
        assert!(shrunk.contains("cannot change"), "{shrunk}");
    }

    /// To a card and back, weights keep their values. What a card could not make does not move, and says why.
    #[cfg(feature = "cuda")]
    #[test]
    fn weights_move_between_devices() {
        let values = start(&specs().0, 1);
        let (host, card) = (Device::flex(), Device::cuda(0));
        assert_eq!(Weights::new(&values, &card.clone().autodiff()).values().unwrap(), values);
        // Half the card in one buffer is more than CubeCL allocates at once.
        let half = crate::nn::gpu::held(&card).unwrap().capacity as usize / 2 / size_of::<f32>();
        let refused = Tensor::<1>::random([half], burn::tensor::Distribution::Default, &card).sum();
        let error = moved(refused, &host).unwrap_err();
        assert!(error.downcast_ref::<read::OutOfMemory>().is_some(), "{error:#}");
    }

    #[test]
    fn parts_are_saved_by_name() {
        let (specs, table) = specs();
        let values = start(&specs, 1);
        let listed: Vec<_> = parts(&specs, &values).map(|(part, data)| (part.name.clone(), data.len())).collect();
        assert_eq!(listed, vec![("a.bias".into(), 3), ("/x.label".into(), 4), ("/y.label".into(), 2)]);
        let weights = Weights::new(&values, &Device::flex());
        assert_eq!(weights.get(table).dims(), [3, 2]);
        assert_eq!(weights.values().unwrap(), values);
    }
}
