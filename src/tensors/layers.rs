//! The weights a data type asks for: how each starts, how large it is, and the handle that reads it.

use rand::Rng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

/// How a weight starts.
#[derive(Clone, Debug, PartialEq)]
pub enum Init {
    Constant(f32),
    /// Normal around zero with this standard deviation.
    Normal(f32),
    /// Uniform between minus and plus this bound.
    Uniform(f32),
    /// Exactly these values.
    Values(Vec<f32>),
}

impl Init {
    /// What a linear layer with this many inputs starts from.
    pub fn fan(inputs: usize) -> Self {
        Init::Uniform(1.0 / (inputs.max(1) as f32).sqrt())
    }

    pub(crate) fn fill(&self, count: usize, rng: &mut StdRng) -> Vec<f32> {
        match self {
            Init::Constant(value) => vec![*value; count],
            Init::Normal(scale) => (0..count).map(|_| scale * rng.sample::<f32, _>(StandardNormal)).collect(),
            Init::Uniform(bound) => {
                let range = rand_distr::Uniform::new_inclusive(-bound, *bound).expect("a finite bound");
                (0..count).map(|_| range.sample(rng)).collect()
            }
            Init::Values(values) => values.clone(),
        }
    }
}

/// A layer that a field asks for through [`Layers`]. A saved model names its weights after the field and `name`.
#[derive(Clone, Debug, PartialEq)]
pub enum Layer {
    /// `x @ weight + bias`. Read it with `Cells::linear`.
    Linear { name: String, inputs: usize, outputs: Size, weight: Init, bias: Option<Init> },
    /// A vector per index. Read it with `Cells::look`. Its rows may differ between fields. A `shared` one is one table
    /// for every field that names it, of any type, anywhere in the model: it is saved once, under its name, and its rows
    /// are not offset by field.
    Table { name: String, rows: Size, width: usize, init: Init, shared: bool },
}

impl Layer {
    pub fn name(&self) -> &str {
        let (Layer::Linear { name, .. } | Layer::Table { name, .. }) = self;
        name
    }

    /// Whether it is a table that fields share.
    pub(crate) fn shared(&self) -> bool {
        matches!(self, Layer::Table { shared: true, .. })
    }

    /// How many outputs or rows it has.
    fn size(&self) -> Size {
        let (Layer::Linear { outputs: size, .. } | Layer::Table { rows: size, .. }) = self;
        *size
    }

    /// The layer without what fields that run as one batch may differ in: a table's rows, and how weights start, which
    /// each field's part keeps for itself.
    pub(crate) fn shape(&self) -> Self {
        let (mut shape, any) = (self.clone(), Init::Constant(0.0));
        match &mut shape {
            Layer::Linear { weight, bias, .. } => (*weight, *bias) = (any.clone(), bias.as_ref().map(|_| any)),
            Layer::Table { shared: true, init, .. } => *init = any,
            Layer::Table { rows, init, .. } => (*rows, *init) = (Size::Room, any),
        }
        shape
    }
}

/// How many rows a table has, or outputs a linear layer has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Size {
    /// This many.
    Fixed(usize),
    /// One for every place the field's [`Vocabulary`](crate::leaftypes::Vocabulary) has room for, as many
    /// as there are when the network is built, or in a table fields share, one for every label there is
    /// room for in its [`Lexicon`](crate::leaftypes::Lexicon). Room grows while training admits labels, and
    /// the layer grows with it.
    Room,
}

impl Size {
    /// How many, once [`Layers::sized`] settled it.
    pub(crate) fn count(self) -> usize {
        match self {
            Size::Fixed(count) => count,
            Size::Room => 0,
        }
    }
}

/// What layers sized [`Size::Room`] are sized to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rooms {
    /// Places the field's vocabulary has room for.
    pub own: usize,
    /// Rows of the table it shares with other fields.
    pub shared: usize,
}

impl From<usize> for Size {
    fn from(count: usize) -> Self {
        Size::Fixed(count)
    }
}

/// The table layer called [`name`](TableLayer::name) of one field, or the shared table of that name, which
/// `Cells::look` reads. Only [`Layers`] makes one, so a table it reads is one its field asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableLayer(String);

/// The linear layer called [`name`](LinearLayer::name) of one field, which `Cells::linear` runs. Only
/// [`Layers`] makes one, so a layer it runs is one its field asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearLayer(String);

/// The table of one row that holds a vector of one field, which `Cells::vector` reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorLayer(pub(crate) TableLayer);

impl TableLayer {
    /// The name the table's weights are saved under, after the field's address.
    pub fn name(&self) -> &str {
        &self.0
    }
}

impl LinearLayer {
    /// The name the layer's weights are saved under, after the field's address.
    pub fn name(&self) -> &str {
        &self.0
    }
}

/// The weights one field asks for, each with the handle that reads it.
///
/// A field asks for them once, when it is bound, and keeps them and their handles. Names are
/// what a saved model calls the weights, after the field's address, so they must not change.
///
/// ```
/// use relflow::leaftypes::{Init, Layers, Size};
///
/// let mut layers = Layers::default();
/// let label = layers.table_with("label", Size::Room, 16, Init::Constant(0.0));
/// let up = layers.linear("up", 2, 16);
/// assert_eq!((label.name(), up.name()), ("label", "up"));
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layers(Vec<Layer>);

impl Layers {
    fn ask(&mut self, layer: Layer) -> String {
        let name = layer.name().to_string();
        self.0.push(layer);
        name
    }

    /// `x @ weight + bias`, both starting as [`Init::fan`] says. Run it with `Cells::linear`.
    pub fn linear(&mut self, name: &str, inputs: usize, outputs: impl Into<Size>) -> LinearLayer {
        self.linear_with(name, inputs, outputs, Init::fan(inputs), Some(Init::fan(inputs)))
    }

    /// `x @ weight`, a linear layer without a bias, starting as [`Init::fan`] says.
    pub fn project(&mut self, name: &str, inputs: usize, outputs: impl Into<Size>) -> LinearLayer {
        self.linear_with(name, inputs, outputs, Init::fan(inputs), None)
    }

    /// A linear layer whose weight and bias, if it has one, start as given.
    pub fn linear_with(
        &mut self,
        name: &str,
        inputs: usize,
        outputs: impl Into<Size>,
        weight: Init,
        bias: Option<Init>,
    ) -> LinearLayer {
        LinearLayer(self.ask(Layer::Linear { name: name.into(), inputs, outputs: outputs.into(), weight, bias }))
    }

    /// A vector per row, each drawn from a standard normal. Read it with `Cells::look`.
    pub fn table(&mut self, name: &str, rows: impl Into<Size>, width: usize) -> TableLayer {
        self.table_with(name, rows, width, Init::Normal(1.0))
    }

    /// A vector per row, starting as `init` says.
    pub fn table_with(&mut self, name: &str, rows: impl Into<Size>, width: usize, init: Init) -> TableLayer {
        TableLayer(self.ask(Layer::Table { name: name.into(), rows: rows.into(), width, init, shared: false }))
    }

    /// One table that every field naming it reads, whatever its type and wherever it is: `rows` vectors
    /// starting as `init`, which the model holds once. Read it with `Cells::look`, whose rows then
    /// index it as they are. With [`Size::Room`] it holds the labels of the fields that read it, each
    /// distinct one once, and a field asks for one such table at most: [`Vocabulary::rows`] says where in
    /// it the field's labels are.
    ///
    /// [`Vocabulary::rows`]: crate::leaftypes::Vocabulary::rows
    pub fn shared(&mut self, name: &str, rows: impl Into<Size>, width: usize, init: Init) -> TableLayer {
        TableLayer(self.ask(Layer::Table { name: name.into(), rows: rows.into(), width, init, shared: true }))
    }

    /// One vector for the whole field, starting as `init` says. Read it with `Cells::vector`.
    pub fn vector(&mut self, name: &str, width: usize, init: Init) -> VectorLayer {
        VectorLayer(self.table_with(name, 1, width, init))
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// How many there are.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// The layers with a size that follows the room of the field's vocabulary.
    pub(crate) fn growing(&self) -> impl Iterator<Item = &Layer> {
        self.0.iter().filter(|layer| layer.size() == Size::Room)
    }

    /// The tables it shares with other fields, by name.
    pub(crate) fn shares(&self) -> impl Iterator<Item = &str> {
        self.0.iter().filter(|layer| layer.shared()).map(Layer::name)
    }

    /// The shared table with a row for every label of the fields that read it, if the field asks for one.
    pub(crate) fn lexicon(&self) -> Option<&str> {
        self.growing().find(|layer| layer.shared()).map(Layer::name)
    }

    /// Every layer, with the sizes that follow the room of the field's vocabulary set to `rooms`.
    pub fn sized(&self, rooms: Rooms) -> Vec<Layer> {
        let mut layers = self.0.clone();
        for layer in &mut layers {
            let room = if layer.shared() { rooms.shared } else { rooms.own };
            let (Layer::Linear { outputs: size, .. } | Layer::Table { rows: size, .. }) = layer;
            if *size == Size::Room {
                *size = Size::Fixed(room);
            }
        }
        layers
    }

    /// What fields of one type must share to run as one batch, layer by layer.
    pub(crate) fn shapes(&self) -> Vec<Layer> {
        self.0.iter().map(Layer::shape).collect()
    }
}

/// First row of each field within every table its group shares, by table name. The fields have the same layers, but for
/// the rows of their tables.
pub fn starts(fields: &[Vec<Layer>]) -> Vec<(String, Vec<i64>)> {
    let rows = |layer: &Layer| match layer {
        Layer::Table { rows, shared: false, .. } => Some(rows.count() as i64),
        _ => None,
    };
    let layers = fields.first().into_iter().flatten().enumerate();
    let tables = layers.filter(|(_, layer)| rows(layer).is_some()).map(|(at, layer)| {
        let starts = fields.iter().scan(0, |end, layers| {
            let start = *end;
            *end += rows(&layers[at])?;
            Some(start)
        });
        (layer.name().to_string(), starts.collect())
    });
    tables.collect()
}
