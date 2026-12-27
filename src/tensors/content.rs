//! What data types make of values on the host, before it moves to a device.

use anyhow::{Context, Result, bail, ensure};
use std::ops::Range;

use super::{Bounds, TableLayer};

/// `width` float32 values for each cell.
#[derive(Clone, Debug, PartialEq)]
pub struct Floats {
    pub width: usize,
    pub values: Vec<f32>,
}

/// `width` float64 values for each cell, for values that float32 would round.
#[derive(Clone, Debug, PartialEq)]
pub struct Wides {
    pub width: usize,
    pub values: Vec<f64>,
}

/// One class for each cell, by its number.
#[derive(Clone, Debug, PartialEq)]
pub struct Classes(pub Vec<i64>);

/// The rows of a table that each cell reads: one, or as many as it has, whose sum it gets.
#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    /// The table. Fields that run as one batch keep their rows one after another in it, so a batch counts each
    /// field's from where they start.
    pub table: TableLayer,
    pub rows: Vec<i64>,
    /// The rows of cell `i` are `bounds[i]..bounds[i + 1]`. Each cell has one without them.
    pub bounds: Option<Bounds>,
    /// What each row weighs in its cell's sum. They count alike without them.
    pub weights: Option<Vec<f32>>,
}

impl Floats {
    /// One value for each cell.
    pub fn one(values: Vec<f32>) -> Self {
        Self { width: 1, values }
    }
}

impl Wides {
    /// One value for each cell.
    pub fn one(values: Vec<f64>) -> Self {
        Self { width: 1, values }
    }
}

impl Rows {
    /// One row of `table` for each cell.
    pub fn one(table: &TableLayer, rows: Vec<i64>) -> Self {
        Self { table: table.clone(), rows, bounds: None, weights: None }
    }

    /// Any number of rows for each cell, those of cell `i` at `bounds[i]..bounds[i + 1]`.
    pub fn many(table: &TableLayer, rows: Vec<i64>, bounds: impl Into<Bounds>) -> Self {
        Self { bounds: Some(bounds.into()), ..Self::one(table, rows) }
    }

    /// The same, each row with its weight.
    pub fn weighted(self, weights: Vec<f32>) -> Self {
        Self { weights: Some(weights), ..self }
    }
}

/// One tensor of a batch's content.
#[derive(Clone, Debug, PartialEq)]
pub enum Host {
    Floats(Floats),
    Wides(Wides),
    Classes(Classes),
    Rows(Rows),
}

/// The tensors one field's values became, by name, each with a row for every cell covered.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Content {
    pub tensors: Vec<(String, Host)>,
}

impl Content {
    /// Append the same tensors of another field, whose rows of each table begin at `start`.
    pub(crate) fn append(&mut self, other: Content, start: impl Fn(&str) -> i64) -> Result<()> {
        if self.tensors.is_empty() {
            self.tensors = other.tensors;
            return Ok(());
        }
        ensure!(self.tensors.len() == other.tensors.len(), "fields of one batch encoded different tensors");
        for ((name, held), (own, more)) in self.tensors.iter_mut().zip(other.tensors) {
            ensure!(*name == own, "fields of one batch encoded '{name}' and '{own}' in the same place");
            match (held, more) {
                (Host::Floats(held), Host::Floats(more)) if held.width == more.width => held.values.extend(more.values),
                (Host::Wides(held), Host::Wides(more)) if held.width == more.width => held.values.extend(more.values),
                (Host::Rows(held), Host::Rows(more)) if held.alike(&more) => {
                    held.append(more, start(held.table.name()))
                }
                _ => bail!(
                    "fields of one batch encoded '{name}' differently, which their layers do not show. Tell them \
                     apart in Field::alike"
                ),
            }
        }
        Ok(())
    }

    /// The rows of the cells that `kept` flags, and no others.
    pub(crate) fn filter(self, kept: &[bool]) -> Self {
        if !kept.contains(&false) {
            return self;
        }
        let cells: Vec<usize> = (0..kept.len()).filter(|&cell| kept[cell]).collect();
        let wide = |width: usize| cells.iter().map(move |cell| cell * width..(cell + 1) * width);
        let filter = |host| match host {
            Host::Floats(Floats { width, values }) => {
                Host::Floats(Floats { width, values: pick(&values, wide(width)) })
            }
            Host::Wides(Wides { width, values }) => Host::Wides(Wides { width, values: pick(&values, wide(width)) }),
            Host::Classes(Classes(classes)) => Host::Classes(Classes(pick(&classes, wide(1)))),
            Host::Rows(Rows { table, rows, bounds, weights }) => {
                let runs = || cells.iter().map(|&at| bounds.as_ref().map_or(at..at + 1, |bounds| bounds.run(at)));
                Host::Rows(Rows {
                    table,
                    rows: pick(&rows, runs()),
                    weights: weights.map(|weights| pick(&weights, runs())),
                    bounds: bounds.is_some().then(|| Bounds::from_lengths(runs().map(|run| run.len()))),
                })
            }
        };
        Self { tensors: self.tensors.into_iter().map(|(name, host)| (name, filter(host))).collect() }
    }

    /// Turn places among a training batch's own labels, which rows and classes are until the field has admitted those,
    /// into what `numbers` has for each.
    pub(crate) fn renumber(&mut self, numbers: &[i64]) -> Result<()> {
        for (name, host) in &mut self.tensors {
            let places = match host {
                Host::Rows(rows) => &mut rows.rows,
                Host::Classes(classes) => &mut classes.0,
                _ => continue,
            };
            for place in places {
                let number = numbers.get(*place as usize);
                *place = *number.with_context(|| format!("'{name}' has place {place}, beyond the batch's labels"))?;
            }
        }
        Ok(())
    }

    /// Check that every tensor has a row for each of `cells` cells.
    pub fn check(&self, cells: usize) -> Result<()> {
        for (name, host) in &self.tensors {
            let (got, want) = match host {
                Host::Floats(Floats { width, values }) => (values.len(), cells * width),
                Host::Wides(Wides { width, values }) => (values.len(), cells * width),
                Host::Classes(Classes(classes)) => (classes.len(), cells),
                Host::Rows(Rows { rows, bounds, weights, .. }) => {
                    if let Some(weights) = weights {
                        let (rows, weights) = (rows.len(), weights.len());
                        ensure!(rows == weights, "tensor '{name}' weighs {rows} rows with {weights} weights");
                    }
                    (bounds.as_ref().map_or(rows.len(), Bounds::len), cells)
                }
            };
            ensure!(got == want, "tensor '{name}' holds {got} values for {cells} cells, which need {want}");
        }
        Ok(())
    }
}

/// The values of some runs of them, one after another.
fn pick<T: Copy>(values: &[T], runs: impl Iterator<Item = Range<usize>>) -> Vec<T> {
    runs.flat_map(|run| values[run].iter().copied()).collect()
}

impl Rows {
    /// Whether the rows of two fields can be read as one batch's.
    fn alike(&self, other: &Rows) -> bool {
        self.table == other.table
            && self.bounds.is_some() == other.bounds.is_some()
            && self.weights.is_some() == other.weights.is_some()
    }

    /// The cells of another field after these, its rows counted from `start`.
    fn append(&mut self, more: Rows, start: i64) {
        self.rows.extend(more.rows.into_iter().map(|row| row + start));
        if let (Some(bounds), Some(more)) = (&mut self.bounds, &more.bounds) {
            bounds.append(more);
        }
        if let (Some(weights), Some(heavier)) = (&mut self.weights, more.weights) {
            weights.extend(heavier);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensors::{Init, Layers};

    #[test]
    fn labels_are_numbered_once_their_field_has_admitted_them() {
        let table = Layers::default().table_with("label", 4, 2, Init::Constant(0.0));
        let rows = Rows::many(&table, vec![0, 1, 1, 2], vec![0, 2, 4]);
        let tensors = vec![
            ("members".to_string(), Host::Rows(rows.clone())),
            ("label".to_string(), Host::Classes(Classes(vec![2, 0]))),
            ("count".to_string(), Host::Floats(Floats::one(vec![1.0, 2.0]))),
        ];
        let mut content = Content { tensors };
        content.renumber(&[5, 0, 3]).unwrap();
        assert_eq!(content.tensors[0].1, Host::Rows(Rows { rows: vec![5, 0, 0, 3], ..rows }));
        assert_eq!(content.tensors[1].1, Host::Classes(Classes(vec![3, 5])));
        assert_eq!(content.tensors[2].1, Host::Floats(Floats::one(vec![1.0, 2.0])));
        assert!(content.renumber(&[1]).unwrap_err().to_string().contains("beyond the batch's labels"));
    }

    #[test]
    fn filtering_keeps_what_belongs_to_the_cells_it_keeps() {
        let table = Layers::default().table("label", 9, 4);
        let many = Rows::many(&table, vec![1, 2, 3, 4, 5], vec![0, 2, 2, 5]).weighted(vec![0.1, 0.2, 0.3, 0.4, 0.5]);
        let host = [
            ("wide", Host::Floats(Floats { width: 2, values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0] })),
            ("class", Host::Classes(Classes(vec![7, 8, 9]))),
            ("one", Host::Rows(Rows::one(&table, vec![4, 5, 6]))),
            ("many", Host::Rows(many)),
        ];
        let content = Content { tensors: host.map(|(name, host)| (name.to_string(), host)).to_vec() };
        assert_eq!(content.clone().filter(&[true; 3]), content);
        let some = content.filter(&[false, true, true]);
        some.check(2).unwrap();
        let hosts: Vec<Host> = some.tensors.into_iter().map(|(_, host)| host).collect();
        let many = Rows::many(&table, vec![3, 4, 5], vec![0, 0, 3]).weighted(vec![0.3, 0.4, 0.5]);
        assert_eq!(
            hosts,
            [
                Host::Floats(Floats { width: 2, values: vec![3.0, 4.0, 5.0, 6.0] }),
                Host::Classes(Classes(vec![8, 9])),
                Host::Rows(Rows::one(&table, vec![5, 6])),
                Host::Rows(many),
            ]
        );
    }
}
