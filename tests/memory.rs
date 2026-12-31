//! `cargo test --release --features serve,cuda --test memory`: what a card without room for a batch does. It fills the
//! card, so it is a program of its own, and nothing else may use the card meanwhile.
#![cfg(feature = "cuda")]
mod common;

use burn::tensor::{Device, Tensor};
use common::{alike, customers, declaration, numbers, source};
use relflow::data::load::SampleSize;
use relflow::model::Model;
use relflow::nn::stream::DeviceStream;
use relflow::nn::{gpu, read};

const ROWS: usize = 4096;

#[test]
fn a_full_card_predicts_in_parts_and_gives_the_same_answers() {
    let mut model = Model::new(declaration()).unwrap();
    model.adopt(model.profile(&source(customers(200, 0)), SampleSize::All, 1).unwrap(), 1).unwrap();
    let (card, asked) = (Device::cuda(0), [customers(ROWS, 1), customers(ROWS, 2)]);
    let predictor = model.predictor(&card).unwrap();
    let said = || asked.each_ref().map(|rows| numbers(&predictor.run(rows.clone()).unwrap().rows));
    let most = || predictor.requests(&source(asked[0].clone()), &[], ROWS).unwrap().next().unwrap().unwrap().frame.rows;

    let want = said();
    assert_eq!(most(), ROWS, "an empty card has room for all of them");
    let took = gpu::held(&card).unwrap().reserved as usize;
    gpu::release(&card).unwrap();

    // Fill the card, but for less than the batch took and more than half of that. A stream that was asked for large
    // pieces takes no small ones.
    let mut filling = Vec::new();
    let streams = [DeviceStream::borrow(), DeviceStream::borrow()];
    for (stream, size) in streams.iter().zip([1 << 30, took / 4]) {
        let piece = || {
            let piece = Tensor::<1>::ones([size / size_of::<f32>()], &card);
            read::scalar(piece.clone().slice(0..1)).map(|_| piece)
        };
        stream.run(|| filling.extend(std::iter::from_fn(|| piece().ok())));
    }
    filling.truncate(filling.len() - 3);
    gpu::release(&card).unwrap();
    let got = said();
    assert_eq!(most(), ROWS / 2);
    want.iter().zip(&got).for_each(|(want, got)| alike(want, got, 1e-2));

    // With the card empty again, the same predictor carries on.
    drop(filling);
    want.iter().zip(&said()).for_each(|(want, got)| alike(want, got, 1e-2));
}
