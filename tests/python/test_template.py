import json

import pytest
import relflow as rf

TEMPLATE = """
preset: small
width: 16
heads: 2
layers: 3
hide: 0.1
task: {rate: 0.2, ignore: [churn]}
fields:
  age: {type: number, nullable: false}
  tier: {type: enum, values: [gold, silver]}
  churn: {type: boolean, predict: true, threshold: [0.3, 0.7]}
  orders:
    type: branch
    length: 8
    layers: 0
    outputs: 2
    fields:
      placed: {type: index, granularity: hours}
      amount: {type: number}
      late: {type: boolean}
  heading: {type: vector, size: 2}
"""


def declared(model):
    return json.loads(model.native.declaration)


def test_a_template_declares_what_a_class_declares(tmp_path):
    path = tmp_path / "shop.yaml"
    path.write_text(TEMPLATE)

    class Order(rf.Branch):
        placed = rf.Index(granularity="hours")
        amount = rf.Number
        late = rf.Boolean

    same = rf.Model(
        preset="small",
        width=32,
        heads=2,
        layers=3,
        hide=0.1,
        task=rf.reconstruct(rate=0.2, ignore=("churn",)),
        age=rf.Number(nullable=False),
        tier=rf.Enum("gold", "silver"),
        churn=rf.Boolean(predict=True, threshold=[0.3, 0.7]),
        orders=Order(length=8, layers=0, outputs=2),
        heading=rf.Vector(size=2),
    )
    assert declared(rf.Model.from_yaml(path, width=32)) == declared(same)


@pytest.mark.parametrize(
    ("text", "refusal"),
    [
        ("fields:\n  age: {type: number}\n  age: {type: number}\n", "duplicate key 'age'"),
        ("depth: 3\nfields:\n  age: {type: number}\n", "unknown model options \\['depth'\\]"),
        ("fields:\n  age: {type: numbr}\n", "fields.age: unknown field type 'numbr'"),
        ("fields:\n  age: number\n", "fields.age must be a mapping with a 'type'"),
        ("fields:\n  age: {type: number, name: years}\n", "fields.age: its name is its key"),
        ("fields:\n  churn: {type: boolean, threshold: 2}\n", "fields.churn: .*threshold must be from 0 to 1, got 2"),
        (
            "fields:\n  age: {type: number, predict: maybe}\n",
            'fields.age: .*predict: invalid type: string "maybe"',
        ),
        (
            "mixer: mean\nfields:\n  age: {type: number}\n",
            "mixer: unknown variant `mean`, expected `transformer` or `convolution`",
        ),
        ("heads: 3\nfields:\n  age: {type: number}\n", "heads=3, which does not divide"),
    ],
)
def test_a_template_names_what_is_wrong(tmp_path, text, refusal):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=refusal):
        rf.Model.from_yaml(path)
