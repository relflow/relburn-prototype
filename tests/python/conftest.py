import pytest


@pytest.fixture(scope="session")
def model():
    """A model that has seen little. Tests must not change it."""
    import shop

    model = shop.Customer(preset="small", width=32, postprocess=shop.verdict.partial(above=0.4))
    model.fit(shop.customers(300), steps=12)
    return model
