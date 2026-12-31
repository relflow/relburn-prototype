import relflow as rf


class Order(rf.Branch):
    amount = rf.Number
    category = rf.Category


class Customer(rf.Model):
    plan = rf.Category
    orders = Order(length=32)
    churned = rf.Boolean(predict=True)


history = [
    {"plan": "basic", "orders": [{"amount": 12.0, "category": "books"}], "churned": True},
    {"plan": "pro", "orders": [{"amount": 80.0, "category": "home"}], "churned": False},
] * 50

model = Customer(preset="small")
model.fit(history, epochs=10)

new_customers = [
    {"plan": "pro", "orders": [{"amount": 60.0, "category": "home"}]},
    {"plan": "basic", "orders": [{"amount": 15.0, "category": "books"}]},
]
for row in model.predict(new_customers).iter_rows(named=True):
    print(row["churned"])
