Repeat purchase: a complete relflow workflow

With relflow installed, run:

python repeat_purchase.py

The script creates 512 fictional training customers and 128 separate
validation customers, trains with the small preset, saves and reloads the
model, then scores three new customer records without labels.
Each order history is ordered from oldest to newest; all inputs describe
information available at the decision cutoff. The target describes whether
the customer makes another purchase during the following 30 days.

The fictional label rule uses the age of the latest known purchase. It samples
a return with probability 0.85 when that purchase is at most 14 days old,
and 0.15 otherwise. The data demonstrates the API and file workflow. It is
not a benchmark or evidence of real customer behavior or application quality.

repeat-purchase-run/ contains the generated Parquet data and the trained
model. Use --output DIRECTORY to write them somewhere else.
