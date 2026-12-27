# Evidence

Each file in `experiments/` asks one question of relflow, such as whether it can add a list of numbers. It makes
its own data, trains a small model, and holds what it measures against limits. relflow 0.7's docs show a page for each.

```sh
python evidence/run.py                     # all of it
python evidence/run.py P001 P022           # some
python evidence/run.py P001 --seeds 10     # each at its own seed and nine more, with the range of every number
python evidence/run.py --jobs 8            # eight at once, a core each
python evidence/run.py --json run.json     # also write the record that the docs read
python evidence/run.py --readme            # also write the results below
python evidence/run.py --steps 20          # a smoke run: training stops early, so it proves nothing
```

## The contract

**The header.** A file opens with a Markdown cell and a script block, which are its page in the docs.

1. The front matter says the question once, as `title`, and `evidence-review` repeats it by reference (`*question`). It
   ends in a question mark.
2. `modeling` says what a record is, what the model predicts, and why no shortcut answers it. `note` says how far the
   claim goes, and names a claim that does not hold.
3. `comparison` sets one measure side by side for two cases or more, such as before and after training.
4. Every number is a path into a run, `[checks, <claim>, value]`, with the claim as the code yields it. No result is
   typed.
5. An example record and the framing of the comparison follow, as `## Example` and `## Comparison`.
6. The script block gives a `capability`, the data `types` it is about, and its `conditions`, in the docs' vocabulary.

**The code.** Everything after that is what a reader needs to run it by hand.

7. It imports `numpy`, `polars`, `relflow` and the standard library, and uses only public names. There are no
   helpers to look up.
8. It defines `evidence(seed)`, which makes its data, trains with `model.fit`, and yields its claims: `yield "variance
   explained on new bags", measured, ">", 0.9`. A limit is a number, the same at every seed. The seed decides
   everything, so a run repeats up to rounding.
9. A claim that something was learned comes with a control that fails: the model before training, or data whose signal
   is broken.
10. Every claim holds at the file's own seed and at nine more. One that does not stays, marked as unmet, with a `note`.

`tests/python/test_evidence.py` holds every file to 1 to 8, and runs each for two steps.

## Where a number went

A question that was asked twice is asked once, under the lowest number. Every number that is not here has its own file.

| Number | Now in | Why |
| --- | --- | --- |
| P002, P039 | P001 | longer lists, and lists of six, for the same sum |
| P005 | P004 | the same count and total, on longer lists |
| P008, P009 | P007 | the products and squares came ready made, which left only an average to learn |
| P015 | P014 | the weighted values came ready made, which left only a sum to learn |
| P029 | P021 | the same comparison of two new IDs |
| P041 | P013 | the same average that loses the total |
| P043, P045 | P042 | each asks what a Period knows from one of its parts |
| P057, P066 | P059 | what letting in a label does; tables grow, so its order no longer limits which fit |
| P062 | P056 | the same accuracy, as `validate` measures it |
| P064 | P058 | the same sets of unknown members |
| P070 | P069 | the same declared labels, one of them taught later |
| P081, P082 | P080 | the same embeddings, with values missing and for histories |
| P088 | P038 | the same zeros, missing readings and broken ones |
| P096 | P076 | the false alarms of the same ranking |
| P109, P111 | P108 | the same hidden groups, found by a label or a number |
| P110 | P108 | the same groups while members are filled in, which a Group no longer does |
| P113, P120 | P099 | Durations as inputs, from a field above and from the record before |
| P117 | P116 | the same places, as a target |
| P118 | P115 | Durations as targets, from the record before |
| P121 | P100 | the same ranks that training never showed |
| P130 | P053 | the same history that is sometimes gone, taken away by `ablate` |
| P131 | P051 | the same filling in, beside a target |
| P903 | P902 | numbers that move, of other types |
| P912 | P901 | nothing moved, between merged parts and the whole |
| P067, P068, P077, P090 | none | about Quantile and jitter, which 0.8 does not have |
| P006, P010 to P012, P023, P025, P027, P028, P032 to P037, P052, P054, P071, P072, P075, P085, P093, P094, P097, P098 | none | relflow 0.7's own, which need lists that no reducer summarizes, or a new head on a frozen encoder |
| P122 to P125, P138 | none | relflow 0.7's own, about its Text, Image, Audio and Video |

P901 and up are relflow's own. The rest keep relflow 0.7's numbers.

## Results

<!-- results -->
Every claim holds at 10 seeds in 75 of 76 files. The others are marked ✗.

### Aggregation

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P001](experiments/P001.py) | Can it add a list of numbers, also a longer one than any in training? | 5 of 5 | variance explained on new bags: 0.999 to 1 > 0.9 |
| [P003](experiments/P003.py) | Does a list pooled by its mean answer with its average, however long it is? | 4 of 4 | variance explained on new bags: 0.999 to 1 > 0.94 |
| [P004](experiments/P004.py) | Can a count carry a total to lists longer than any in training? | 4 of 4 | variance explained on new bags: 1 to 1 > 0.94 |
| [P007](experiments/P007.py) | Can it tell how spread out a list is? | 3 of 3 | variance explained on new lists: 0.99 to 0.999 > 0.9 |
| [P013](experiments/P013.py) | Does the average of a list still tell how long the list was? | 4 of 4 | variance of the totals explained: 0.989 to 0.997 > 0.88 |
| [P014](experiments/P014.py) | Does each value in a list keep its own weight? | 4 of 4 | variance explained on new lists: 0.996 to 0.999 > 0.91 |
| [P016](experiments/P016.py) | Can it learn a weighted average? | 5 of 5 | variance explained on new lists: 0.999 to 1 > 0.84 |

### Calibration

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P017](experiments/P017.py) | Can it learn a signal without inventing one? | 3 of 3 | error of the chances where no field tells: 0.0118 to 0.0238 < 0.1 |
| [P060](experiments/P060.py) | Can it learn a 90% probability without a useful input? | 3 of 3 | error of the chance as a Category: 0.00147 to 0.00597 < 0.03 |
| [P089](experiments/P089.py) | Does confidence stay right when useful readings disappear? | 4 of 4 | error with readings missing as in training: 0.00603 to 0.02 < 0.05 |
| [P918](experiments/P918.py) | Are the chances it gives the true ones? | 6 of 6 | largest error of the chance of a rare answer: 0.00425 to 0.00997 < 0.03 |

### Identity

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P021](experiments/P021.py) | Can it recognize matching IDs it has never seen? | 2 of 2 | ranking of pairs read through hashes: 1 to 1 > 0.95 |

### Relational

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P022](experiments/P022.py) | Can it find the winner of a list, and say what the winner carries? | 2 of 2 | variance explained on new contests: 0.948 to 0.978 > 0.88 |
| [P024](experiments/P024.py) | Does it copy by position where position gives the answer away? | 2 of 2 | error with the IDs in place: 0.0176 to 0.0377 < 0.25 |
| [P026](experiments/P026.py) | Can it average only the group that is asked for? | 2 of 2 | variance explained on new lists: 0.999 to 1 > 0.7 |
| [P030](experiments/P030.py) | Does each subtotal stay with its own item? | 3 of 3 | variance explained on new orders: 1 to 1 > 0.94 |
| [P031](experiments/P031.py) | Can an instruction change the calculation? | 4 of 4 | variance explained of the worst operation: 0.993 to 0.998 > 0.9 |

### State

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P038](experiments/P038.py) | Can it tell a zero from a missing reading, and from one that is no number? | 4 of 4 | accuracy on the readings as they are: 1 to 1 > 0.98 |

### Structure

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P040](experiments/P040.py) | Does it matter to the model how values are grouped? | 3 of 3 | share of the difference between groupings recovered: 0.934 to 1.01 > 0.75 |
| [P083](experiments/P083.py) | Does it keep values together in lists of lists of lists? | 3 of 3 | error on accounts as in training: 0.205 to 0.394 < 0.8 |

### Temporal

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P042](experiments/P042.py) | Does a Period know no more than the parts it is given? | 7 of 7 | opening hours from the weekday and the hour: 1 to 1 > 0.95 |
| [P044](experiments/P044.py) | Can it learn the month from the day number? | 2 of 2 | accuracy on new days: 0.978 to 0.994 > 0.9 |
| [P084](experiments/P084.py) | Does a capped list keep the end it is told to keep? | 4 of 4 | variance explained keeping the last four: 0.999 to 0.999 > 0.88 |
| [P099](experiments/P099.py) | Does a Duration read as well as the same time worked out as a Number? | 4 of 4 | variance explained with Durations: 0.999 to 1 > 0.9 |
| [P115](experiments/P115.py) | Can it predict a time that has not passed yet? | 6 of 6 | variance explained from a start to an end: 0.998 to 0.999 > 0.94 |
| [P126](experiments/P126.py) | Can an Index give attention the time between records? | 5 of 5 | accuracy with an Index: 0.998 to 1 > 0.95 |

### Mutations

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P046](experiments/P046.py) | Do edits that ask nothing new leave a trained model as it was? | 7 of 7 | largest change from reading another column: 0 to 0 < 1e-06 |
| [P047](experiments/P047.py) | Can a trained model take on another target without losing the ones it has? | 5 of 5 | variance of the new target explained after training on: 1 to 1 > 0.94 |
| [P048](experiments/P048.py) | Can one target be learned over again without touching another? | 5 of 5 | variance of the reset target explained after training on: 1 to 1 > 0.94 |
| [P049](experiments/P049.py) | Can an input be switched off and on again without training? | 8 of 8 | error with both inputs: 0.0103 to 0.0223 < 0.25 |
| [P050](experiments/P050.py) | Can a trained model lose an input and make the best of the other? | 6 of 6 | error once an input is deleted: 0.268 to 0.61 > 0.25 |

### Masking

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P051](experiments/P051.py) | Can it fill in either of two fields from the other, beside a target of its own? | 5 of 5 | variance of y explained from x: 0.999 to 1 > 0.94 |
| [P053](experiments/P053.py) | Can it do without a list that is sometimes gone, and use it when it is there? | 4 of 4 | error with its history: 0.0276 to 0.0382 < 0.2 |
| [P127](experiments/P127.py) | Does a withheld record keep its place in the list? | 3 of 3 | accuracy with events withheld in place: 1 to 1 > 0.95 |
| [P128](experiments/P128.py) | Does a target learn as well from half its answers? | 4 of 4 | variance explained from half the answers: 1 to 1 > 0.94 |
| [P129](experiments/P129.py) | Can it fill in a run of hidden readings, each in its own row? | 3 of 3 | variance explained with the references in place: 1 to 1 > 0.94 |
| [P132](experiments/P132.py) | Can it learn to fill in any field when each batch teaches just two? | 2 of 2 | least variance explained of a meter: 0.999 to 1 > 0.9 |

### Vocabulary

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P055](experiments/P055.py) | Does it tell a code it has never seen from a code that is missing? | 5 of 5 | error with a code it knows: 0.0243 to 0.0439 < 0.25 |
| [P056](experiments/P056.py) | Can a high accuracy hide answers it cannot name? | 5 of 5 | accuracy on the labels it knows: 1 to 1 > 0.95 |
| [P058](experiments/P058.py) | What does a Set make of members it has never seen? | 4 of 4 | accuracy on sets of new members after hiding some in training: 1 to 1 > 0.9 |
| [P059](experiments/P059.py) | Does a label that is let in later start out knowing nothing, and leave the rest alone? | 7 of 7 | accuracy on new shops once they are let in: 0 to 0 < 0.05 |
| [P061](experiments/P061.py) | How sure should it be about somebody new? | 4 of 4 | error for new people: 0.0134 to 0.0232 < 0.1 |
| [P063](experiments/P063.py) | Does each member of a Set get a chance of its own? | 3 of 3 | error of the chance of red: 0.00156 to 0.00979 < 0.06 |
| [P086](experiments/P086.py) | What does it forget when old examples stop coming? | 4 of 4 | error on the first group with no old records: 0.876 to 1.32 > 0.3 |

### Representation

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P069](experiments/P069.py) | Does declaring a class teach the model what it means? | 4 of 4 | accuracy on the label held back: 0 to 0 < 0.05 |
| [P073](experiments/P073.py) | Do embeddings learned without labels help where only few have one? | 4 of 4 | accuracy from trained embeddings: 0.799 to 0.884 > 0.77 |
| [P074](experiments/P074.py) | Does it weigh noisy readings as they deserve, whichever are there? | 5 of 5 | squared error with every sensor: 0.232 to 0.251 < 0.4 |
| [P079](experiments/P079.py) | Can a Number serve sums and products, near zero and far from it? | 4 of 4 | error on products with heavy tails: 1.01 to 1.23 < 1.5 |
| [P080](experiments/P080.py) | Do customers who shop alike end up close together, without anybody saying who is alike? | 5 of 5 | share of the ten nearest with the same style: 0.927 to 0.956 > 0.85 |
| [P087](experiments/P087.py) | Does it see small differences between enormous numbers? | 3 of 3 | variance explained around a trillion: 0.996 to 1 > 0.94 |
| [P100](experiments/P100.py) | Can an ordered target name a rank that training never showed? | 4 of 4 | accuracy of an Ordinal on ranks in between: 0.75 to 1 > 0.7 |
| [P108](experiments/P108.py) | Does a Group find out who belongs together? | 2 of 3 ✗ | members grouped with their own kind by a number: 0.8 to 0.983 > 0.95 |
| [P112](experiments/P112.py) | Can a Group stand for very many labels with a small part of their parameters? | 4 of 4 | accuracy through a Group: 0.764 to 0.911 > 0.75 |
| [P114](experiments/P114.py) | Does an ordered input make sense of a rank it has never read? | 4 of 4 | error of an Ordinal on ranks in between: 0.0424 to 0.136 < 0.25 |
| [P116](experiments/P116.py) | Do Coordinates know that the earth is round? | 3 of 3 | kilometers off as Coordinates: 0.208 to 0.44 < 5 |
| [P119](experiments/P119.py) | How close does an ordered target come where neighboring levels overlap? | 4 of 4 | levels an Ordinal is off: 0.287 to 0.308 < 0.33 |

### Anomaly

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P076](experiments/P076.py) | Can it spot an ordinary value in the wrong place? | 3 of 3 | ranking by distance from the prediction: 0.917 to 0.925 > 0.85 |

### Time series

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P133](experiments/P133.py) | Can it forecast the next rows of a seasonal series? | 4 of 4 | error of the convolution: 0.508 to 0.521 < 1 |
| [P134](experiments/P134.py) | Do unlabeled series help where only few have labels? | 4 of 4 | accuracy after filling in rows: 0.67 to 0.887 > 0.6 |
| [P135](experiments/P135.py) | Does a causal branch see nothing that comes later? | 4 of 4 | variance of the next row explained reading both ways: 0.977 to 0.983 > 0.88 |
| [P136](experiments/P136.py) | Can a forecast use what is known in advance? | 2 of 2 | error with the promotions known: 0.155 to 0.182 < 0.5 |
| [P137](experiments/P137.py) | Does a convolution of the default depth see the start of a long history? | 2 of 2 | error at the default depth: 0.128 to 0.184 < 0.5 |

### Profile

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P901](experiments/P901.py) | Does a profile find nothing moved where nothing did? | 6 of 6 | largest score between samples of 10000: 0 to 0.009 < 0.05 |
| [P902](experiments/P902.py) | Does a profile see numbers move, and say how far? | 7 of 7 | score of amounts half a standard deviation higher: 0.159 to 0.18 > 0.1 |
| [P904](experiments/P904.py) | Does a profile see labels move, and count the ones it never saw? | 7 of 7 | score of a top kind that doubles its share: 0.168 to 0.198 > 0.1 |
| [P905](experiments/P905.py) | Can a drift score tell a move from chance when labels are many? | 4 of 4 | largest score between fresh samples: 0 to 0.0905 < 0.1 |
| [P906](experiments/P906.py) | Does a profile see the words and the length of notes change? | 4 of 4 | score of notes with half their words about gifts: 0.556 to 0.559 > 0.1 |
| [P908](experiments/P908.py) | Does a profile see orders move to another hour or day? | 4 of 4 | score of the hour when orders come four hours later: 0.582 to 0.597 > 0.1 |
| [P909](experiments/P909.py) | Does a profile see embeddings turn, grow and shift? | 4 of 4 | score of embeddings turned by 45 degrees: 0.621 to 0.628 > 0.1 |
| [P910](experiments/P910.py) | Does a profile see places move or spread out? | 3 of 3 | score of places 10 km to the east: 0.342 to 0.36 > 0.1 |
| [P911](experiments/P911.py) | Does a profile see values go missing and lists grow? | 6 of 6 | score of amounts missing four times as often: 0.182 to 0.206 > 0.1 |
| [P913](experiments/P913.py) | Can a saved profile stand in for profiling? | 4 of 4 | reads of the orders without a profile: 2 to 2 > 1.5 |

### Hurdle

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P914](experiments/P914.py) | Can a hurdle tell where a number piles up? | 5 of 5 | none or all said where that is best: 0.86 to 0.993 > 0.85 |
| [P917](experiments/P917.py) | How large can an answer be where most are zero? | 4 of 4 | answers over the best where that is ten or more: 0.7 to 0.917 > 0.5 |

### Labels

| | Question | Claims held | Measured, and the limit |
| --- | --- | --- | --- |
| [P915](experiments/P915.py) | Does what one field learns of a label help another? | 4 of 4 | error on rare cities with one name for both fields: 0.32 to 0.663 < 0.75 |
| [P916](experiments/P916.py) | Can it tell that two fields hold the same label? | 4 of 4 | ranking of pairs with a rare city: 0.974 to 0.995 > 0.93 |

<!-- end of results -->
