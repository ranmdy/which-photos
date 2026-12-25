# Which 30 photos would you label?

**Problem.** Drawing cracks on photos by hand is slow. If you can label only 30 of 300, which ones teach the model most?

**Answer.** Thirty photos that look different from each other (F1 0.753) or that the model is least sure about (0.747) did better than thirty random ones (0.715). The main gain is safety: random choice was sometimes just as good and sometimes much worse.

## Method

DeepCrack has 300 training and 237 test photos with the cracks marked. The model is a random forest that looks at brightness and edges around each pixel, which is small enough to train again and again on a laptop.

- **Random:** any 30.
- **Least sure:** 10 at random, then twice the 10 photos where the model is closest to fifty-fifty.
- **Different:** each new photo is the one that looks least like those already chosen.

Each way was repeated 5 times.

| way of choosing | F1 per test photo, mean ± spread | F1 over all pixels, mean ± spread |
|---|---|---|
| random | 0.715 ± 0.052 | 0.698 ± 0.075 |
| least sure | 0.747 ± 0.009 | 0.758 ± 0.021 |
| most different | 0.753 ± 0.009 | 0.770 ± 0.010 |

![comparison](figures/which_photos.png)

"Most different" also needs no model and no labels, so all 30 photos can be picked on the first day. That makes it the one I would use.

## Limits

- Five repeats are few. The gap between the last two is too small to mean anything, and the lead over random rests largely on two bad random draws.
- A deep network may behave differently from a random forest.
- Photos were shrunk to 272 × 192 pixels, so very thin cracks are lost for every method.

## Running it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/choose.py
```

It reads DeepCrack from the folder of my crack width project. Data source in [DATA.txt](DATA.txt), problems in [notes/errors.md](notes/errors.md). Code is MIT licensed.
