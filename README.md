# S&P 500 machine learning experiment

Can linear regression predict the S&P 500 from its own past moves? I tested it on daily prices since November 2021, and the answer was **no**.

## Results

All scores are on the most recent 20% of the data, which the models never saw during training.

| Predicting | R² | Compared with |
|---|---|---|
| Next day's return | -0.002 | Right direction 47.8% of the time. The market rose on 52.2% of those days, so always guessing "up" did better |
| Next day's volatility | -0.020 | Correlation with the real value: 0.08 |
| Average volatility over 5 days | -0.169 | Better than using the 20-day average (-0.244), but still not useful |

An R² below 0 means the model did worse than always guessing the average.

## How it works

- **Returns:** uses the last 3 daily returns to predict the next one
- **Volatility:** uses yesterday's move and the 5-day and 20-day averages
- **Split:** the first 80% of days for training and the last 20% for testing, in date order, so the model never sees the future

## Run it

The price data isn't included here. To get it:

1. Open [S&P 500 on FRED](https://fred.stlouisfed.org/series/SP500).
2. Set the dates to 3 November 2021 to 3 November 2026, the range I used.
3. Click **Download**, choose **CSV**, and save it as `SP500.csv` next to `ML.py`.

Other dates will give slightly different scores.

Then run:

```
pip install pandas numpy scikit-learn
python ML.py
```

## What I learned

Past daily returns say almost nothing about tomorrow's. I also learned to always compare a model with a simple guess, because 47.8% means little until you know that "always up" gets 52.2%.
