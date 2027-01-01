# Dubai crash rates

**Live app:** [dubai-crash-rates.streamlit.app](https://dubai-crash-rates.streamlit.app)

A Streamlit app that predicts how many traffic crashes per hour to expect in an area of Dubai, given the hour and whether it is a weekday or a weekend. The predictions come from a Poisson regression trained on traffic incident data from Dubai's Roads and Transport Authority (RTA).

## What the app shows

- **Prediction:** expected crashes per hour, the chance of at least one crash, a 95% interval, and the area's pattern through the day.
- **Compare areas:** a ranking of 226 areas, with a table you can download.
- **How the model works:** the formula, the effect of each hour, the test results and the limits.

![Prediction tab: expected crashes in Business Bay at 17:00 on a weekday, with a chart of the rate through the day](images/prediction.png)

![Compare areas tab: bar chart of the 15 areas with the highest crash rates at 17:00 on a weekday](images/compare-areas.png)

## How it was made

1. **Translate the incidents.** The incident types in the RTA data are in Arabic, so they were translated into English.
2. **Turn coordinates into places.** Each record has a latitude and longitude but no area name. AI was used to convert the coordinates into the Dubai areas where the crashes happened. Some points were matched to the nearest place rather than falling inside an area's outline, so those areas are approximate.
3. **Clean the data.** Records that are not crashes, such as congestion, were removed. So were duplicate incidents, and empty or incomplete rows.
4. **Count the crashes.** The data lists individual incidents, not counts. pandas was used to count crashes for every date, hour and area, including hours with zero crashes. Days with unusually few records were left out, because recording may not have been working.
5. **Fit the model.** A Poisson regression was fitted to the counts, adjusted for the number of hours observed:

   ```
   log(crashes per hour) = intercept + area + hour + weekend
   ```

Steps 3 to 5 are in `crash_model_training.ipynb`. The translation and the area matching were done beforehand and are not in this repository.

## Results

The model was trained on January 2025 to June 2026 and tested on July to December 2026, which it had not seen.

| Test measure | Result |
|---|---|
| Crashes predicted | 29,225 |
| Crashes recorded | 28,910 |
| Poisson deviance explained, compared with one average rate for everywhere | 22.3% |

The total is within about 1% of the real number. Predicting a single area and hour is much harder, because most hours have no crash at all.

## Limits

- It does not measure risk per driver. There is no traffic volume in the model, so busy or large areas can rank high simply because more people drive there.
- Every area is given the same daily pattern, scaled up or down.
- Areas with few recorded crashes have very uncertain estimates. The app warns about these.
- Weekend means Saturday and Sunday.

## Run it on your computer

It was tested with Python 3.15.

```
pip install -r requirements.txt
streamlit run main.py
```

## Host it on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and give it access to this repository.
2. Create an app and set the main file to `main.py`.
3. Deploy. Later pushes to the repository update the app.

## Files

| File | What it is |
|---|---|
| `main.py` | The Streamlit app |
| `crash_model.pkl` | The trained model (statsmodels) |
| `rates.csv` | The model's predicted rate for each area, hour and day type |
| `crash_model_training.ipynb` | Cleaning, counting, training and testing |
| `requirements.txt` | Packages the app needs |
| `.streamlit/config.toml` | App colours |
| `images/` | Screenshots used in this README |

The notebook was written on Kaggle and reads a dataset that is not included here, so it will not run as is. It also needs the `ISLP` and `scikit-learn` packages.

## Data source

Traffic incident data from the Roads and Transport Authority (RTA), Dubai. This project is not affiliated with or endorsed by the RTA.
