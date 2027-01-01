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

## From the original data to the prepared data

The original file has 787,291 rows and 6 columns, with the incident types in Arabic and no area names. Before the notebook, 8 columns were added:

| New columns | What changed |
|---|---|
| `longitude`, `latitude` | In about 87% of the rows, the two coordinates were the wrong way round. These columns put them in the right order. |
| `area`, `area_match` | The Dubai area for each location, and whether it fell inside the area's outline or was matched to the nearest place. |
| `incident`, `category`, `severity` | The 235 different Arabic descriptions became 92 English incident types, with a broader category and a severity. |
| `is_crash` | Whether the incident was a crash, rather than something like a breakdown or congestion. |

![Seven sample rows before and after: the original columns with Arabic text and some swapped coordinates, then the added English columns](images/before-after.png)

No rows were added or removed at this stage. Neither data file is included in this repository.

## The notebook, step by step

These pictures show the code and output from `crash_model_training.ipynb`. Imports, repeated previews, the full coefficient table and a package warning are left out.

### 1. Load the data

Each row is one traffic incident, with its time, place and type.

![Notebook step 1: load the data](images/notebook/01-load.png)

### 2. Keep only the crashes

Breakdowns, congestion and other incidents are removed, along with records that have no usable Dubai area.

![Notebook step 2: keep only the crashes](images/notebook/02-keep-crashes.png)

### 3. Get the date and hour

The time is turned into a real date, then split into the two parts the model needs.

![Notebook step 3: get the date and hour](images/notebook/03-dates-hours.png)

### 4. Remove duplicates and incomplete rows

Some incidents appear more than once under the same ID, which would inflate the counts.

![Notebook step 4: remove duplicates and incomplete rows](images/notebook/04-duplicates.png)

### 5. Count the crashes

Crashes are counted for each date, hour and area. Only combinations with at least one crash appear here.

![Notebook step 5: count the crashes](images/notebook/05-count.png)

### 6. Add the hours with no crashes

Every area, day and hour gets a row, with 0 where nothing was recorded. Days with fewer than 40% of the usual number of crashes are left out, because recording may not have been working. About 97% of the rows are zero, so skipping this step would make the crash rates far too high.

![Notebook step 6: add the hours with no crashes](images/notebook/06-add-zeros.png)

### 7. Split by time and group the rows

The model learns from January 2025 to June 2026 and is tested on July to December 2026. The training rows are then added up by area, hour and weekday or weekend, keeping the number of hours each total covers.

![Notebook step 7: split by time and group the rows](images/notebook/07-split.png)

### 8. Fit the Poisson regression

Area and hour are treated as categories, so each one gets its own effect. `exposure` tells the model how many hours each count covers, so it learns a rate per hour.

![Notebook step 8: fit the poisson regression](images/notebook/08-fit.png)

### 9. Predict the rate and the chance of a crash

The chance of at least one crash in an hour is 1 − e^(−rate). In Al Quoz Community at 14:00 on a weekday, it is about 46%.

![Notebook step 9: predict the rate and the chance of a crash](images/notebook/09-predict.png)

### 10. Test on months the model had not seen

It predicted 29,225 crashes and 28,910 were recorded. It explains 22.3% of the Poisson deviance compared with using one average rate everywhere.

![Notebook step 10: test on months the model had not seen](images/notebook/10-test.png)

### 11. Save the results for the app

The predicted rates and the trained model are saved for the Streamlit app.

![Notebook step 11: save the results for the app](images/notebook/11-save.png)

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
