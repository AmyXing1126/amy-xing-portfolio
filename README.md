# Amy Xing: Data Science Portfolio

I study Mathematical Economic Analysis with a minor in Data Science at Rice University. I like problems where messy operational data has to become a number that someone can act on. This repository collects the work that shows how I do that. It includes data cleaning, models I have built and tested, and a piece of writing.

| # | Project | Question | Methods | Status |
|---|---------|----------|---------|--------|
| 01 | [Rice space utilization](Capstone_Rice_Space_Utilization/) | Which university departments use their meeting space unusually heavily or lightly? | Data joining across three campus systems, utilization metrics, IQR/MAD, kNN distance, DBSCAN, Isolation Forest | Code and results complete. Final report and poster in progress |
| 02 | [ML algorithms from scratch](ML_From_Scratch/) | Can I implement standard models correctly, without a library doing the work? | Linear regression (OLS with inference), logistic regression (gradient descent), unit tests | Complete |
| 03 | [Writing sample](Writing_Sample/) | What should a platform do when it cannot tell whether a viewer is a child? | Policy analysis using law and economics | Complete |

## Where to start

- **For the code and modelling, start with [`Capstone_Rice_Space_Utilization`](Capstone_Rice_Space_Utilization/).** It is a real project for a real client, Rice Facilities and Capital Planning. The modelling stage runs from the data in this repository, and its tests pass.
- **To see whether I can write the maths into code, start with [`ML_From_Scratch`](ML_From_Scratch/).** Each model comes with tests that check it against known answers.
- **For how I reason and write, read [`Writing_Sample`](Writing_Sample/).**

## Running the code

Each project folder has its own `requirements.txt` and instructions. In short:

```bash
cd Capstone_Rice_Space_Utilization
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v    # 6 tests
python src/department_scaling.py           # rebuilds the kNN outlier results

cd ../ML_From_Scratch
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v    # 12 tests
```

## A note on data and credit

- The raw booking records in Project 01 belong to Rice University and include personal information, so they are not in this repository. The repository contains department-level aggregates only. That is enough to rerun every modelling step.
- Projects 01 and 02 were team projects. Each project README says which parts are mine and links to the full team work.

Contact: mengyu6157@gmail.com
