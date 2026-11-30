# Data licences for test fixtures

The repository's MIT licence does not apply to third-party data.

`credit-g.csv` and `wine-quality.csv` are used under Creative Commons Attribution 4.0
International (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/
The first five rows of each also appear as a preview in `apps/web/demo-static/index.html`.

## demo_samples/credit-g.csv

- Dataset: Statlog (German Credit Data), Hans Hofmann.
- Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
- Copy used: OpenML dataset 31, `credit-g`, https://www.openml.org/d/31
- Licence: CC BY 4.0, as stated on the UCI page.
- Changes: the OpenML copy gives text labels in place of the original category codes. This project
  renamed `class` to `bad_credit`, recoded it as 1 (bad) and 0 (otherwise), and re-saved the table
  as CSV.
- Citation: Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5NC77

## demo_samples/wine-quality.csv

- Dataset: Wine Quality (red wine subset).
- Authors: Paulo Cortez, António Cerdeira, Fernando Almeida, Telmo Matos and José Reis.
- Source: https://archive.ics.uci.edu/dataset/186/wine+quality
- Copy used: OpenML dataset 40691, `wine-quality-red`, https://www.openml.org/d/40691
- Licence: CC BY 4.0, as stated on the UCI page:
  https://creativecommons.org/licenses/by/4.0/legalcode. The donor's older note
  (`winequality.names`) says the dataset is public and available for research, and asks for the
  citation below.
- Changes: red wine rows only, with column names as in the OpenML copy. This project renamed
  `class` to `quality` and re-saved the table as CSV.
- Citation: Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine Quality
  [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T
- Requested by the authors: P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. Modeling wine
  preferences by data mining from physicochemical properties. Decision Support Systems,
  47(4):547-553, 2009. https://doi.org/10.1016/j.dss.2009.05.016

## demo_samples/diabetes.csv

Synthetic. Generated for this repository from hand-chosen random distributions with an invented
relationship to the label. It has the column names, row count and class counts of the table the demo
downloads (OpenML 37, Pima diabetes) but none of its rows, and it describes no real person. It
stands in because no licence from the original owner of that dataset was found.
