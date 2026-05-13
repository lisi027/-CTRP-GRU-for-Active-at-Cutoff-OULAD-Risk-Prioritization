# Data Setup

This repository does not include OULAD data.

Download OULAD from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset

Place the extracted CSV files in:

```text
data/raw/oulad_uci_extracted/
```

Required files:

```text
assessments.csv
courses.csv
studentAssessment.csv
studentInfo.csv
studentRegistration.csv
studentVle.csv
vle.csv
```

The preprocessing scripts will generate processed feature files under `data/processed/`.

