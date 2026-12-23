Supplementary calculations for Food Waste Patent Intelligence

Run from this directory using Python 3 with numpy, scipy, pandas and scikit-learn. Place the original Data(1).zip in an upload subfolder. The input archive is not redistributed. Its SHA-256 digest is 61a9d8876bb7388722fa8d76166324b804cc6759a4508d146516e556b0f3cfc5.

1. python reconstruct.py
This adapts the supplied notebook's text processing to the fixed vocabulary in the published run. The last two reported mismatch counts should be zero. It saves B.npz and rebuilt.csv.
2. python check.py
This applies both rules to the stored hierarchy. It prints aggregate checks and stratified share changes and saves transitions.csv (raw rows, adjusted columns) and omissions.csv (percentage point differences). calc.py is imported automatically. Output tables are also provided for inspection.

The included tables are selected aggregate and vocabulary outputs from FWM 2.0.0 run 61a9d8876bb7_4b9d5c5286. This supplement reproduces the additional analyses conditional on that run. It does not rerun Leiden, generate the original figures or replicate the search.
