# Embedding geometry and grid entropy

[Open the calculator](https://hamamh66.github.io/embedding-geometry/) · [Software archive](https://doi.org/10.5281/zenodo.25407026)

**H. Hamam** · Université de Moncton · v1.0.0 · MIT

Can an entropy ranking change while every distance stays fixed? Open index.html in a browser, even offline. The balanced example contrasts two and eight occupied cells. The extremal example approaches the full entropy range. Both apply the same coordinate exchange to both groups. The radius scale is illustrative. The paper embeddings tab visualizes precomputed data for four alternative representations. The dashed marker uses the first ten stored coordinates. Export contrasts for a numerical check.

## Reproduction

Use Python 3.11 or later with NumPy 2.3.5. Download [Guo's independent archive](https://doi.org/10.5281/zenodo.20408362) separately. Set DATA to the complete ZIP path or the directory containing its four ke_embeddings_*_l2.npy files. The synthetic tests require no external data.

```sh
python3 -m pip install -r requirements.txt
python3 geometry.py
DATA=/path/to/data.zip
python3 experiment.py "$DATA" --out rerun
python3 check_extremes.py "$DATA" rerun
python3 confirm.py "$DATA" rerun
```

The software ZIP includes results/ as reference output. Compare the JSON hashes, basis-level CSVs and validation tables. Coordinates and basis indices are zero-based. CSV contrasts are AI minus comparison, in nats. The field published_axes_contrast refers to the first-ten rule applied to Guo's data over 1,000 draws. It is not an estimate from Hao's source corpus. first_R uses just the common 128 screening draws. full_invariants lists maximum radius, RMS radius and negative log mean collision probability for each group.

## Design

The rows follow [Guo's generation scripts](https://github.com/zhichen-hub/AI-Impacts-Science-Matters-Arising/tree/ef4dd05a94fb34721926ba1d1332ccfdd8e2e3e0). The code checks shape, unit norms and both published reference radii for each array. Do not reorder the arrays. Each draw samples 1,000 of 5,093 matched pairs without replacement. One seeded design (20261219) is shared throughout. For each of 512 ordered coordinate selections and 128 Haar frames we subtract separate group medians over the first 128 draws. Recompute midranges per sample and group. Random frames use Gaussian QR with positive diagonal. Floating point differences across platforms can affect near ties.

validation.csv rechecks both extremes of each series. confirmed.csv rechecks all positive screening contrasts. Both use the same remaining 872 draws, with the original pairs eligible again. This is a check on resampling variability conditional on the data. It cannot establish generalization to a different corpus. The histogram uses all screened bases, without filtering. Scripts recompute numerical tables. The standalone HTML contains a frozen copy of the screening results.

## Scope and attribution

The measurement examined comes from [Hao et al., Nature (2026)](https://doi.org/10.1038/s41586-025-09922-y) and their [released implementation](https://github.com/tsinghua-fib-lab/AI-Impacts-Science/blob/ef272085aa648c4c6828d741e9e9dda1f5387181/code/Calculate_Entropy_WorkField.py). This independent sensitivity analysis does not reproduce their figure or challenge the rotation invariance of the maximum radius. Guo's inputs are excluded and remain subject to their own terms. Cite the source data separately. AI assistance was used in drafting and programming.
