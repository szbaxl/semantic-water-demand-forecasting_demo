# SmartH2O Data Access

This project uses the real SmartH2O anonymised household water-consumption data
from Zenodo record `556152`.

Source:
- Zenodo record: <https://zenodo.org/records/556152>
- DOI: <https://doi.org/10.5281/zenodo.556152>

Milestone 1 currently uses the `Tegna` region only. This is intentional and
matches the project specification, which allows the first version to work with a
single region.

## Expected raw files

The Zenodo archive contains:

- `The-SmartH2O-project-datasets-4a5fa01/Tegna/anonymizer.zip`
- `The-SmartH2O-project-datasets-4a5fa01/Valencia/anonymizer.zip`

Each inner archive contains:

- `smarth2o_anonymized_consumptions.csv`
- `smarth2o_anonymized_households.csv`

## Automatic path

Run:

```bash
python scripts/01_prepare_data.py --config configs/default.yaml
```

The script will:

1. Reuse existing extracted `Tegna` files when present.
2. Reuse an already downloaded Zenodo archive when present.
3. Try to download the Zenodo archive if network access is available.
4. Extract the `Tegna` region into `data/raw/tegna_extracted/`.

## Manual fallback

If network access is unavailable:

1. Download `datasets-v1.0.zip` from the Zenodo record page.
2. Place it at `data/raw/zenodo/datasets-v1.0.zip`.
3. Re-run `python scripts/01_prepare_data.py --config configs/default.yaml`.

## Valencia note

On the current Windows/Python environment used for this milestone, the
`Valencia/anonymizer.zip` archive uses a compression method that is not handled
by the standard library `zipfile` module or PowerShell's built-in archive
extractor. This does not block Milestone 1 because the specification only
requires one region for the first version. The pipeline therefore defaults to
`Tegna` and records this limitation explicitly instead of inventing substitute
data.
