# Dataset Directory

## Official Source

This project uses the **UCI SMS Spam Collection Dataset** from the UCI Machine Learning Repository:

- **URL:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Direct Archive URL:** https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
- **Authors / Creators:** Tiago A. Almeida and José María Gómez Hidalgo
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

## Dataset Structure

The raw dataset file (`SMSSpamCollection`) is a tab-separated plain-text file (UTF-8 encoded) without a header row:

- **Column 1 (`label`):** Class label — either `ham` (legitimate message) or `spam` (unsolicited/promotional/fraudulent message).
- **Column 2 (`message`):** Raw SMS text content.

## Files in This Directory

- `sample_sms.csv`: A small, non-private, synthetic/illustrative sample CSV showing the expected schema (`label,message`) for quick inspection and testing.
- `raw/` *(gitignored)*: Created automatically when `src/data_loader.py` downloads and extracts the official dataset from UCI.

## Programmatic Download

Run the data loader module from the repository root (`SWYNEX-AI-Problem-Design/`):

```powershell
python -m src.data_loader
```
