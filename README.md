# Data Science Project Template

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Cloudflare R2](https://img.shields.io/badge/Cloudflare_R2-F38020?style=for-the-badge&logo=cloudflare&logoColor=white)

A template repository for data science projects that run entirely online. Code lives in GitHub and runs in GitHub Codespaces, while data is stored centrally in a Cloudflare R2 bucket and read with DuckDB, so no project files or data are kept on a local machine.

## Overview

The template emphasises:

- **Isolated environments:** each project gets its own dev container and `requirements.txt`.
- **Central data store:** all datasets are Parquet files in the R2 bucket `ds-data`, shared across projects.
- **Fast reads:** DuckDB pushes column and row filters down to the Parquet scan, so only the required data is downloaded.
- **Claude Code ready:** `CLAUDE.md` gives Claude Code the data access rules for every project.

## Project Structure

```
.devcontainer/
    devcontainer.json      # Python 3.12 image, installs requirements and Claude Code
notebooks/                 # One notebook per step
src/
    __init__.py
    data_io.py             # get_connection(), load_data(), save_data()
CLAUDE.md                  # Data access rules for Claude Code
requirements.txt
```

## Usage

**New project:** select **Use this template**, create a private repository, then add it to the repository access of the Codespaces secrets `R2_ACCOUNT_ID`, `R2_KEY_ID` and `R2_SECRET`.

**(Example) Read and write data:**

```python
from src.data_io import get_connection, load_data, save_data

con = get_connection()
df = load_data(con = con, path = "raw/loan_transaction/")
save_data(con = con, df = df, path = "processed/<dataset_name>")
```

> Note: one dataset per folder. `save_data()` names each file after its folder, e.g. `processed/pd_sample/pd_sample.parquet`.

## License

MIT · Built for learning purposes
