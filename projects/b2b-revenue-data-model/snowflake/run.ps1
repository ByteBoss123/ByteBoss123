# Load, build, test and verify on Snowflake. Run from the project folder in Windows PowerShell.
$ErrorActionPreference = "Stop"
foreach ($v in "ACCOUNT","USER","ROLE","WAREHOUSE","PRIVATE_KEY_PATH") {
  if (-not (Test-Path "env:SNOWFLAKE_$v")) { throw "Set SNOWFLAKE_$v first" }
}
python data/download.py;                                if ($LASTEXITCODE) { throw "download failed" }
python scripts/load_raw.py snowflake;                   if ($LASTEXITCODE) { throw "load failed" }
dbt build --profiles-dir profiles --target snowflake;   if ($LASTEXITCODE) { throw "dbt build failed" }
python snowflake/verify_snowflake.py;                   if ($LASTEXITCODE) { throw "values differ" }
