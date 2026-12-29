# Cold, dew point and respiratory mortality in South Korea, 2014-2024

Analysis code only. No data or results are included.

Data: Statistics Korea cause-of-death microdata (https://mdis.kostat.go.kr, terms of use apply) and Korea Meteorological Administration daily observations (https://data.kma.go.kr).

1. Set `KMA_DAILY_PARQUET` and build the province-day weather panel with `build_shared_weather_panel()` in `p4_dlnm_tscc_core.py`.
2. Set `MDIS_MORTALITY_PARQUET`, `WEATHER_PANEL_PARQUET` and `OUT_DIR`, then run `python 01_analysis.py`.
3. Run `python 02_figures.py`.
