# Data

| File | Contents | Source |
| --- | --- | --- |
| `test_2026.npz` | For every 20 minutes of 2026: the state of the eight paths (`x`: 0 free, 1 blocked, 2 no image) and the forecast of the network (`p`, 0 to 255, first index after time: station on duty) | computed by this project from NOAA data |
| `bangladesh.json` | outline of Bangladesh | Natural Earth, public domain |
| `borders.json` | borders of the region | Natural Earth, public domain |

`download.py` fetches the raw data from the public archives:

- Cloud mask, cloud height and cloud optical depth of Himawari-8 and Himawari-9: [NOAA Himawari open data](https://registry.opendata.aws/noaa-himawari/)
- Forecasts of cloud cover: [NOAA GFS open data](https://registry.opendata.aws/noaa-gfs-bdp-pds/)
- Reports of weather observers: [NOAA Integrated Surface Database](https://registry.opendata.aws/noaa-isd/)
