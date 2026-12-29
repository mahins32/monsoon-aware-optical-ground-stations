<div align="center">

# Monsoon-Aware Laser Ground Stations

**Keeps a satellite laser link over Bangladesh alive by moving it between eight ground stations before the clouds arrive**

![Python](https://img.shields.io/badge/python-3.11%2B-257de0) ![PyTorch](https://img.shields.io/badge/cloud%20forecast-PyTorch-d9601a) ![Data](https://img.shields.io/badge/data-82%2C340%20Himawari--9%20images-1b8a6b) ![License](https://img.shields.io/badge/code-MIT-666666)

[Report (PDF)](report/monsoon_ground_stations_report.pdf) · [Word](report/monsoon_ground_stations_report.docx) · [Results](results/) · [Quick start](#quick-start)

![Replay of 12 August 2026: clouds, stations and the chosen link](figures/replay.gif)

*12 August 2026, real clouds. The link moves between stations every 20 minutes and never sees the present sky, only an image that is 40 minutes old.*

</div>

A cloud stops a laser link. In Bangladesh the monsoon brings clouds for four months, and the country is too small to place stations in another climate. This project measures, with more than three years of satellite images, how much of the monsoon a national network of ground stations can still use, and it builds the forecast and the planner that such a network needs.

## Main results

The whole year 2026 was kept for the test. Time in service, with the price of every move taken off:

| Method | Monsoon, one link | Monsoon, two links | Year, one link | Year, two links |
| --- | --- | --- | --- | --- |
| Best fixed station(s) | 39% | 62% | 65% | 81% |
| Official weather model (GFS) | 57% | 75% | 76% | 88% |
| Move when the link is blocked | 69% | 84% | 82% | 92% |
| Cloud motion between two images | 77% | 88% | 87% | 94% |
| Boosted trees | 77% | 88% | 88% | 94% |
| **Our network and planner** | **78%** | **88%** | **88%** | **94%** |
| Perfect foresight | 92% | 93% | 96% | 97% |

![Time in service for each month of 2026](figures/year.png)

- **Somewhere is almost always free.** At least one of the eight stations had a free path 93% of the monsoon.
- **Forecasts help, and simple ones help most.** Following the cloud motion gives nearly all of the gain. The network adds about one point with one link and nothing with two.
- **It holds in another year.** In the monsoon of 2022, seen by the older satellite Himawari-8, the network reaches 86% and 94% against 49% for one fixed station.
- **An idea that did not work.** A joint forecast for pairs of stations brings nothing over independent ones. After a good image, the forecast errors of two stations are almost unrelated (correlation 0.01).

> **Read this before using the numbers.** They assume a link that can lose 6 dB in thin ice cloud. With 10 dB the one-link result for the monsoon is 84%, with 3 dB 64%, and with almost no margin 30%. The satellite can also miss low cloud under ice cloud, which could bring 78% down to about 62%. [Section 7.4 of the report](report/monsoon_ground_stations_report.pdf) explains both.

## How it works

![System model: stations, beam geometry, timing, method and a real forecast](figures/system_model.png)

1. **Follow the beam.** The laser rises at about 47 degrees and the weather satellite looks at the clouds from the side. The path model computes where the beam meets each cloud, using the measured cloud height. Reading the pixel above the station gives the wrong answer 14% of the time in the monsoon.
2. **Forecast.** A small network (366,352 weights) reads the last four images and the official weather forecast. It returns the chance of a blocked path for all stations, 40 to 180 minutes after the image.
3. **Plan.** A backward pass over the next eight steps weighs the forecast against the price of a move (2 minutes) and picks one station or a pair.
4. **Repeat** every 20 minutes, with the delay of the real public satellite product.

The report proves that looking further ahead than the next step can bring at most the price of one move per decision. Fresh images matter more than long forecasts.

## What decides the result

![Service in the monsoon when one assumption changes](figures/stress.png)

![Free path in the monsoon, and places that are free when all eight stations are blocked](figures/places.png)

## Quick start

```bash
git clone https://github.com/mahins32/monsoon-aware-optical-ground-stations.git
cd monsoon-aware-optical-ground-stations
pip install -r requirements.txt

python replay.py          # repeats the one-link test of 2026 in a few seconds, no download
python -m pytest          # 14 tests
```

Open `demo/index.html` in a browser for the interactive replay of five days. It needs no server.

<details>
<summary><b>Run everything from the raw satellite data</b></summary>

No account and no GPU are needed. The clouds take about 17 GB on disk. Training one network takes about 50 minutes on four processor cores.

```bash
python download.py clouds
python download.py forecast --from 2023-08-19
python download.py ground
python build_dataset.py              # follows every beam through every image
python train.py --name joint
python train.py --name single --scenarios 1
python cover.py                      # the whole country, for the maps
python evaluate.py                   # test on 2026
python summarize.py
python truths.py && python stress.py
python ground.py && python observers.py
python make_figures.py && python make_demo.py
```

For the second test year, set `MONSOON_START=2022-01-01`, download 2022-01-01 to 2022-12-12 with `--work work2022`, build it, and run `evaluate.py` and `summarize.py` with `--part 2022 --out results/year2022`.

</details>

Use the path model for your own station:

```python
from monsoonlink import geometry as G

row, col = G.path_pixels(23.99, 90.38, 12.0)      # where the beam from Gazipur is at 12 km height
elevation, azimuth = G.elevation_azimuth(23.99, 90.38, G.BSAT)
```

## Repository

| Path | Contents |
| --- | --- |
| `monsoonlink/` | beam geometry, cloud loss, data, network, planner, simple methods |
| `download.py`, `build_dataset.py`, `train.py` | from the public archives to the trained network |
| `evaluate.py`, `summarize.py`, `stress.py`, `truths.py`, `cover.py` | tests and tables |
| `ground.py`, `observers.py` | comparison with weather observers on the ground |
| `replay.py`, `data/test_2026.npz` | repeats the test without a download |
| `demo/` | interactive replay |
| `results/` | trained networks and all numbers |
| `figures/system_model.drawio` | editable diagram, opens in [draw.io](https://app.diagrams.net) |
| `report/` | the full report with equations, proofs and references |

## Limits

There is no real laser terminal in this study, and the eight sites are examples. The sky is judged every 20 minutes. The depth of clouds is assumed, turbulence and rain are not modelled, and the price of a move is an assumption that is tested from 0 to 10 minutes. The public archive has a gap of 45 days at the end of 2025, inside the tuning period.

## Data and thanks

Cloud products, forecasts and ground reports are open data of NOAA. Borders are from Natural Earth. Details are in [data/README.md](data/README.md). The report lists the earlier work that this project builds on.

## Author

**Saiful Mahin**, Undergraduate student, Department of Electrical and Electronic Engineering, University of Asia Pacific, Dhaka, Bangladesh

Related projects: [power floor for safe optical links](https://github.com/mahins32/fso-safe-power-floor) · [risk-controlled modulation](https://github.com/mahins32/fso-risk-controlled-modulation) · [broken mirror finder](https://github.com/mahins32/optical-irs-fault-finder)

Code: MIT License
