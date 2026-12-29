---
title: "Keeping a Laser Link Alive Under Monsoon Cloud: Station Switching for Bangladesh From Real Satellite Images"
author:
- Saiful Mahin
- Undergraduate student, Department of Electrical and Electronic Engineering, University of Asia Pacific, Dhaka, Bangladesh
date: "Technical report, 29 December 2026"
abstract: |
  Clouds stop a laser link between a satellite and the ground, and in Bangladesh the monsoon brings clouds for four months. This report measures how well a national network of eight ground stations could keep such a link alive. It uses 82,340 real images of the weather satellite Himawari-9 from August 2023 to December 2026. The slanted path of the laser is followed through the measured cloud heights, a small neural network forecasts the next three hours, and a planner picks one or two stations every 20 minutes. The newest image it may use is 40 minutes old, as in real operation. In the monsoon of 2026, which was kept for the test, one fixed station would have served 39% of the time. The planner reaches 78% with one link and 88% with two. Perfect foresight would give 92% and 93%. Forecasting cloud motion brings most of the gain, and the network adds about one point to the best simple methods. These figures assume a link that can lose 6 dB in thin ice cloud. Without that margin the planner falls to 30% in the monsoon, so the power reserve matters as much as the choice of stations. The code, the test data and an interactive replay are open.
---

# 1 Introduction

A laser link between a satellite and the ground carries far more data than a radio link, but a cloud stops it. The usual answer is site diversity: build several ground stations and use one that has a free path to the satellite. Networks across Europe or Australia reach high availability this way [1], [2]. They can place stations a thousand kilometres apart, in different climates.

Bangladesh cannot. The country is about 600 km long, and from June to September the monsoon covers all of it. A designer who looks at yearly averages may conclude that a national laser network makes no sense. This report checks that with measurements. It asks two questions. How often does at least one place in Bangladesh have a free path to a geostationary satellite? And how much of that time can a real operator use, when the newest cloud image is already 40 minutes old and every change of station costs time?

The study uses 82,340 images of the weather satellite Himawari-9, taken every 20 minutes between August 2023 and December 2026. The satellite is assumed to stand at 119.1° east, the slot of Bangladesh Satellite-1. The eight stations are placed at existing satellite stations, cable landings and regional cities. No laser terminal exists there today, so this is a study of what the sky would allow.

The report makes four contributions.

1. A path model that follows the slanted laser beam through the cloud image. It uses the measured height of the clouds and the exact viewing geometry of both satellites. The common shortcut, reading the pixel above the station, gives the wrong answer 14% of the time in the monsoon.
2. A small network that forecasts the next three hours for all stations together as a mixture of sky scenarios, and a test of the idea that such a joint forecast helps to choose pairs of stations. The answer is no, and the report explains why.
3. A planner that turns the forecast into station choices, for one link or for two links at a time, with a price on every move. A short proof shows how much planning far ahead can bring at most.
4. A test on the whole year 2026, which was not used in training, against seven simpler methods and against perfect foresight. Further tests use the year 2022 seen by an older satellite and the reports of weather observers on the ground. They show which assumptions the result depends on.

# 2 Closest earlier work

Table 1 lists the nearest studies. Most of them choose where to build stations and use past cloud statistics. Fuchs and Moll [1] use five years of Meteosat cloud masks for networks in Germany, Europe and the world. Birch et al. [2] do the same for Australia and New Zealand and treat the correlation between stations. Lyras et al. [3] choose the best stations for each month. A commercial study by Miratlas [4] covers Southeast Asia, includes two sites in Bangladesh, and finds that outages gather between June and September. None of these four decides which station to use at a given moment.

Fewer works act on forecasts. Polnik et al. [5] schedule downlinks of one satellite over the United Kingdom with official weather forecasts and robust optimisation. Lyu et al. [6] schedule downlinks when the availability of the link is uncertain. Wu et al. [7] forecast cloud images over Nanjing and Beijing for laser links, but their abstract reports no station switching. Fettes et al. [8] train a learning agent that uses or skips single satellite passes over Canada from cloud forecasts, with one station in view at a time. For radio feeder links, switching between gateways under rain is well studied [9]. Perlot et al. [10] noted for optical feeder links that an outage should be predicted about 10 minutes ahead.

Table: Table 1. The closest works.

| Work | Region | Sky data | Decides |
|:----------------------|:-------------------------|:------------------------------|:-------------------------------|
| Fuchs and Moll [1] | Germany, Europe, world | satellite, 5 years | where to build |
| Birch et al. [2] | Australia, New Zealand | satellite and reanalysis | where to build |
| Miratlas [4] | Southeast Asia | 5 years of climate data | where to build |
| Polnik et al. [5] | United Kingdom | weather forecasts | downlink schedule |
| Wu et al. [7] | Nanjing, Beijing | cloud images | forecast only |
| Fettes et al. [8] | Canada | weather forecasts | use or skip a pass |
| This report | Bangladesh | satellite, 3.3 years, 20 minutes | station for the next 20 minutes |

To our knowledge this is the first open study of forecast-based station switching under the monsoon, and the first that tests it with the delay of a real satellite product and a path that follows the slant of the beam. We found no earlier one in our searches, which cannot prove that none exists.

# 3 System model

Figure 1 shows the link and the method.

## 3.1 The path through the cloud image

A weather satellite sees a cloud from the side. Himawari-9 stands at 140.7° east, only about 28° above the horizon of Bangladesh. A cloud at 12 km is drawn almost 20 km away from the ground point below it. The laser path is slanted too, at about 47°. The first effect is known as parallax and is often corrected in weather maps [11]. Here both effects have to be combined.

Let the path from station $n$ reach height $h$ at the point $P_n(h)$. This point is computed on the WGS84 ellipsoid and projected into the image, which gives the pixel $q_n(h)$. The image product [12], [13] gives for every pixel the cloud mask, the height $z(q)$ of the cloud top and its optical depth $\tau(q)$. The path meets the cloud of a pixel when $h$ lies between the top and a depth $d=2$ km below it. The loss is

EQ $A_n=\dfrac{4.34}{\sin \theta_n}\;\underset{h}{\max}\left\{\tau\left(q_n(h)\right):\; z\left(q_n(h)\right)-d\le h\le z\left(q_n(h)\right)\right\}$

in dB, where $\theta_n$ is the elevation of the path. Both satellites stand above the equator. The path is therefore drawn along one image row, and only the column changes with height.

![Figure 1. System model. (a) A geostationary satellite can reach eight stations. One or two links are active. (b) The laser path and the view of the weather satellite cross a cloud at different places. (c) What is known at the moment of a decision. (d) From images to a station. (e) The scenario forecast.](figures/system_model.png){width=16.4cm}

Thin ice cloud weakens a laser beam without stopping it, and link designs can keep some margin for it [14], [15]. Water cloud stops it. The infrared optical depth of a warm pixel is often low because small cumulus fills only a part of the pixel. This must not be read as a thin cloud. We therefore treat every cloud with a top below 8 km as fully blocking, and use the optical depth only above. A path counts as blocked, $x_n=1$, when the loss is above 6 dB:

EQ $x_n=1\text{ if }A_n>6\text{ dB},\quad x_n=0\text{ otherwise}$

Section 7.5 changes all of these assumptions.

## 3.2 What is known and when

The file times of the public archive show how late the images are. An image that starts at 06:00 is public at about 06:22. A decision at 06:25 sets the link for the interval from 06:30 to 06:50, whose sky is judged by the image of 06:40. So the newest usable image is always 40 minutes old. The station on duty knows a little more, because it sees its own link. We give its state of 20 minutes ago to every method.

## 3.3 What a move costs

Changing the station means pointing the satellite terminal, finding the beam and rerouting the traffic. We charge 2 of the 20 minutes, $c=0.1$. With one link, the service of a step after a move from station $a'$ to $a$ is

EQ $S(a',a)=(1-x_a)\,(1-c\,m)$

where $m=1$ for a move and $m=0$ otherwise. With two links the data flows as long as one path is free. If one of the two links moves, the other carries the data alone for the share $c$ of the step.

# 4 Forecast

## 4.1 Sky scenarios

Clouds over neighbouring stations are related, and the relation changes with the weather. A front blocks all stations at once, while afternoon showers leave gaps. For two links, the forecast should say how likely it is that a pair of stations fails together. We write the state of all eight stations at step $l$ as a mixture of $W=8$ scenarios:

EQ $P(x_1,\ldots,x_8)=\sum_{w=1}^{W}\pi_{w}\prod_{n=1}^{8}q_{wn}^{\,x_n}\,(1-q_{wn})^{1-x_n}$

Here $\pi_w$ is the weight of scenario $w$, and $q_{wn}$ is the chance that station $n$ is blocked in it. Both depend on the images and on the step. Inside a scenario the stations are independent, but their mixture is not. Two numbers follow at once, the chance that one station is blocked and the chance that two are blocked together:

EQ $p_n=\sum_{w}\pi_w\,q_{wn},\qquad p_{ij}=\sum_{w}\pi_w\,q_{wi}\,q_{wj}$

With $W=1$ the forecast treats the stations as independent.

## 4.2 Network and training

The network has 366,352 weights. A convolutional part reads the last four images as coarse maps of blocked paths, cloud height and thin cloud over an area of about 1700 km by 900 km. For each station it returns the values around the station at three scales. They are joined with the exact path state in the last four images, the share of blocked paths within 10 to 200 km, the newest official forecast of the American weather service (GFS) that was public at the time, the hour and the season, and the live state of the own link. A second part mixes the eight stations and returns $\pi$ and $q$ for the steps 40 to 180 minutes after the newest image.

Training minimises the joint negative log likelihood of (4). This is a proper score, so an honest forecast is the best one [16]. Two tricks help. In half of the samples the whole network of stations is shifted by up to 200 km, which gives the model more skies to learn from. And the live state is shown for zero, one or two random stations, so the same network can be asked for any station on duty. Training used August 2023 to May 2025. June to December 2025 decided when to stop. The year 2026 was kept for the test.

# 5 Planning

## 5.1 The rule

The clouds do not react to the choice of a station. A plan for a given forecast therefore needs only one backward pass over the steps $l$. With the expected service $E[S_l]$ from (3) and (5),

EQ $V_l(a')=\underset{a}{\max}\left\{E\left[S_l(a',a)\right]+V_{l+1}(a)\right\}$

and $V=0$ after the last step. The operator makes the first move of the plan and plans again when the next image arrives. For two links, $a$ runs over the 28 pairs of stations.

## 5.2 How much can planning ahead bring?

**Proposition 1.** For the same forecast and any two stations $a'$ and $a''$ on duty, $V_l(a')$ and $V_l(a'')$ differ by at most $c$. An operator who looks only at the next step, with its move price, loses at most $c$ per decision compared with the full plan.

*Proof.* Start at $a''$ and copy the best move from $a'$. The service differs only by the price of a move, which is at most $c$, and afterwards both are at the same station. This gives the first claim. Let $g$ be the best choice for the next step alone and $a$ the first move of the full plan. The service of the next step is at least as high with $g$ as with $a$. By the first claim, the value of the remaining steps is lower by at most $c$. ∎

With $c=0.1$ the whole gain from looking beyond the next 20 minutes is at most 2 minutes per decision. The next step is what counts, and it lies 40 minutes after the newest image. This is why the delay of the images matters more than a long forecast.

## 5.3 When do pairs need a joint forecast?

**Proposition 2.** Let $r_{ij}=p_{ij}-p_i\,p_j$ be the part of a double outage that independent forecasts miss. An operator who picks the pair with the smallest product $p_i\,p_j$ loses at most $r_{ij}-r_{kl}$ compared with the best pair $k,l$.

*Proof.* The chosen pair satisfies $p_i\,p_j\le p_k\,p_l$. Add $r_{ij}$ on both sides and use $p_{kl}=p_k\,p_l+r_{kl}$. ∎

The loss is zero when all pairs are related in the same way, however strong the relation is. A joint forecast pays only when the relation differs between pairs. Section 7.3 measures this.

## 5.4 The ceiling

No planner can serve when all stations are blocked. With perfect foresight the best schedule follows from the same backward pass with the true states in place of the forecast. We report results against this ceiling, and against the share of time in which any place in Bangladesh has a free path.

# 6 Data and methods to compare with

The cloud maps come from the public archive of the American weather agency NOAA [17]. Each image covers Bangladesh and a wide area around it with pixels of about 2 km below the satellite, which grow towards the edge of its view. Table 2 lists the periods. The archive has no cloud product between 12 October and 25 November 2025, a gap of 45 days that falls into the tuning period.

Table: Table 2. The data.

| Period | Images | Satellite | Use |
|:------------------------------|:---------|:--------------|:-----------------------------|
| August 2023 to May 2025 | 45,297 | Himawari-9 | training |
| June to December 2025 | 11,755 | Himawari-9 | when to stop training |
| January to 28 December 2026 | 25,288 | Himawari-9 | test |
| January to 12 December 2022 | 23,982 | Himawari-8 | second test |

Every method sees the same images, the same live state of its own link and the same price of a move. The simple ones are:

- fixed station, the best one in the training period
- station of the month, the best one for each calendar month in the training period
- weather model, the official GFS forecast of cloud cover turned into a chance of a blocked path
- move when blocked, which stays until its own link fails and then takes a station that was free in the last image
- last image, which assumes that the sky stays as it was, with chances learned from the training period
- moving clouds, which measures the motion of the clouds between two images, looks upstream, and turns the result into a chance with logistic regression
- boosted trees, a standard machine learning method that gets the cloud motion, the surroundings of the station in the last images, the weather forecast and the clock.

The weather model, the last image, the moving clouds and the trees use the same planner as our network. For two links, the fixed method takes the best fixed pair. Perfect foresight knows the whole future and is the ceiling. Service is the share of time in which data flows, with the price of moves taken off. The 95% intervals come from drawing whole weeks with replacement, because the weather of one hour is close to that of the next.

# 7 Results

## 7.1 How cloudy is Bangladesh for a laser?

In the monsoon of 2026 a single station had a free path between 32% (Cox's Bazar) and 47% (Rangpur) of the time. In winter it was 82% to 92%. The country as a whole looks better. At least one of the eight stations was free 93.1% of the time in the monsoon and 96.5% over the year. Somewhere in the country, on at least 1% of its area, the path was free in 99.6% of the monsoon images. The monsoon closes single stations for hours, but it hardly ever closes the whole country.

Reading the pixel above the station in place of the slanted path gives the wrong state 14% of the time in the monsoon and 4% in winter. When this shortcut says that a monsoon path is free, the path is blocked in 19% of the cases. An operator with images that arrive at once would lose a lot by it: picking a free station would work 80% of the time with the shortcut and 93% with the path model. With images that are 40 minutes old, the clouds have moved on and the two are almost equal, 67% and 68%. The geometry only pays together with fresh images or a forecast.

## 7.2 Main result

Table 3 and Figure 2 give the service of all methods in 2026. In the monsoon, one fixed station serves 39.0% of the time. Reacting to the own link brings 68.8%. Our network with the planner brings 78.2%, with an interval from 73.3% to 83.3%. A second link raises this to 88.2%. Both are far above the fixed stations and below the ceiling of 92.1% and 93.1%.

Table: Table 3. Time in service in 2026 (%) and moves per day in the monsoon.

| Method | 1 link, year | 1 link, monsoon | Moves | 2 links, year | 2 links, monsoon | Moves |
|:------------------------|:------|:---------|:------|:------|:---------|:------|
| Fixed station | 65.1 | 39.0 | 0.0 | 80.6 | 62.2 | 0.0 |
| Station of the month | 68.3 | 45.2 | 0.0 | – | – | – |
| Weather model (GFS) | 76.3 | 57.1 | 30.5 | 87.7 | 74.9 | 61.8 |
| Move when blocked | 82.2 | 68.8 | 11.0 | 91.8 | 83.8 | 24.7 |
| Last image | 82.3 | 69.2 | 22.0 | 91.6 | 83.2 | 44.0 |
| Moving clouds | 87.3 | 76.9 | 14.6 | 93.9 | 88.1 | 24.8 |
| Boosted trees | 87.7 | 77.1 | 18.2 | 94.1 | 88.3 | 29.7 |
| Network, one scenario | 88.2 | 78.4 | 15.9 | 94.1 | 88.3 | 26.7 |
| Network, 8 scenarios | 88.2 | 78.2 | 15.8 | 94.1 | 88.2 | 26.6 |
| Perfect foresight | 96.0 | 92.1 | 9.2 | 96.5 | 93.1 | 5.4 |

![Figure 2. Time in service from June to September 2026. The black lines are 95% intervals.](figures/methods.png){width=15.6cm}

![Figure 3. Time in service for each month of 2026.](figures/year.png){width=14.2cm}

The step from reacting to forecasting is worth 8 to 9 points with one link. Most of it comes from knowing where the clouds go. Simple cloud motion reaches 76.9% and boosted trees 77.1%. The network adds 1.1 points to the trees (interval 0.5 to 1.6) and needs fewer moves, 15.8 per day against 18.2. With two links it has no advantage over either of them. A user who wants the simplest system that works can take the moving clouds.

Of the monsoon time that one link loses, 8 points could not be served by any plan with these eight stations. The other 14 points are lost mainly because the sky changes within the 40 minutes after the image.

## 7.3 The forecast, and why the joint one does not help

Figure 4 shows the quality of the forecast. The network has the lowest error at every lead time, and its chances can be taken at face value: when it says 70%, the path is blocked about 70% of the time.

![Figure 4. (a) Mean squared error of the forecast chance (Brier score, lower is better). (b) Forecast chance against reality, 40 minutes after the image. (c) Average correlation between two stations in 2026, for the state of the sky after the monthly mean is removed and for what the forecast got wrong.](figures/forecast.png){width=16.2cm}

The eight scenarios were meant to help in choosing pairs. They do not. The network with one scenario, which treats the stations as independent, serves the same share of time within the uncertainty. Figure 4(c) shows the reason. The states of two stations are related, with an average correlation of 0.16. But the images already tell the network what is common to both. What remains unknown is where each small cloud goes, and this is almost independent between stations that lie 100 km or more apart: the correlation of the errors is 0.01. In the terms of Proposition 2, all $r_{ij}$ are close to zero. We keep the joint network as the main model because it was chosen before the test, on the tuning period. For a new system we would take the simpler one.

## 7.4 A second year and people on the ground

The year 2022 was seen by the older satellite Himawari-8 and lies before all training data. Table 4 shows the same order of methods. The monsoon of 2022 had less cloud in these data, so all values are higher.

Table: Table 4. Time in service in the monsoon (%), two different years.

| Method | 1 link, 2022 | 1 link, 2026 | 2 links, 2022 | 2 links, 2026 |
|:------------------------|:-------------|:-------------|:-------------|:-------------|
| Fixed station | 49.2 | 39.0 | 75.2 | 62.2 |
| Move when blocked | 77.2 | 68.8 | 91.7 | 83.8 |
| Moving clouds | 85.1 | 76.9 | 94.1 | 88.1 |
| Boosted trees | 85.2 | 77.1 | 94.2 | 88.3 |
| Network, 8 scenarios | 85.6 | 78.2 | 94.3 | 88.2 |
| Perfect foresight | 96.4 | 92.1 | 97.1 | 93.1 |

The state of the sky and the input of the forecast come from the same satellite product. An error of the product would stay hidden. We therefore compared it with 124,673 reports of weather observers at 37 stations in and around Bangladesh [18] from August 2023 to August 2025. The monthly mean cloud cover of a station agrees well, with a correlation of 0.80 and a bias of 2 percentage points. Single reports agree less (correlation 0.57), as expected when a person looks at the whole sky and a satellite at a few pixels. When observers report a fully covered sky, the satellite sees more than half of the area covered in 92% of the cases.

A second check asks what observers saw at the station that the planner had chosen. In June to August 2025 there are 607 such reports. Observers saw 71% of the sky covered at the chosen station and 85% at the fixed one, so the planner does find the better skies. But 71% is far from clear. The satellite itself reports 82% cloud around the chosen station at these times, and still calls the path free in 78% of them. The difference is thin ice cloud. It counts as cloud for a person, and the 6 dB margin lets the beam pass.

This limits the main result in two ways. First, it depends on the margin, which the next section shows. Second, observers saw low cloud over a third of the sky at the times when our path counted as free. Under ice cloud the satellite may not see this lower layer. If it blocked a third of all paths through thin ice cloud, the service of one link in the monsoon would drop from 78% to about 62%, and that of the fixed station from 39% to about 30%. We take this as a cautious lower estimate for a link with a 6 dB margin. A cloud radar or a lidar at one site could settle the question.

## 7.5 What the result depends on

Figure 5 changes the assumptions one at a time.

![Figure 5. Service in the monsoon of 2026 when one assumption changes. (d) First four points: the ice cloud loss that the link can carry. Last two: the assumed depth of a cloud. The network was not trained again.](figures/stress.png){width=16.2cm}

The margin for thin ice cloud matters most. A link that can lose 10 dB would serve 84% of the monsoon with one link, one that can lose 3 dB 64%, and one with almost no reserve (0.5 dB) 30%. The ceiling falls as well: with 0.5 dB, at least one of the eight stations is free only 54% of the time. The network was trained for 6 dB, so a network trained for a smaller margin may do somewhat better than these values.

The age of the image comes next. Every further 20 minutes costs 2 to 3 points with one link and 1 to 1.5 points with two. The price of a move matters less. If a move costs 10 minutes in place of 2, one link still reaches 73%. Losing half of all images costs 3 points. The loss of any single station costs 1 to 3 points, most for Rangpur in the north. A cloud depth of 1 km or 4 km in place of 2 km changes the result by 1 to 2 points, and moving the limit for ice cloud from 8 km to 6 or 10 km by 2 to 3 points.

## 7.6 Where would a ninth station help?

A new station is useful when it is free while all others are blocked. Figure 6 shows this for the monsoons of 2023 to 2026, in 2197 such images. Inside the country the best place is the north-west corner near 25.8° N, 88.1° E, in the area of Thakurgaon. It is free in 29% of these moments, against 11% for a typical place in the country. Places further west do better still. A station shared with a neighbouring country would help more than another one inside Bangladesh.

![Figure 6. (a) Share of the monsoon with a free path. (b) How often a place is free when all eight stations (white dots) are blocked. White corners lie outside the data used here.](figures/places.png){width=16.2cm}

# 8 Discussion

For a designer, the results set an order of priorities. A second link brings about 10 points in the monsoon. Forecasting in place of reacting brings 9. A margin of 10 dB in place of 3 dB brings about 20, more than either. Faster images bring 2 to 3 points for every 20 minutes. Extra stations inside the country come last. Even the best ninth site could add only about 2 points.

The two propositions agree with the measurements. Looking further ahead than one step can bring at most 2 minutes per decision, so a long forecast has little to offer, and a fresh image has more. Pairs need a joint forecast only when the relation between stations differs from pair to pair after the image is known, and here almost no relation is left.

Even two planned links lose the connection about 12% of the time in the monsoon. A laser network in Bangladesh would need a radio link as reserve, or traffic that can wait.

## Limits

- No laser terminal was used, and none of the eight sites has one. The sites are examples near known facilities.
- The sky is judged once every 20 minutes. Shorter gaps and shorter blockages are not seen.
- A satellite sees the top of the clouds. Their depth is assumed, and low cloud under ice cloud can be missed (Section 7.4).
- Turbulence, rain, haze and the pointing of the terminal are not part of the model. They would lower all values.
- The price of a move is an assumption, tested from 0 to 10 minutes.
- The test covers two years. The monsoon changes from year to year, and the fixed station moved from 49% in 2022 to 39% in 2026.
- The satellite stands at a fixed place in the sky. Satellites in low orbit need a different planner.

# 9 Conclusion

The monsoon does not rule out a laser link for Bangladesh, but it sets clear conditions. With eight stations, two links, images every 20 minutes and a link that can lose 6 dB in thin ice cloud, the measured skies of 2026 would have allowed service 88% of the time in the monsoon and 94% over the year. One fixed station would have reached 39% and 65%. Simple cloud motion gives most of this gain. The next steps are a measurement of low cloud under ice cloud at one site, and a test with a real receiver.

# Code and data

The code, the trained networks, the test year for the replay and the diagram source are at https://github.com/mahins32/monsoon-aware-optical-ground-stations. The command `python replay.py` repeats the one-link result of 2026 in a few seconds without any download. The scripts for the full chain fetch the satellite, forecast and ground data from public archives.

# Acknowledgment

The cloud products and forecasts are open data of NOAA. The borders come from Natural Earth. The author used Claude, an AI assistant by Anthropic, for help with the code, the experiments and the text.

# References

::: {custom-style="Reference"}
[1] C. Fuchs and F. Moll, "Ground Station Network Optimization for Space-to-Ground Optical Communication Links," *Journal of Optical Communications and Networking*, vol. 7, no. 12, p. 1148, 2015, doi: 10.1364/jocn.7.001148.

[2] M. Birch et al., "Availability, outage, and capacity of spatially correlated, Australasian free-space optical networks," *Journal of Optical Communications and Networking*, vol. 15, no. 7, pp. 415–430, 2023, doi: 10.1364/jocn.480805.

[3] N. K. Lyras, C. N. Efrem, C. I. Kourogiorgas, and A. D. Panagopoulos, "Optimum Monthly Based Selection of Ground Stations for Optical Satellite Networks," *IEEE Communications Letters*, vol. 22, no. 6, pp. 1192–1195, 2018, doi: 10.1109/lcomm.2018.2819174.

[4] Miratlas, "OGS network in Southeast Asia," 8 September 2026. Available: https://miratlas.com/storage/assets/20260908-ogs-network-in-southeast-asia-zn7603.pdf

[5] M. Polnik, A. Arulselvan, and A. Riccardi, "Scheduling Space-to-Ground Optical Communication Under Cloud Cover Uncertainty," *IEEE Transactions on Aerospace and Electronic Systems*, vol. 57, no. 5, pp. 2838–2849, 2021, doi: 10.1109/taes.2021.3069286.

[6] P. Lyu, K. Zhao, S. Wang, and H. Zhao, "Space-to-Ground Optical Communication Downlink Scheduling Under Uncertainty of Link Availability," *IEEE Communications Letters*, vol. 29, no. 5, pp. 1136–1140, 2025, doi: 10.1109/lcomm.2025.3555945.

[7] X. Wu, X. Meng, Y. Zhong, W. Li, and K. Zhao, "An Adaptive Cloud Prediction Network for Supporting Space-Ground Laser Communication Links," SAE Technical Paper 2026-99-2982, 2026.

[8] E. Fettes et al., "Energy-Efficient Satellite IoT Optical Downlinks Using Weather-Adaptive Reinforcement Learning," arXiv:2501.11198, 2025.

[9] A. Gharanjik, B. S. M. R. Rao, P. Arapoglou, and B. Ottersten, "Gateway Switching in Q/V Band Satellite Feeder Links," *IEEE Communications Letters*, vol. 17, no. 7, pp. 1384–1387, 2013, doi: 10.1109/lcomm.2013.052413.130632.

[10] N. Perlot et al., "Optical GEO feeder link design," in *Future Network & MobileSummit*, 2012. Available: https://elib.dlr.de/75783/1/2012_Perlot_FNMS_GEOfeederLink.pdf

[11] T. Bieliński, "A Parallax Shift Effect Correction Based on Cloud Height for Geostationary Satellites and Radar Observations," *Remote Sensing*, vol. 12, no. 3, p. 365, 2020, doi: 10.3390/rs12030365.

[12] A. K. Heidinger, A. T. Evan, M. J. Foster, and A. Walther, "A Naive Bayesian Cloud-Detection Scheme Derived from CALIPSO and Applied within PATMOS-x," *Journal of Applied Meteorology and Climatology*, vol. 51, no. 6, pp. 1129–1144, 2012, doi: 10.1175/jamc-d-11-02.1.

[13] A. K. Heidinger and M. J. Pavolonis, "Gazing at Cirrus Clouds for 25 Years through a Split Window. Part I: Methodology," *Journal of Applied Meteorology and Climatology*, vol. 48, no. 6, pp. 1100–1116, 2009, doi: 10.1175/2008jamc1882.1.

[14] P. W. Nugent, J. A. Shaw, and S. Piazzolla, "Infrared cloud imaging in support of Earth-space optical communication," *Optics Express*, vol. 17, no. 10, p. 7862, 2009, doi: 10.1364/oe.17.007862.

[15] S. Poulenard et al., "High altitude clouds impacts on the design of optical feeder link and optical ground station network for future broadband satellite services," *Proceedings of SPIE*, vol. 8971, 897107, 2014, doi: 10.1117/12.2038486.

[16] T. Gneiting and A. E. Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation," *Journal of the American Statistical Association*, vol. 102, no. 477, pp. 359–378, 2007, doi: 10.1198/016214506000001437.

[17] NOAA, "Himawari-8/9 cloud products," NOAA Open Data Dissemination, https://registry.opendata.aws/noaa-himawari/.

[18] A. Smith, N. Lott, and R. Vose, "The Integrated Surface Database: Recent Developments and Partnerships," *Bulletin of the American Meteorological Society*, vol. 92, no. 6, pp. 704–708, 2011, doi: 10.1175/2011bams3015.1.
:::
