# DA-LIW: recordings and evaluation

Supplementary material of the paper **Degeneracy-Aware Fusion of Laser Range Flow, Wheel Encoders and Gyroscope on a Four-Wheel Omnidirectional Robot** (manuscript, not yet peer reviewed).

A laser scanner alone loses distance in a long narrow corridor. Below, the robot drives through two of them. Black is the reference, blue is laser odometry (SRF + deskew), orange is wheel odometry (WO), green is DA-LIW, which fuses laser, wheels and gyroscope.

![Playback of Experiment 5 through the two narrow corridors](images/E5_narrow_corridors.gif)

**Video of all five experiments, English and Vietnamese captions: https://youtu.be/pHrv-keKk5A**

Contents: [Real robot](#recorded-on-a-real-robot) · [Run it](#run-it) · [Read the results](#read-the-results) · [Runs](#runs) · [Data files](#data-files) · [Topics](#topics-in-the-bags-ros-1)

## Recorded on a real robot

No run is simulated. The recordings of Experiments 2 to 5 come from this robot on the evening of 21 December 2026, on one floor of a university building; the turns of Experiment 1 in `bags/E1` were recorded on 14 December.

<img src="images/robot.jpg" alt="The four-wheel omnidirectional robot with its laser scanner, camera, computer, motor drivers, battery and wheels" width="420">

The photo was taken before these runs. The next pictures were taken during three of them. Top: the view of the camera on the robot. Bottom: the navigation screen of the robot at the same moment.

![Camera view and navigation screen during E3on, E4 and E5](images/onboard.jpg)

You can check this against the data:

* `python scripts/bag_info.py E5 bags/E5.bag` prints when a recording was made. The clock on the screen of the robot read 21:37, 21:47 and 21:57 in the pictures; E3on was recorded from 21:35 to 21:38, E4 from 21:40 to 21:53 and E5 from 21:56 to 22:10 (UTC+7).
* The same script prints the noise of the sensors. While the robot waits at a stop, the range of a laser beam varies by about 2 cm (standard deviation) and 4 to 10 % of the beams have no return.
* The images are single frames without people. The recordings contain no camera images, for privacy.

## Run it

You need Python 3.8 or newer. ROS is not needed. `ffmpeg` is needed only to make videos.

**1. Download** (about 120 MB)

```
git clone https://github.com/anhquyentp34/da-liw.git
cd da-liw
```

Without git: green button *Code*, then *Download ZIP*.

**2. Install**

```
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Recompute the tables of the paper** (seconds)

```
python scripts/reproduce_tables.py
```

The first lines are Table 1 and the last line must be `ALL NUMBERS AGREE WITH THE PAPER`:

```
TABLE 1  RMS end-of-leg position error (m); number of legs in the first line
                     E2 static (4)      E3 off (4)       E3 on (4)     E4 wide (6)   E4 other (18)   E5 narrow (5)   E5 other (12)
WO                            1.84            2.28            1.65            3.09            1.70            4.83            3.70
SRF + deskew                  0.31            1.92            1.12            0.84            0.07            2.81            0.10
DA-LIW w/o LiDAR              0.64            0.72            0.48            1.18            0.72            1.45            1.86
DA-LIW w/o wheel              0.26            2.07            1.05            0.71            0.10            2.32            0.18
DA-LIW                        0.26            1.03            0.74            0.60            0.28            0.89            0.31
```

**4. Start from a raw recording** (about a minute)

```
python scripts/bag_to_table.py E5 bags/E5.bag
```

This registers the laser scans to the map at every stop, without any odometry, and measures each odometry against it. The value of the paper stands in brackets:

```
RMS other (12 legs): WO 3.70 (3.70); SRF + deskew 0.10 (0.10); DA-LIW w/o LiDAR 1.86 (1.86); DA-LIW w/o wheel 0.18 (0.18); DA-LIW 0.31 (0.31)
RMS narrow (5 legs): WO 4.84 (4.83); SRF + deskew 2.81 (2.81); DA-LIW w/o LiDAR 1.45 (1.45); DA-LIW w/o wheel 2.32 (2.32); DA-LIW 0.89 (0.89)
```

The other runs work the same way: `E2`, `E2b`, `E3off`, `E3on`, `E4`.

**5. Replay the fusion filter** (about a minute)

```
python scripts/filter_replay.py
```

It repeats the paragraph "Covariance and wheel scale" of the paper and also ends with `ALL NUMBERS AGREE WITH THE PAPER`.

**6. Make the playback video yourself** (a few minutes, needs `ffmpeg`)

```
python scripts/bag_to_video.py E5 video/E5.mp4 bags/E5.bag --filter-bag bags/E5.bag
python scripts/turns_to_video.py video/E1.mp4 bags/E1
```

If a script stops with `ModuleNotFoundError`, step 2 was not done in this terminal.

## Read the results

**Tables.** A *leg* is the motion between two stops. Each odometry is aligned with the reference at the start of a leg, and its error is the distance to the reference at the end. Smaller is better. `narrow` are the legs through corridors 1.7 to 1.8 m wide, `wide` those through long corridors about 3 m wide, `other` all the rest. What to look for: in the narrow corridors SRF + deskew has 2.81 m and DA-LIW 0.89 m; elsewhere SRF + deskew is the better one, 0.07 to 0.10 m against 0.28 to 0.31 m.

**Playback.**

![One frame of the playback with numbered parts](images/playback.png)

1. The map with the path of every odometry. The square with four wheels is the robot according to the reference (0.50 m across), a pink ellipse is a person (0.70 x 0.35 m, a fixed size); on this map both are drawn larger than to scale. At every stop each odometry starts again from the reference, as for Table 1. S and 1 to 5 are the stops.
2. The colours: WO is wheels only, SRF + deskew is the laser corrected with the gyroscope, DA-LIW fuses all three.
3. λ says how poorly the laser sees the motion along the corridor. Large means almost blind in that direction.
4. The laser scan seen from the robot, to scale. In a corridor only two parallel walls are left.
5. The ellipse is the covariance that DA-LIW gives the laser velocity. It stretches along the corridor, so that the wheels take over there. Red points are removed as moving.
6. The distance of every odometry from the reference since the last stop. In this frame SRF + deskew has just lost more than 2 m in the first narrow corridor.

## Scripts

| Script | Starts from | What it does |
|---|---|---|
| `reproduce_tables.py` | poses at the stops and errors of the turns (`data/`) | recomputes every value of Tables 1 and 2 and the numbers of Experiments 1 to 5; marks each value that does not round to the printed one |
| `bag_to_table.py` | the recording and the map only | registers the scans to the map at every stop from a grid of poses and prints the error of every leg next to the value used in the paper |
| `filter_replay.py` | the recordings of Experiments 4 and 5 | replays the fusion filter with the published covariance, with constant ones and with a corrected wheel scale |
| `figure3.py` | the recordings of Experiments 4 and 5 and `data/figure3/` | recomputes the errors behind Fig. 3, with the dynamic scan filter off and on |
| `bag_to_video.py` | the recording, the map and `people.csv` | makes the playback of Experiments 2 to 5 |
| `turns_to_video.py` | the recordings of the turns and the map | makes the playback of Experiment 1 |
| `people.py` | the recordings and the map | finds people walking near the robot in the laser scans and writes `people.csv` |
| `bag_info.py` | the recording | date and time, rate of every topic, noise of the sensors at the stops |
| `make_release_bag.py` | the original recordings | documents how the files in `bags/` were cut out of the originals |

`bag_to_table.py` is a separate implementation of the registration. It was written for this package and does not share code with the one used for the paper, so small differences (about a centimetre) are expected. `filter_replay.py` is likewise a separate implementation of the filter that ran on the robot; its errors differ from the live ones by up to 0.05 m. It takes the output of SRF from the recordings and does not run SRF again.

## Runs

| Name | In the paper | Stops | Dynamic scan filter | People |
|---|---|---|---|---|
| E2 | Experiment 2, corridor C | 5 | off | nobody in the corridor; one person stays in the side passage at its start and shifts by about 1 m |
| E2b | Experiment 2, second run, navigated with DA-LIW w/o wheel | 5 | off | nobody in the corridor; one person stays in the side passage at its start |
| E3off | Experiment 3, corridor C, filter off | 5 | off | one person walks towards the robot and past it on every leg, then turns round and follows it for 3 to 12 s |
| E3on | Experiment 3, corridor C, filter on; replayed for Table 2 | 5 | on | one person walks towards the robot and past it on every leg; follows it for 8 to 9 s on legs 1 and 4 |
| E4 | Experiment 4, loop L, three laps | 25 | on | on many legs, see `people.csv` and `legs.csv` |
| E5 | Experiment 5, route R, three laps | 18 | on | in laps 2 and 3, see `people.csv`; one person follows the robot through the narrow corridor 5-S in lap 2, where the camera, which looks ahead, sees nobody |

In E2b the topic `/odometry/filtered` carries DA-LIW w/o wheel; DA-LIW itself was not computed in that run. Experiment 1 (in-place turns) is given as the error of every turn, and `bags/E1` holds the twelve turns of the second session, in the order of `turns.csv`.

Without the restarts at the stops the errors add up over a run. `bag_to_video.py --once` shows this: in E5 the drift at the stops reaches 11.8 m for SRF + deskew and 4.3 m for DA-LIW, because DA-LIW goes 0.7 to 1.0 m too far on each of the five legs through the narrow corridors, always in the same direction. While the robot navigates, a localizer corrects this drift with the map.

In the video the black path between the stops is the registration of the scans to the map, tracked from scan to scan. A leg on which this path misses the next stop is also tracked backwards from there, and the two parts are joined where they agree (one leg of E4). The paper uses the reference only at the stops.

## Data files

* `stops.csv`: the 63 stops: time window (s), waypoint, reference pose and the pose of every odometry (m, rad). `ref_corrected = 1` marks the one stop whose reference was replaced.
* `legs.csv`: for every leg its group in Table 1, the 90th percentile of the degeneracy measure, and for E4 and E5 for how long the camera of the robot saw a person, how close, and in which direction the person walked.
* `people.csv`: position (m) and direction of walking (rad) of every person in the map, found in the laser scans by `people.py`. A person is a small moving group of points in the free space of the map that walks at least 1.5 m. Someone who only stands is not listed.
* `reference_grid_check.csv`: the first registration and the one from the grid of poses at every stop, with the share of scan points within 0.15 m of the map for both.
* `filter_replay_E3on.csv`: Table 2.
* `figure3/*_tracks.csv`: the curves of Fig. 3 on the map (m): reference, WO, SRF + deskew with the filter off, DA-LIW with the filter off and on. Every curve starts again from the reference at every stop; a row of `nan` separates the legs.
* `figure3/*_srf_filter_off.csv`: output of SRF when it is run again on the deskewed scans without removing any beam: stamp, arrival time, pose, velocity, variance of the yaw and covariance of the increment.
* `srf_noise_replays_E5.csv`: along-axis error (% of the leg, negative: too short) of SRF + deskew on the five narrow legs of Experiment 5 in 32 replays: scans with moving points removed (`filter = on`) or not, 16 each; replay 0 uses the recorded ranges, the others add 0.1 mm of Gaussian noise. The largest loss is not repeatable, the sign is.
* `turns.csv`: Experiment 1, heading error (deg) after every turn: sessions 1 and 2, replayed with and without deskew, and the six turns with live deskew.
* `map/`: the occupancy map, 0.05 m per cell, built with Hector SLAM and cleaned by hand.

## Topics in the bags (ROS 1)

| Topic | Content |
|---|---|
| `/scan`, `/scan_deskewed` | laser scan as recorded, and after deskew |
| `/scan_srf` | scan after the dynamic scan filter (runs with the filter on) |
| `/zed_imu`, `/wheel_encoder_joint_states` | gyroscope; speeds of the four wheels |
| `/odom_wheel` | WO |
| `/odom_srf`, `/srf_cov_odo` | SRF + deskew; covariance of its solve (`c00 c01 c02 c11 c12 c22` after the time stamp) |
| `/re/odom_srf_raw`, `/re/odom_srf_desk` | only in `bags/E1`: SRF computed from the raw and from the deskewed scan of the same turn |
| `/odometry/filtered` | DA-LIW |
| `/odometry/filtered_si`, `/odometry/filtered_wi` | DA-LIW w/o wheel, DA-LIW w/o LiDAR |
| `/move_base/goal`, `/move_base/result` | waypoints and arrival |

`SHA256SUMS` lists the checksum of every file (`sha256sum -c SHA256SUMS`).
