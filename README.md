# DA-LIW: recordings and evaluation

Supplementary material of the paper **Degeneracy-Aware Fusion of Laser Range Flow, Wheel Encoders and Gyroscope on a Four-Wheel Omnidirectional Robot** (manuscript, not yet peer reviewed).

Video of Experiments 2 to 5, with English and Vietnamese captions: https://youtu.be/d7aQZIBdqX8

Everything here runs with Python 3.8 or newer on any computer. ROS is not needed. `bag_to_video.py` also needs `ffmpeg`.

```
git clone https://github.com/anhquyentp34/da-liw.git && cd da-liw      # about 115 MB
pip install -r requirements.txt
python scripts/reproduce_tables.py                               # seconds: Tables 1 and 2 and the numbers in the text
python scripts/bag_to_table.py E5 bags/E5.bag                    # about a minute: raw recording -> reference -> leg errors
python scripts/filter_replay.py                                  # about a minute: replays the fusion, covariance and wheel scale
python scripts/bag_to_video.py E5 video/E5.mp4 bags/E5.bag       # a few minutes: playback of the recording
```

| Script | Starts from | What it checks |
|---|---|---|
| `reproduce_tables.py` | poses at the stops and errors of the turns (`data/`) | recomputes every value of Tables 1 and 2 and the numbers of Experiments 1 to 5; prints `ALL NUMBERS AGREE WITH THE PAPER` or marks each value that does not round to the printed one |
| `bag_to_table.py` | the recording and the map only | registers the scans to the map at every stop from a grid of poses, without any odometry, reads each odometry at the same stops and prints the error of every leg next to the value used in the paper |
| `filter_replay.py` | the recordings of Experiments 4 and 5 | replays the fusion filter with the published covariance, with constant ones and with a corrected wheel scale, and compares the errors with the paragraph "Covariance and wheel scale" |
| `bag_to_video.py` | the recording and the map only | shows the map, the scan, the reference and the odometries, their distance from the reference, and the degeneracy of the range-flow solve |
| `make_release_bag.py` | the original recordings | documents how the files in `bags/` were cut out of the originals |

`bag_to_table.py` is a separate implementation of the registration. It was written for this package and does not share code with the one used for the paper, so small differences (about a centimetre) are expected. `filter_replay.py` is likewise a separate implementation of the filter that ran on the robot; its errors differ from the live ones by up to 0.05 m. It takes the output of SRF from the recordings and does not run SRF again.

## Runs

| Name | In the paper | Stops | Dynamic scan filter | People |
|---|---|---|---|---|
| E2 | Experiment 2, corridor C | 5 | off | nobody in the corridor; one person stays in the side passage at its start and shifts by about 1 m |
| E2b | Experiment 2, second run, navigated with DA-LIW w/o wheel | 5 | off | nobody in the corridor; one person stays in the side passage at its start |
| E3off | Experiment 3, corridor C, filter off | 5 | off | walks towards the robot on every leg |
| E3on | Experiment 3, corridor C, filter on; replayed for Table 2 | 5 | on | walks towards the robot on every leg |
| E4 | Experiment 4, loop L, three laps | 25 | on | on some legs, see `legs.csv` |
| E5 | Experiment 5, route R, three laps | 18 | on | on some legs, see `legs.csv` |

In E2b the topic `/odometry/filtered` carries DA-LIW w/o wheel; DA-LIW itself was not computed in that run. Experiment 1 (in-place turns) is given as the error of every turn.

In the video the black path between the stops is the registration of the scans to the map, tracked from scan to scan. The paper uses the reference only at the stops.

## Data files

* `stops.csv`: the 63 stops: time window (s), waypoint, reference pose and the pose of every odometry (m, rad). `ref_corrected = 1` marks the one stop whose reference was replaced.
* `legs.csv`: for every leg its group in Table 1, the 90th percentile of the degeneracy measure, and for E4 and E5 for how long the camera of the robot saw a person, how close, and in which direction the person walked.
* `reference_grid_check.csv`: the first registration and the one from the grid of poses at every stop, with the share of scan points within 0.15 m of the map for both.
* `filter_replay_E3on.csv`: Table 2.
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
| `/odometry/filtered` | DA-LIW |
| `/odometry/filtered_si`, `/odometry/filtered_wi` | DA-LIW w/o wheel, DA-LIW w/o LiDAR |
| `/move_base/goal`, `/move_base/result` | waypoints and arrival |

No camera image is included. `SHA256SUMS` lists the checksum of every file (`sha256sum -c SHA256SUMS`).
