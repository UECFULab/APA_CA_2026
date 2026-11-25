# Overview
Data & Analysis code for<br>
**Preserved Predictive Postural Adjustment with Altered Motor Strategies in Cerebellar Disorders**<br>
Authors: Akira Konosu, Kyota Bando, Taiga Awai, Takatoshi Hara, Yuji Takahashi, Dai Yanagihara, Tetsuro Funato

# data/[participant ID].xlsx
- Each file contains data from a participant with a cerebellar disorder.
- **`comX`, `comY`, `angAnkle`, `angKnee`, `angHip`, `RTA`, `LTA`, `RGAS`, and `LGAS` sheets:** Time-series data of kinematics and unnormalized EMG signals. `comX` and `comY` represent the horizontal and vertical center-of-mass (CoM) positions (mm), respectively. `angXXX` represents joint angles (degrees). `RTA` and `LTA` represent the right and left tibialis anterior muscles, respectively, and `RGAS` and `LGAS` represent the right and left gastrocnemius muscles, respectively. Each row corresponds to a frame, covering the period from −6 to +2 s relative to the onset of platform tilt (0 s). The sampling frequencies were 100 Hz for kinematic data and 1000 Hz for EMG data. Each column corresponds to a trial.
- **`cue` sheet:** Each column corresponds to the same trial as in the sheets described above. For no-cue trials, the value is `-`. For with-cue trials, the cue onset time is provided in seconds relative to the onset of platform tilt (0 s).

# analysis.py
Program used for statistical analysis, figure generation, and table generation. Developed using Python 3.9.4.
- svAnl(): Analysis and plotting of kinematics and EMG
- tsFigSubMean(): Output of kinematic and EMG time-series plots
- confFigComAcc(): Generation of CoM kinematics time-series plots
- phaseDiagram(): Analysis and plotting of correlations between CoM kinematics and muscle activity
