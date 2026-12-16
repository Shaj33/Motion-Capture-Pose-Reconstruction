# Motion-Capture-Pose-Reconstruction

- For CP8307

Using CNN-based Pose Estimation and a Two-View Camera setup to recreate 3D movement.

## Setup

### Model Training
Download the COCO 2017 dataset with annotations, then specify their directory in the config file.

### Camera Calibration
Using a checkboard, capture at least 10 valid pictures of it from two separate views. Save each pairwise set (with the same file name) under two folders (Cam1 and Cam2) in the same directory, then specify the directory in the config file.

## Running the Program
- Run train_model.py first to train your model and save the weights
- Run stereo_calibrate.py to calculate and save projection matrices
- Save two synchronized videos using the same setup you used for stereo calibration and run triangulate_3d_pose.py



