import glob
import os
import cv2
import numpy as np
from configparser import ConfigParser

config = ConfigParser()
config.read('config.ini')

CAM_DIR = config['CONFIG']['cam_dir']

def calibrate_stereo(cam1_dir, cam2_dir, cols, rows, square_size, output_path,
):
    # Calibrates a stereo camera rig from synchronized checkerboard image pairs.
    print(os.getcwd())

    imgs1 = sorted(glob.glob(os.path.join(cam1_dir, "*.*")))
    imgs2 = sorted(glob.glob(os.path.join(cam2_dir, "*.*")))

    if len(imgs1) == 0 or len(imgs1) != len(imgs2):
        raise ValueError(
            f"Image count mismatch: found {len(imgs1)} in {cam1_dir} and {len(imgs2)} in {cam2_dir}."
        )

    # 3D object points in the checkerboard's coordinate frame
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size

    objpoints = []  # 3D points in real-world space
    imgpoints1 = [] # 2D points in Camera 1 image plane
    imgpoints2 = [] # 2D points in Camera 2 image plane

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    img_size = None

    print(f"Processing {len(imgs1)} image pairs...")
    for p1, p2 in zip(imgs1, imgs2):
        img1 = cv2.imread(p1)
        img2 = cv2.imread(p2)
        if img1 is None or img2 is None:
            continue

        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        img_size = gray1.shape[::-1]  # (width, height)

        ret1, corners1 = cv2.findChessboardCorners(gray1, (cols, rows), None)
        ret2, corners2 = cv2.findChessboardCorners(gray2, (cols, rows), None)

        if ret1 and ret2:
            corners1 = cv2.cornerSubPix(gray1, corners1, (11, 11), (-1, -1), criteria)
            corners2 = cv2.cornerSubPix(gray2, corners2, (11, 11), (-1, -1), criteria)

            objpoints.append(objp)
            imgpoints1.append(corners1)
            imgpoints2.append(corners2)

        else:
            print(f"  Skipped pair (checkerboard not found in both): {os.path.basename(p1)}")

    if len(objpoints) < 10:
        raise RuntimeError(
            f"Only {len(objpoints)} valid pairs found. Capture at least 15–20 pairs at varied angles."
        )

    print(f"Calibrating with {len(objpoints)} valid pairs...")

    # Calibrate each camera individually
    rms1, K1, dist1, _, _ = cv2.calibrateCamera(objpoints, imgpoints1, img_size, None, None)
    rms2, K2, dist2, _, _ = cv2.calibrateCamera(objpoints, imgpoints2, img_size, None, None)
    print(f"Camera 1 RMS reprojection error: {rms1:.4f} px")
    print(f"Camera 2 RMS reprojection error: {rms2:.4f} px")

    # Stereo calibration (fix intrinsics to solve for relative R and T)
    stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    flags = cv2.CALIB_FIX_INTRINSIC
    rms_stereo, K1, dist1, K2, dist2, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints1,
        imgpoints2,
        K1,
        dist1,
        K2,
        dist2,
        img_size,
        criteria=stereo_criteria,
        flags=flags,
    )
    print(f"Stereo RMS reprojection error:   {rms_stereo:.4f} px")

    # Set Camera 1 as the world origin; Camera 2 is relative to Camera 1
    R1 = np.eye(3, dtype=np.float64)
    t1 = np.zeros((3, 1), dtype=np.float64)
    R2 = R.astype(np.float64)
    t2 = T.astype(np.float64)

    np.savez(
        output_path,
        K1=K1,
        dist1=dist1,
        R1=R1,
        t1=t1,
        K2=K2,
        dist2=dist2,
        R2=R2,
        t2=t2,
    )
    print(f"Saved stereo calibration to {output_path}")
    print(f"Estimated baseline distance between cameras: {np.linalg.norm(t2):.3f} meters")


def main():
    cols = 10
    rows = 7
    square_size = 0.02
    output = 'stereo_calib.npz'

    cam1 = os.path.join(CAM_DIR,"cam1")
    cam2 = os.path.join(CAM_DIR,"cam2")

    calibrate_stereo(
        cam1_dir=cam1,
        cam2_dir=cam2,
        cols=cols,
        rows=rows,
        square_size=square_size,
        output_path=output,
    )


if __name__ == "__main__":
    main()