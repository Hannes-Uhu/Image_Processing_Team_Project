import cv2
import numpy as np
import os

# ============================================================
# OFFLINE / SINGLE-IMAGE MEASUREMENT
# ============================================================
# Purpose:
# - Apply the same measurement pipeline as the live version,
#   but on a single static image.
# - Save intermediate processing steps for debugging,
#   documentation, or presentation purposes.
#
# Processing pipeline:
# 1) Load image -> grayscale
# 2) Detect ArUco marker -> compute px/mm scale
# 3) Blur -> threshold -> contour detection
# 4) Measure contours and save result overlays
# ============================================================

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_LENGTH_MM = 40.0  # real marker length in mm
IMAGE_PATH = "Laptop_10deg_yoga.jpg"

OUTPUT_DIR = "Laptop_10deg_yoga_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# Function: Pixel per mm compution
# ------------------------------------------------------------
def get_px_per_mm(corners):
    """
    Computes the pixel-to-millimeter scale using the detected
    ArUco marker corners.

    corners:
        Four corner points of a detected ArUco marker
        
    The distance between corner 0 and 1 is used as the marker
    edge length in pixels.
    """
    # corners: 4 corner points of the detected marker 
    c = corners.reshape((4, 2))

    # compute the Euclidean distance between corner 0 and 1
    pixel_width = np.linalg.norm(c[0] - c[1])
    
    # convert pixel width to mm using known marker length
    return pixel_width / MARKER_LENGTH_MM


# -----------------------------------------------------------
# Function: measure contour using minAreaRect
# -----------------------------------------------------------
def measure_contour(contour, px_per_mm):
    """
    Measures an object contour using the minimum-area
    rotated bounding rectangle

    Returns:
        width_mm  - object width in millimeters
        height_mm - object height in millimeters
        box       - 4 corner points of the rotated rectangle
    """
    # --> minAreaRect: finds the min. area bounding rectangle for a set of points
    rect = cv2.minAreaRect(contour)
    (cx, cy), (w, h), angle = rect

    # --> convert width and height from pixels to mm
    width_mm = w / px_per_mm
    height_mm = h / px_per_mm

    # --> box points: get the 4 corners of the rectangle
    box = cv2.boxPoints(rect)
    box = np.int32(box)

    return width_mm, height_mm, box


# ----------------------------------------------------------
# Load image
# ----------------------------------------------------------
img = cv2.imread(IMAGE_PATH)
original = img.copy()
cv2.imwrite(f"{OUTPUT_DIR}/01_original.png", original)

# ----------------------------------------------------------
# Prepare ArUco detector
# ----------------------------------------------------------
aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, params)


# ----------------------------------------------------------
# Step 1: Convert to grayscale
# ----------------------------------------------------------
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imwrite(f"{OUTPUT_DIR}/02_gray.png", gray)

# ----------------------------------------------------------
# Step 2: Detect ArUco marker
# ----------------------------------------------------------
corners, ids, _ = detector.detectMarkers(gray)

aruco_img = img.copy()
if ids is not None:
    cv2.aruco.drawDetectedMarkers(aruco_img, corners, ids)

cv2.imwrite(f"{OUTPUT_DIR}/03_aruco_detected.png", aruco_img)


# ----------------------------------------------------------
# Step 3: Compute pixel-to-millimeter scale
# ----------------------------------------------------------
if ids is not None:
    px_per_mm = get_px_per_mm(corners[0])

    scale_img = aruco_img.copy()
    cv2.putText(scale_img, f"px/mm = {px_per_mm:.2f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 255, 255), 2)
    cv2.imwrite(f"{OUTPUT_DIR}/04_px_per_mm.png", scale_img)
else:
    raise RuntimeError("no ArUco marker detected.")

# ----------------------------------------------------------
# Step 4: Blur
# ----------------------------------------------------------
blur = cv2.GaussianBlur(gray, (5, 5), 0)
cv2.imwrite(f"{OUTPUT_DIR}/05_blur.png", blur)


# ----------------------------------------------------------
# Step 5: Threshold
# ----------------------------------------------------------
thresh = cv2.threshold(blur, 120, 255, cv2.THRESH_BINARY_INV)[1]
cv2.imwrite(f"{OUTPUT_DIR}/06_threshold.png", thresh)

# ----------------------------------------------------------
# Step 6: Contours
# ----------------------------------------------------------
contours, hier = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

contour_img = img.copy()
cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
cv2.imwrite(f"{OUTPUT_DIR}/07_contours.png", contour_img)

# ----------------------------------------------------------
# Step 7: Measure contours
# ----------------------------------------------------------
measurement_img = img.copy()

for contour in contours:
    if cv2.contourArea(contour) < 1500:
        continue

    width_mm, height_mm, box = measure_contour(contour, px_per_mm)

    cv2.drawContours(measurement_img, [box], 0, (0, 255, 0), 2)

    x, y = box[0]
    cv2.putText(measurement_img,
                f"{width_mm:.1f} x {height_mm:.1f} mm",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)

cv2.imwrite(f"{OUTPUT_DIR}/08_measurement.png", measurement_img)

print("Done.")
