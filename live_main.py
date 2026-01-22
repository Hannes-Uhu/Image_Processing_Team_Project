import cv2
import numpy as np

# ============================================================
# LIVE / REAL-TIME MEASUREMENT USING AN ARUCO REFERENCE MARKER
# ============================================================
# Concept:
# 1) Detect an ArUco marker in the camera image.
# 2) Use the known real-world marker size (in mm) to compute
#    a pixel-to-millimeter scale (px/mm).
# 3) Detect object contours and measure their dimensions
#    in millimeters using this scale.
#
# Notes:
# - Measurement accuracy depends on camera angle,
#   perspective distortion, and lighting conditions.
# ============================================================

# ------------------------------------------------------------
# ARUCO Marker settings
# ------------------------------------------------------------
ARUCO_DICT = cv2.aruco.DICT_4X4_50 # type of ArUco marker
MARKER_LENGTH_MM = 30.0  # real marker length in mm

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
    (cx, cy), (w, h), angle = rect # -> center point, (width, height), angle

    # --> convert width and height from pixels to mm
    width_mm = w / px_per_mm
    height_mm = h / px_per_mm

    # --> box points: get the 4 corners of the rectangle
    box = cv2.boxPoints(rect)
    box = np.int32(box) # convert to integer

    return (width_mm, height_mm, box)



# -------------------------------------------------------------
# Main program: camera loop
# -------------------------------------------------------------
cap = cv2.VideoCapture(0) # open default camera

# Prepare ArUco Detector
aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT) # to know which pattern to detect
params = cv2.aruco.DetectorParameters() # create object parameters
detector = cv2.aruco.ArucoDetector(aruco_dict, params) # create detector object

px_per_mm = None

print("Start live measurement. Press 'q' to quit.")

while True:
     # read a frame from camera - single frames
    ret, frame = cap.read()
    if not ret:
        break

    # convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) 


    # ------------------------------------------------------------
    # 1) Detect ArUco marker and compute scale
    # ------------------------------------------------------------
    corners, ids, _ = detector.detectMarkers(gray) 

    if ids is not None:
        # draw detected markers
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        # compute pixel/mm scale
        px_per_mm = get_px_per_mm(corners[0]) 
        # display pixel/mm scale on frame
        cv2.putText(frame, f"px/mm: {px_per_mm:.2f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)


    # ------------------------------------------------------------
    # 2) Detect and measure object contours (if scale is known)
    # ------------------------------------------------------------
    if px_per_mm is not None:
        # reduce noise before thresholding
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        # binary thresholding (inverted)
        thresh = cv2.threshold(blur, 120, 255, cv2.THRESH_BINARY_INV)[1]
        # find external contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            if cv2.contourArea(contour) < 1500: # filter small contours
                continue

            width_mm, height_mm, box = measure_contour(contour, px_per_mm)

            # draw bounding box
            cv2.drawContours(frame, [box], 0, (0, 255, 0), 2)

            # display measurements
            x, y = box[0]
            cv2.putText(
                frame,
                f"{width_mm:.1f} x {height_mm:.1f} mm",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    # ------------------------------------------------------------
    # 3) Display live image and handle exit
    # ------------------------------------------------------------
    # create resizable window
    cv2.namedWindow("Live Measurement", cv2.WINDOW_NORMAL) 
    cv2.imshow("Live Measurement", frame)

    # close/shutdown camera on q key press
    if cv2.waitKey(1) & 0xFF == ord("q"): 
        break

cap.release() 
cv2.destroyAllWindows()
