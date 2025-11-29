import cv2
import numpy as np

# -----------------------------------
# ARUCO Marker settings
# -----------------------------------
ARUCO_DICT = cv2.aruco.DICT_4X4_50 # type of ArUco marker
MARKER_LENGTH_MM = 30.0  # real marker length in mm

# -----------------------------------
# Function: Pixel per mm 
# -----------------------------------
def get_px_per_mm(corners): 
    # corners: 4 corner points of the detected marker 
    c = corners.reshape((4, 2))
    pixel_width = np.linalg.norm(c[0] - c[1]) # dist. between 0 and 1
    return pixel_width / MARKER_LENGTH_MM

# -----------------------------------
# Function: measure contour
# -----------------------------------
def measure_contour(contour, px_per_mm):
    # --> minAreaRect: finds the min. area bounding rectangle for a set of points
    rect = cv2.minAreaRect(contour) 
    (cx, cy), (w, h), angle = rect # -> center point, (width, height), angle

    width_mm = w / px_per_mm
    height_mm = h / px_per_mm

    # --> box points: get the 4 corners of the rectangle
    box = cv2.boxPoints(rect)
    box = np.int32(box) # convert to integer

    return (width_mm, height_mm, box)



# -----------------------------------
# Main program
# -----------------------------------
cap = cv2.VideoCapture(0) # open default camera

aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT) # to know which pattern to detect
params = cv2.aruco.DetectorParameters() # create object parameters
detector = cv2.aruco.ArucoDetector(aruco_dict, params) # create detector object

px_per_mm = None

print("Start live measurement. Press 'q' to quit.")

while True:
    ret, frame = cap.read() # read a frame from camera - single frames
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # convert to grayscale

    # Detect markers
    corners, ids, _ = detector.detectMarkers(gray) 
    # detectMarkers - method of ArucoDetector class

    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        # drawDetectedMarkers - function for drawing detected markers
        px_per_mm = get_px_per_mm(corners[0]) 
        cv2.putText(frame, f"px/mm: {px_per_mm:.2f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)  # gives the pixel per mm ratio

    if px_per_mm is not None:
        # Detect contours
        blur = cv2.GaussianBlur(gray, (5, 5), 0)  # apply Gaussian blur
        thresh = cv2.threshold(blur, 120, 255, cv2.THRESH_BINARY_INV)[1] # binary thresholding
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) # find contours

        for contour in contours:
            if cv2.contourArea(contour) < 1500: # filter small contours
                continue

            width_mm, height_mm, box = measure_contour(contour, px_per_mm)

            cv2.drawContours(frame, [box], 0, (0, 255, 0), 2)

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

    # Show image
    cv2.namedWindow("Live Measurement", cv2.WINDOW_NORMAL) # create resizable window
    cv2.imshow("Live Measurement", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"): # close/shutdown camera on q key press
        break

cap.release() 
cv2.destroyAllWindows()
