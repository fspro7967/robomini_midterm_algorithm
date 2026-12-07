import cv2 as cv
import numpy as np
import time

cap = cv.VideoCapture(0, cv.CAP_V4L2)
cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise SystemExit("Unable to open the camera.")

while 1:
    ok, frame = cap.read()
    if not ok:
        break
    cv.imshow("Show", frame)
    key = cv.waitKey(1)
    if key in (ord("q"), 27):
        break

cap.release()
cv.destroyAllWindows()