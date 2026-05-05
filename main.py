from pupil_apriltags import Detector
import cv2
import numpy as np
import requests


def draw_3d_box(frame, R, t, camera_matrix, dist_coeffs, tag_size=0.1, box_height=0.05):
    h = tag_size / 2
    bh = box_height

    box_points_3d = np.array([
        [-h, -h, 0],
        [ h, -h, 0],
        [ h,  h, 0],
        [-h,  h, 0],
        [-h, -h, bh],
        [ h, -h, bh],
        [ h,  h, bh],
        [-h,  h, bh],
    ], dtype=np.float64)

    # Convert R directly — no 4x4 unpacking needed
    rvec, _ = cv2.Rodrigues(R)
    tvec = t.reshape(3, 1)

    img_points, _ = cv2.projectPoints(
        box_points_3d, rvec, tvec, camera_matrix, dist_coeffs
    )
    pts = img_points.reshape(-1, 2).astype(int)

    # Bottom face
    for i in range(4):
        cv2.line(frame, pts[i], pts[(i + 1) % 4], (0, 255, 0), 2)
    # Top face
    for i in range(4):
        cv2.line(frame, pts[i + 4], pts[(i + 1) % 4 + 4], (0, 255, 0), 2)
    # Pillars
    for i in range(4):
        cv2.line(frame, pts[i], pts[i + 4], (0, 128, 255), 2)

    return frame

def draw_3d_boxes(frame, detections, camera_matrix, dist_coeffs, tag_size=0.1, box_height=0.05):
    """
    Args:
        detections: list of (R, t) tuples, one per detected tag
    """
    h = tag_size / 2
    bh = box_height

    box_points_3d = np.array([
        [-h, -h, 0],
        [ h, -h, 0],
        [ h,  h, 0],
        [-h,  h, 0],
        [-h, -h, bh],
        [ h, -h, bh],
        [ h,  h, bh],
        [-h,  h, bh],
    ], dtype=np.float64)

    for R, t in detections:
        rvec, _ = cv2.Rodrigues(R)
        tvec = t.reshape(3, 1)

        img_points, _ = cv2.projectPoints(
            box_points_3d, rvec, tvec, camera_matrix, dist_coeffs
        )
        pts = img_points.reshape(-1, 2).astype(int)

        for i in range(4):
            cv2.line(frame, pts[i], pts[(i + 1) % 4], (0, 255, 0), 2)
        for i in range(4):
            cv2.line(frame, pts[i + 4], pts[(i + 1) % 4 + 4], (0, 255, 0), 2)
        for i in range(4):
            cv2.line(frame, pts[i], pts[i + 4], (0, 128, 255), 2)

    return frame


at_detector = Detector(families= "tag36h11")



#fx,fy,cx,cy for pixel 8 main camera, must be in pixels (its (9.8, 7.4, idk, idk) in mm)

calib = (895.7778486, 887.144683, 953.0285827, 549.6755907)

#From claude, calib_matrix format: 
# K = [[fx,  0, cx],
#      [ 0, fy, cy],
#      [ 0,  0,  1]]


calib_matrix = np.array([
    [calib[0], 0, calib[2]],
    [0, calib[1], calib[3]],
    [0,0,1]
])

#from the cameramodel file
distortion = np.array(
    [0.005634202991, 
     0.003346302488, 
     0.002848250647, 
     -0.002526925021, 
     -0.01213097806, 
     0.005672251327, 
     -0.0006224167221, 
     -0.01044409173]
)


cap = cv2.VideoCapture(0)

while(True):
    good, img_color = cap.read()
    img = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

    if not good:
        print("Can't receive frame (stream end?). Exiting ...")
        break   


    tags = at_detector.detect(img, estimate_tag_pose=True, camera_params=calib, tag_size=0.1524)

    
    #draw bounding boxes
    for tag in tags:
        print(np.linalg.norm(tag.pose_t))
        # print("[", end="")
        # for i in range(0,3):
        #     print(tag.pose_t[i], end=",")
        # print("]")
    
    frame = img_color

    poses = [(det.pose_R, det.pose_t) for det in tags]
    # for i in tags:
        
    #     (A, B, C, D) = i.corners
    #     B = (int(B[0]), int(B[1]))
    #     C = (int(C[0]), int(C[1]))
    #     D = (int(D[0]), int(D[1]))
    #     A = (int(A[0]), int(A[1]))


    #     cv2.line(img_color, A, B, (0, 255, 0), 2)
    #     cv2.line(img_color, B, C, (0, 255, 0), 2)
    #     cv2.line(img_color, C, D, (0, 255, 0), 2)
    #     cv2.line(img_color, D, A, (0, 255, 0), 2)


    frame = draw_3d_boxes(frame= img_color, 
            detections=poses,
            camera_matrix=calib_matrix, 
            dist_coeffs=np.zeros(5),
            tag_size=0.1016)
    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) == ord("q"):
        break

# When everything done, release the capture
cap.release()
cv2.destroyAllWindows()