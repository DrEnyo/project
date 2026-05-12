import cv2
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mujoco
import mujoco.viewer
import os

class OpenClawMujocoInterface:
    def __init__(self, model_path):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
    
    def set_joint_positions(self, joint_dict):
        for name, value in joint_dict.items():
            try:
                # Az OpenClaw logikája szerint beállítjuk a joint vagy aktuátor értékét
                joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                self.data.ctrl[joint_id] = value
            except:
                pass # Ha nem találja a nevet, átugorja

    def step(self):
        mujoco.mj_step(self.model, self.data)
        self.viewer.sync()

class ModernArmDetector:
    def __init__(self):
        # Download the model file or specify your local path
        model_path = 'pose_landmarker_lite.task'
        
        # Create options for the PoseLandmarker
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False,
            num_poses=1,
            running_mode=vision.RunningMode.VIDEO  # Use VIDEO mode for camera feed
        )
        
        # Create the landmarker instance
        self.detector = vision.PoseLandmarker.create_from_options(options)
        
        # Landmark connections for drawing (standard pose connections)
        self.pose_connections = [
            # Face
            (0, 1), (1, 2), (2, 3), (3, 7),
            # Body
            (10, 9), (9, 8), (8, 7), (7, 6), (6, 5), (5, 4), (4, 0),
            (9, 10), (10, 12), (12, 14), (14, 16), (16, 18), (18, 20),
            (20, 16), (16, 14), (14, 12), (12, 10),
            (9, 11), (11, 13), (13, 15), (15, 17), (17, 19), (19, 15),
            (15, 13), (13, 11), (11, 9),
            # Additional connections
            (11, 12), (12, 24), (24, 23), (23, 11),
            (15, 21), (21, 20),
            (16, 22), (22, 17)
        ]
        
    def extract_arm_coordinates(self, frame, timestamp_ms=0):
        """Extract arm coordinates using MediaPipe Tasks API"""
        height, width = frame.shape[:2]
        
        # Convert OpenCV BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect pose landmarks (use VIDEO mode with timestamp)
        detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)
        
        arm_coordinates = {
            'left_arm': {},
            'right_arm': {}
        }
        
        if detection_result.pose_world_landmarks:
            # Get the first detected pose
            world_landmarks = detection_result.pose_world_landmarks[0]
            
            # Extract left arm landmarks (indices: 11-left_shoulder, 13-left_elbow, 15-left_wrist)
            l_shoulder = world_landmarks[11]
            l_elbow = world_landmarks[13]
            l_wrist = world_landmarks[15]
            
            # Extract right arm landmarks (indices: 12-right_shoulder, 14-right_elbow, 16-right_wrist)
            r_shoulder = world_landmarks[12]
            r_elbow = world_landmarks[14]
            r_wrist = world_landmarks[16]
            
            # Convert normalized coordinates to pixel coordinates
            arm_coordinates['left'] = {
                's': (l_shoulder.x, l_shoulder.y, l_shoulder.z),
                'e': (l_elbow.x, l_elbow.y, l_elbow.z),
                'w': (l_wrist.x, l_wrist.y, l_wrist.z)
            }
            
            arm_coordinates['right'] = {
                's': (r_shoulder.x, r_shoulder.y, r_shoulder.z),
                'e': (r_elbow.x, r_elbow.y, r_elbow.z),
                'w': (r_wrist.x, r_wrist.y, r_wrist.z)
            }
            
        return frame, arm_coordinates, detection_result
    
    def draw_landmarks(self, frame, detection_result):
        """Draw landmarks and connections on the frame"""
        annotated_frame = np.copy(frame)
        
        if detection_result.pose_landmarks:
            for pose_landmarks in detection_result.pose_landmarks:
                height, width = frame.shape[:2]
                
                # Draw connections
                for connection in self.pose_connections:
                    start_idx, end_idx = connection
                    if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                        start_point = pose_landmarks[start_idx]
                        end_point = pose_landmarks[end_idx]
                        
                        start_coords = (int(start_point.x * width), int(start_point.y * height))
                        end_coords = (int(end_point.x * width), int(end_point.y * height))
                        
                        # Draw line
                        cv2.line(annotated_frame, start_coords, end_coords, (0, 255, 0), 2)
                
                # Draw landmarks (circles)
                for idx, landmark in enumerate(pose_landmarks):
                    x, y = int(landmark.x * width), int(landmark.y * height)
                    
                    # Different colors for different body parts
                    if idx in [11, 12]:  # Shoulders
                        color = (255, 0, 0)  # Blue
                        radius = 8
                    elif idx in [13, 14]:  # Elbows
                        color = (0, 255, 255)  # Yellow
                        radius = 7
                    elif idx in [15, 16]:  # Wrists
                        color = (255, 0, 255)  # Purple
                        radius = 6
                    else:
                        color = (0, 255, 0)  # Green
                        radius = 4
                    
                    cv2.circle(annotated_frame, (x, y), radius, color, -1)
                    cv2.circle(annotated_frame, (x, y), radius+1, (255, 255, 255), 1)
        
        return annotated_frame
    
    def calculate_angle(self, point1, point2, point3):
        """Calculate angle between three points"""
        a = np.array(point1)
        b = np.array(point2)
        c = np.array(point3)
        
        ba = a - b
        bc = c - b

        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

        angle = np.arccos(cosine_angle)
        return np.degrees(angle)
    
    def get_shoulder_angles(shoulder, elbow, hip):
        # Vektorok
        upper_arm = np.array(elbow) - np.array(shoulder)
        torso = np.array(hip) - np.array(shoulder)

        # Normalizálás
        upper_arm /= np.linalg.norm(upper_arm)
        torso /= np.linalg.norm(torso)

        # Egyszerűsített Pitch (függőlegestől való eltérés)
        # A MediaPipe-ban a Y tengely lefelé mutat
        pitch_angle = np.degrees(np.arccos(np.clip(np.dot(upper_arm, [0, 1, 0]), -1, 1)))

        # Roll (Törzstől való oldalirányú eltérés)
        roll_angle = np.degrees(np.arccos(np.clip(np.dot(upper_arm, torso), -1, 1)))

        return pitch_angle, roll_angle

def download_model():
    """Helper function to download the pose landmarker model"""
    import urllib.request
    import os
    
    model_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    model_path = "pose_landmarker_lite.task"
    
    if not os.path.exists(model_path):
        print("Downloading pose landmarker model...")
        try:
            urllib.request.urlretrieve(model_url, model_path)
            print("Model downloaded successfully!")
        except Exception as e:
            print(f"Error downloading model: {e}")
            print("Please download manually from:")
            print(model_url)
            exit(1)
    return model_path

def run_real2sim():
    # Inicializálás
    #model_path = download_model()
    current_file_path = os.path.dirname(os.path.abspath(__file__))
    xml_full_path = os.path.join(current_file_path, 'scene_29dof.xml')
    backend = OpenClawMujocoInterface(xml_full_path)
    detector = ModernArmDetector()
    cap = cv2.VideoCapture(0)
    timestamp = 0
    Kp = 50.0

    print("Real2Sim Fut... Kilépés: 'q'")

    last_valid_ctrl = {
        "left_elbow": 0.0,
        "right_elbow": 0.0,
        "left_shoulder_pitch": 0.5,
        "right_shoulder_pitch": 0.5
    }

    while cap.isOpened() and backend.viewer.is_running():
        # ... kép beolvasása, detector futtatása ...
        ret, frame = cap.read()

        if not ret: 
            break
        frame = cv2.flip(frame, 1)

        frame, arm_coords, detection_result = detector.extract_arm_coordinates(frame, int(time.time() * 1000))

        # 2. Mindig az utolsó érvényes állapotból indulunk ki
        ctrl_dict = last_valid_ctrl.copy()

        # 3. Csak akkor frissítjük, ha TÉNYLEG látunk valakit
        if arm_coords.get('left') is not None:
            # Pontok kinyerése (Váll, Könyök, Csukló + Csípő a testtengelyhez)
            s = arm_coords['left']['s']
            e = arm_coords['left']['e']
            w = arm_coords['left']['w']

            # 1. Könyök (ezt már profin megoldottad)
            l_elbow_angle = detector.calculate_angle(s, e, w)
            ctrl_dict["left_elbow"] = -np.interp(l_elbow_angle, [45, 180], [2.0, -1.5])

            # 2. Váll Pitch (Emelés előre)
            # A MediaPipe Y tengelye alapján: ha a könyök a váll felett van, az negatív szög
            shoulder_pitch = np.interp(e[1], [s[1]-0.5, s[1]+0.5], [-2, 1.5])
            ctrl_dict["left_shoulder_pitch"] = shoulder_pitch

            # 3. Váll Roll (Oldalra nyitás)
            # A váll és könyök X távolsága alapján
            shoulder_roll = np.interp(abs(e[0] - s[0]), [0, 0.5], [0, 1.5])
            ctrl_dict["left_shoulder_roll"] = shoulder_roll

        if arm_coords.get('right') is not None:
            # Pontok kinyerése (Váll, Könyök, Csukló + Csípő a testtengelyhez)
            s = arm_coords['right']['s']
            e = arm_coords['right']['e']
            w = arm_coords['right']['w']

            # 1. Könyök (ezt már profin megoldottad)
            l_elbow_angle = detector.calculate_angle(s, e, w)
            ctrl_dict["right_elbow"] = -np.interp(l_elbow_angle, [45, 180], [2.0, -1.5])

            # 2. Váll Pitch (Emelés előre)
            # A MediaPipe Y tengelye alapján: ha a könyök a váll felett van, az negatív szög
            shoulder_pitch = np.interp(e[1], [s[1]-0.5, s[1]+0.5], [-2, 1.5])
            ctrl_dict["right_shoulder_pitch"] = shoulder_pitch

            # 3. Váll Roll (Oldalra nyitás)
            # A váll és könyök X távolsága alapján
            shoulder_roll = np.interp(abs(e[0] - s[0]), [0, 0.5], [0, 1.5])
            ctrl_dict["right_shoulder_roll"] = shoulder_roll

        # 4. Küldjük a parancsot (ami vagy az új, vagy az utolsó mentett érték)
        backend.set_joint_positions(ctrl_dict)
        for _ in range(10): # 5-ször léptetjük a fizikát minden képkocka között
            backend.step()

        # 4. Rajzoljuk rá a pöttyöket a képre, hogy LÁSD, ha nem ismer fel!
        annotated_frame = detector.draw_landmarks(frame, detection_result)
        cv2.imshow('Real2Sim Debug View', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_real2sim()