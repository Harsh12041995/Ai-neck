
    import cv2
    import mediapipe as mp
    import numpy as np
    import time
    import subprocess
    import threading

    # --- CONSTANTS & CONFIGURATION ---
    class Config:
        # Font
        FONT = cv2.FONT_HERSHEY_SIMPLEX
        
        # Stress Model (Cumulative Cervical Load)
        # Risk Thresholds
        TILT_SAFE = 3.0     
        TILT_RISK = 8.0     
        
        ASYMM_SAFE = 0.015  
        ASYMM_RISK = 0.04
        
        CVA_SAFE = 55.0     
        CVA_RISK = 45.0
        
        # NEW: Front Mode Look Down (Vertical Compression)
        # If current_dist / baseline_dist < COMPRESSION_RISK: Bad
        COMPRESSION_SAFE = 0.95 # 95% of original height
        COMPRESSION_RISK = 0.85 # 85% means head dropped significantly
        
        # Accumulation
        ACCUM_RATE = 0.8 
        DECAY_RATE = 0.4
        
        # Stillness
        STILLNESS_THRESHOLD = 0.5 
        STILLNESS_TIME_LIMIT = 15 * 60 
        
        # Visuals
        COLOR_GOOD = (0, 255, 0)
        COLOR_WARN = (0, 165, 255) 
        COLOR_BAD = (0, 0, 255)
        COLOR_GUIDE = (0, 255, 0, 128) 

    # --- SOUND HELPER ---
    def play_sound(sound="Ping"):
        def _run():
            try:
                subprocess.run(["afplay", "/System/Library/Sounds/Ping.aiff"], check=False)
            except:
                pass
        threading.Thread(target=_run, daemon=True).start()

    class PostureMonitor:
        def __init__(self):
            # State
            self.mode = "FRONT" 
            self.calibrated = False
            
            # Baselines (Calibration)
            self.base_tilt = 0.0
            self.base_asymm = 0.0
            self.base_ear_y = 0.0 
            self.base_vertical_ratio = 0.0 # Eye to Shoulder dist RATIO
            
            # Stress
            self.stress_level = 0.0 
            self.last_sound_time = time.time()
            
            # Stillness
            self.last_head_coords = None
            self.stillness_timer = 0.0
            self.last_frame_time = time.time()
            
            # MediaPipe
            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
            
        def get_coords(self, landmarks, lm_id, w, h):
            lm = landmarks[lm_id.value]
            return np.array([lm.x * w, lm.y * h])

        def calculate_cva(self, ear, shoulder):
            delta_x = ear[0] - shoulder[0]
            delta_y = shoulder[1] - ear[1] 
            angle = np.degrees(np.arctan2(delta_y, abs(delta_x))) 
            return angle

        def process_frame(self, frame):
            h, w, _ = frame.shape
            current_time = time.time()
            dt = current_time - self.last_frame_time
            self.last_frame_time = current_time
            
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = self.pose.process(image_rgb)
            image_rgb.flags.writeable = True
            image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            
            # UI Sidebar
            cv2.rectangle(image, (0, 0), (280, h), (30, 30, 30), -1) 
            
            if results.pose_landmarks:
                lms = results.pose_landmarks.landmark
                
                # --- EXTRACT POINTS ---
                l_eye = self.get_coords(lms, self.mp_pose.PoseLandmark.LEFT_EYE, w, h)
                r_eye = self.get_coords(lms, self.mp_pose.PoseLandmark.RIGHT_EYE, w, h)
                l_ear = self.get_coords(lms, self.mp_pose.PoseLandmark.LEFT_EAR, w, h)
                r_ear = self.get_coords(lms, self.mp_pose.PoseLandmark.RIGHT_EAR, w, h)
                l_sh = self.get_coords(lms, self.mp_pose.PoseLandmark.LEFT_SHOULDER, w, h)
                r_sh = self.get_coords(lms, self.mp_pose.PoseLandmark.RIGHT_SHOULDER, w, h)
                nose = self.get_coords(lms, self.mp_pose.PoseLandmark.NOSE, w, h)
                
                # --- MODE LOGIC ---
                risk_factor = 0.0
                debug_text = ""
                status_hint = "Good"
                
                # Common Elements
                cv2.line(image, (w//2, 0), (w//2, h), (50, 50, 50), 1)
                
                if self.mode == "FRONT":
                    # --- GUIDED OVERLAY: FRONT ---
                    target_y = int(self.base_ear_y) if self.calibrated else int((l_eye[1] + r_eye[1])/2)
                    cv2.line(image, (0, target_y), (w, target_y), Config.COLOR_GUIDE, 1)
                    cv2.putText(image, "IDEAL EYE LEVEL", (w-150, target_y-10), Config.FONT, 0.5, Config.COLOR_GUIDE, 1)

                    # 1. Lateral Tilt
                    dy = r_eye[1] - l_eye[1]
                    dx = r_eye[0] - l_eye[0]
                    tilt = np.degrees(np.arctan2(dy, dx))
                    tilt_err = abs(tilt - self.base_tilt) if self.calibrated else abs(tilt)
                    
                    # 2. Shoulder Asymmetry
                    sh_width = np.linalg.norm(l_sh - r_sh)
                    sh_dy = abs(l_sh[1] - r_sh[1])
                    asymm = sh_dy / (sh_width + 1e-6)
                    if self.calibrated: asymm = abs(asymm - self.base_asymm)
                    
                    # 3. LOOK DOWN DETECTION (Vertical Compression)
                    # Normalize by shoulder width to handle camera distance changes (leaning back/forward)
                    sh_width = np.linalg.norm(l_sh - r_sh)
                    avg_eye_y = (l_eye[1] + r_eye[1]) / 2
                    avg_sh_y = (l_sh[1] + r_sh[1]) / 2
                    
                    # Vertical distance relative to shoulder width
                    # This ratio should be constant regardless of distance to camera
                    current_v_ratio = abs(avg_sh_y - avg_eye_y) / (sh_width + 1e-6)
                    
                    comp_factor = 1.0
                    r_comp = 0.0
                    
                    if self.calibrated and self.base_vertical_ratio > 0:
                        # If current ratio < 85% of baseline ratio -> Neck is compressing (looking down)
                        comp_factor = current_v_ratio / self.base_vertical_ratio
                        
                        r_comp = max(0, (Config.COMPRESSION_SAFE - comp_factor) / (Config.COMPRESSION_SAFE - Config.COMPRESSION_RISK))
                        
                        if r_comp > 0.5:
                            status_hint = "LIFT HEAD!"
                            cv2.arrowedLine(image, (w//2, target_y + 100), (w//2, target_y), Config.COLOR_BAD, 4)
                    
                    # Risk Calc
                    r_tilt = max(0, (tilt_err - Config.TILT_SAFE) / (Config.TILT_RISK - Config.TILT_SAFE))
                    risk_factor = max(r_tilt, r_comp, asymm*10) 
                    
                    # ADVANCED DEBUG DISPLAY
                    # Show which metric is causing the error
                    debug_y = h - 100
                    cv2.rectangle(image, (10, debug_y-20), (250, h), (0,0,0), -1)
                    
                    c_tilt = Config.COLOR_GOOD if tilt_err < Config.TILT_SAFE else Config.COLOR_BAD
                    c_asym = Config.COLOR_GOOD if asymm < Config.ASYMM_SAFE else Config.COLOR_BAD
                    c_comp = Config.COLOR_GOOD if r_comp == 0 else Config.COLOR_BAD
                    
                    cv2.putText(image, f"Tilt: {tilt_err:.1f} (Limit {Config.TILT_SAFE})", (20, debug_y), Config.FONT, 0.5, c_tilt, 1)
                    cv2.putText(image, f"Symm: {asymm:.3f} (Limit {Config.ASYMM_SAFE})", (20, debug_y+20), Config.FONT, 0.5, c_asym, 1)
                    cv2.putText(image, f"Vert: {int(comp_factor*100)}% (Min {int(Config.COMPRESSION_RISK*100)}%)", (20, debug_y+40), Config.FONT, 0.5, c_comp, 1)

                elif self.mode == "SIDE":
                    is_left_side = lms[self.mp_pose.PoseLandmark.LEFT_EAR.value].visibility > lms[self.mp_pose.PoseLandmark.RIGHT_EAR.value].visibility
                    ear = l_ear if is_left_side else r_ear
                    sh = l_sh if is_left_side else r_sh
                    
                    vertical_pt = (int(sh[0]), 0)
                    cv2.line(image, tuple(sh.astype(int)), vertical_pt, Config.COLOR_GUIDE, 2)
                    
                    cva = self.calculate_cva(ear, sh)
                    current_cva = cva
                    r_cva = max(0, (Config.CVA_SAFE - current_cva) / (Config.CVA_SAFE - Config.CVA_RISK))
                    risk_factor = r_cva
                    
                    if risk_factor > 0.5: status_hint = "PULL BACK"
                    debug_text = f"CVA: {int(current_cva)}deg"

                # --- STRESS MODEL ---
                if risk_factor > 0:
                    self.stress_level += risk_factor * Config.ACCUM_RATE
                else:
                    self.stress_level -= Config.DECAY_RATE
                
                self.stress_level = max(0.0, min(100.0, self.stress_level))
                
                # --- AUDIO FEEDBACK ---
                if self.stress_level > 80:
                    if time.time() - self.last_sound_time > 2.0: 
                        play_sound("Ping")
                        self.last_sound_time = time.time()
                
                # --- DASHBOARD UI ---
                y = 40
                def draw_text(txt, color=(255, 255, 255), scale=0.6):
                    nonlocal y
                    cv2.putText(image, txt, (10, y), Config.FONT, scale, color, 1)
                    y += 25
                    
                draw_text(f"MODE: {self.mode}", (0, 255, 255), 0.7)
                y += 10
                draw_text("Cervical Load (Stress):", (200, 200, 200))
                
                bar_color = Config.COLOR_GOOD
                if self.stress_level > 30: bar_color = Config.COLOR_WARN
                if self.stress_level > 80: bar_color = Config.COLOR_BAD
                
                cv2.rectangle(image, (10, y), (10 + int(self.stress_level * 2), y+15), bar_color, -1)
                cv2.rectangle(image, (10, y), (210, y+15), (255, 255, 255), 1)
                y += 25
                
                pct = int(self.stress_level)
                draw_text(f"Load: {pct}%", bar_color, 0.7)
                
                if not self.calibrated:
                    y += 20
                    draw_text("SIT STRAIGHT", (0, 255, 255), 0.8)
                    draw_text("THEN PRESS 'c'", (0, 255, 255), 0.8)
                else:
                    y += 20
                    if pct < 30: draw_text("Posture: Good", Config.COLOR_GOOD)
                    else: draw_text(f"Fix: {status_hint}", Config.COLOR_BAD if pct > 70 else Config.COLOR_WARN, 0.8)
                    
                y += 20
                draw_text(debug_text, (150, 150, 150))
                
                cv2.putText(image, "'m': Mode | 'c': Calibrate | 'q': Quit", (10, h-20), Config.FONT, 0.5, (150, 150, 150), 1)

            cv2.imshow('Cervical Load Monitor', image)
            
        def run(self):
            cap = cv2.VideoCapture(0)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                self.process_frame(frame)
                
                k = cv2.waitKey(10) & 0xFF
                if k == ord('q'): break
                elif k == ord('c'):
                    self.calibrated = True
                    self.stress_level = 0
                    
                    # Capture Baselines
                    l_eye = self.get_coords(self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks.landmark, self.mp_pose.PoseLandmark.LEFT_EYE, frame.shape[1], frame.shape[0])
                    r_eye = self.get_coords(self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks.landmark, self.mp_pose.PoseLandmark.RIGHT_EYE, frame.shape[1], frame.shape[0])
                    l_sh = self.get_coords(self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks.landmark, self.mp_pose.PoseLandmark.LEFT_SHOULDER, frame.shape[1], frame.shape[0])
                    r_sh = self.get_coords(self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks.landmark, self.mp_pose.PoseLandmark.RIGHT_SHOULDER, frame.shape[1], frame.shape[0])
                    
                    dy = r_eye[1] - l_eye[1]
                    dx = r_eye[0] - l_eye[0]
                    self.base_tilt = np.degrees(np.arctan2(dy, dx))
                    self.base_ear_y = (l_eye[1] + r_eye[1]) / 2 
                    
                    # Store Vertical Ratio (Neck Height / Shoulder Width)
                    sh_width = np.linalg.norm(l_sh - r_sh)
                    avg_sh_y = (l_sh[1] + r_sh[1]) / 2
                    if sh_width > 0:
                        self.base_vertical_ratio = abs(avg_sh_y - self.base_ear_y) / sh_width
                    else:
                        self.base_vertical_ratio = 0
                    
                    print(f"Calibrated! VertRatio: {self.base_vertical_ratio:.2f}")
                elif k == ord('m'):
                    self.mode = "SIDE" if self.mode == "FRONT" else "FRONT"
                    self.stress_level = 0
                    print(f"Switched to {self.mode} Mode.")
                    
            cap.release()
            cv2.destroyAllWindows()

    if __name__ == "__main__":
        monitor = PostureMonitor()
        monitor.run()