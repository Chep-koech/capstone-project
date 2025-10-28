import cv2
import numpy as np
from camera_module import CameraManager
from bench_detector import BenchDetector
from pose_estimator import PoseEstimator
import time
import threading
from typing import Dict, List
from audio_guide import AudioGuide

class SimulatorMonitor:
    def __init__(self):
        """Initialize all components of the simulator monitoring system."""
        self.camera_manager = CameraManager()
        self.bench_detector = BenchDetector()
        self.pose_estimator = PoseEstimator()
        self.running = False
        self.bench_positions = {
            'bench1': {'description': 'side of door', 'distance': '1 step', 'camera': 'camera1'},
            'bench2': {'description': 'opposite to door', 'distance': '2 steps', 'camera': 'camera1'},
            'bench3': {'description': 'right side, opposite to bench1', 'distance': '2 steps', 'camera': 'camera2'}
        }
        self.door_location = {
            'camera1': {'x': 0.9, 'description': 'right side of view'},  # 90% of frame width
            'camera2': {'x': 0.1, 'description': 'left side of view'}   # 10% of frame width
        }
        # Track bench occupancy history across all cameras
        self.bench_history = {
            'bench1': {'occupied': False, 'last_occupant': None, 'last_seen': None},
            'bench2': {'occupied': False, 'last_occupant': None, 'last_seen': None},
            'bench3': {'occupied': False, 'last_occupant': None, 'last_seen': None}
        }
        # Track last known state for each camera
        self.camera_states = {
            'camera1': {'bench1': False, 'bench2': False},
            'camera2': {'bench3': False}
        }
        self.showing_exit_guidance = False
        self.showing_entry_guidance = False
        self.audio_guide = AudioGuide()
        self.last_occupied_benches = set()
        self.audio_thread = None
        self.audio_queue = []
        
    def get_manual_bench_status(self):
        """Get manual input for bench occupancy status."""
        print("\nPlease indicate which benches are empty.")
        print("Enter bench numbers separated by spaces (1 2 3)")
        print("For example: '1 2' means benches 1 and 2 are empty, bench 3 is occupied")
        print("Press Enter without input if all benches are occupied")
        
        while True:
            try:
                user_input = input("\nEnter empty bench numbers: ").strip()
                if not user_input:  # All benches occupied
                    empty_benches = []
                else:
                    empty_benches = [int(x) for x in user_input.split()]
                    if not all(1 <= x <= 3 for x in empty_benches):
                        print("Please enter valid bench numbers (1-3)")
                        continue
                
                # Update bench history based on input
                for bench_num in range(1, 4):
                    bench_id = f'bench{bench_num}'
                    self.bench_history[bench_id]['occupied'] = bench_num not in empty_benches
                
                print("\nBench occupancy set:")
                for bench_id, status in self.bench_history.items():
                    print(f"{bench_id}: {'Empty' if not status['occupied'] else 'Occupied'}")
                return
            except ValueError:
                print("Please enter valid numbers separated by spaces")
                
    def initialize(self) -> bool:
        """Initialize all system components."""
        if not self.camera_manager.initialize_cameras():
            return False
        self.get_manual_bench_status()
        return True
        
    def get_visible_benches(self, camera_id: str) -> List[str]:
        """Get list of bench IDs visible from the current camera."""
        return [bench_id for bench_id, info in self.bench_positions.items() 
                if info['camera'] == camera_id]
        
    def detect_bench_transitions(self, bench_detections: List[Dict], visible_benches: List[str]) -> List[Dict]:
        """Detect when people move between benches."""
        transitions = []
        current_occupancy = {bench_id: {'occupied': False, 'occupant': None} 
                           for bench_id in self.bench_history.keys()}
        
        # Update current occupancy for visible benches
        for bench, bench_id in zip(bench_detections, visible_benches):
            if bench['occupied'] and bench['occupying_poses']:
                current_occupancy[bench_id]['occupied'] = True
                current_occupancy[bench_id]['occupant'] = bench['occupying_poses'][0]
        
        # Check for transitions in visible benches
        for bench_id in visible_benches:
            was_occupied = self.bench_history[bench_id]['occupied']
            is_occupied = current_occupancy[bench_id]['occupied']
            
            if was_occupied != is_occupied:
                if was_occupied and not is_occupied:
                    transitions.append({
                        'type': 'vacated',
                        'bench': bench_id,
                        'description': f"{bench_id} is now empty"
                    })
                elif not was_occupied and is_occupied:
                    # Check if person came from another bench
                    previous_bench = None
                    for other_id, history in self.bench_history.items():
                        if (history['occupied'] and history['last_occupant'] and 
                            self._is_same_person(history['last_occupant'], 
                                               current_occupancy[bench_id]['occupant'])):
                            previous_bench = other_id
                            break
                    
                    if previous_bench:
                        transitions.append({
                            'type': 'moved',
                            'from_bench': previous_bench,
                            'to_bench': bench_id,
                            'description': f"Person moved from {previous_bench} to {bench_id}"
                        })
                    else:
                        transitions.append({
                            'type': 'occupied',
                            'bench': bench_id,
                            'description': f"{bench_id} is now occupied"
                        })
        
        return transitions
        
    def _is_same_person(self, person1: Dict, person2: Dict) -> bool:
        """
        Determine if two detections are likely the same person with improved accuracy.
        Uses multiple characteristics including height, position, orientation, and joint angles.
        """
        if not person1 or not person2:
            return False
            
        # Calculate height similarity (within 10%)
        height1 = person1['position_details']['height']
        height2 = person2['position_details']['height']
        height_ratio = min(height1, height2) / max(height1, height2)
        height_similar = height_ratio > 0.9
        
        # Check position similarity
        position_similar = person1['position'] == person2['position']
        
        # Compare knee angles (within 15 degrees)
        knee_angle1 = person1['position_details']['angles']['knee']
        knee_angle2 = person2['position_details']['angles']['knee']
        knee_angle_diff = abs(knee_angle1 - knee_angle2)
        knee_angles_similar = knee_angle_diff < 15
        
        # Compare hip angles (within 15 degrees)
        hip_angle1 = person1['position_details']['angles']['hip']
        hip_angle2 = person2['position_details']['angles']['hip']
        hip_angle_diff = abs(hip_angle1 - hip_angle2)
        hip_angles_similar = hip_angle_diff < 15
        
        # Compare hand positions
        hands_similar = (
            person1['hand_positions']['left']['position'] == person2['hand_positions']['left']['position'] and
            person1['hand_positions']['right']['position'] == person2['hand_positions']['right']['position']
        )
        
        # Calculate overall similarity score
        similarity_score = sum([
            height_similar,
            position_similar,
            knee_angles_similar,
            hip_angles_similar,
            hands_similar
        ])
        
        # Require at least 4 out of 5 characteristics to match
        return similarity_score >= 4
        
    def process_camera_feed(self) -> Dict:
        """Process feed from the current GoPro camera."""
        success, frame = self.camera_manager.get_frame()
        if not success:
            return None
            
        # Get current camera ID and visible benches
        current_camera = self.camera_manager.get_current_camera()
        visible_benches = self.get_visible_benches(current_camera)
            
        # Detect benches and poses
        bench_detections = self.bench_detector.detect_benches(frame)
        pose_detections, pose_frame = self.pose_estimator.process_frame(frame, current_camera)
        
        # Process and display pose information for each detected person
        for i, pose in enumerate(pose_detections, 1):
            px1, py1, _, _ = pose['bbox']
            y_offset = py1 - 140
            
            # Add person identifier
            cv2.putText(pose_frame, f"Person {i}", 
                       (px1, y_offset - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Display position and orientation information
            cv2.putText(pose_frame, f"Position: {pose['position']}", 
                       (px1, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            cv2.putText(pose_frame, f"Orientation: {pose['orientation_details']['orientation']}", 
                       (px1, y_offset + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            cv2.putText(pose_frame, f"Context: {pose['orientation_details']['context']}", 
                       (px1, y_offset + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Display angles
            cv2.putText(pose_frame, f"Knee: {pose['position_details']['angles']['knee']:.1f}°, Hip: {pose['position_details']['angles']['hip']:.1f}°",
                       (px1, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Display hand positions
            cv2.putText(pose_frame, f"Left hand: {pose['hand_positions']['left']['position']}", 
                       (px1, y_offset + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            cv2.putText(pose_frame, f"Right hand: {pose['hand_positions']['right']['position']}", 
                       (px1, y_offset + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Draw camera view context
        camera_info = self.camera_manager.get_camera_view_info()
        cv2.putText(pose_frame, f"Camera View: {current_camera} - {camera_info['position']}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(pose_frame, f"Monitoring: {', '.join(visible_benches)}",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(pose_frame, f"Number of people detected: {len(pose_detections)}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Draw status of all benches
        status_y = 120
        cv2.putText(pose_frame, "All Benches Status:", 
                   (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        for bench_id in sorted(self.bench_history.keys()):
            status_y += 30
            status = "Occupied" if self.bench_history[bench_id]['occupied'] else "Empty"
            cv2.putText(pose_frame, f"{bench_id}: {status}", 
                       (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                       (0, 0, 255) if self.bench_history[bench_id]['occupied'] else (0, 255, 0), 2)
        
        return {
            'frame': pose_frame,
            'bench_detections': bench_detections,
            'pose_detections': pose_detections,
            'camera_info': camera_info,
            'visible_benches': visible_benches
        }
        
    def _calculate_occupancy_score(self, bench_bbox: tuple, pose_bbox: tuple) -> float:
        """
        Calculate a score indicating how likely a pose is occupying a bench.
        Returns a score between 0 and 1, where higher values indicate more likely occupancy.
        """
        bench_x1, bench_y1, bench_x2, bench_y2 = bench_bbox
        pose_x1, pose_y1, pose_x2, pose_y2 = pose_bbox
        
        # Calculate dimensions
        bench_width = bench_x2 - bench_x1
        bench_height = bench_y2 - bench_y1
        pose_width = pose_x2 - pose_x1
        pose_height = pose_y2 - pose_y1
        
        # Calculate centers
        bench_center_x = (bench_x1 + bench_x2) / 2
        bench_center_y = (bench_y1 + bench_y2) / 2
        pose_center_x = (pose_x1 + pose_x2) / 2
        pose_center_y = (pose_y1 + pose_y2) / 2
        
        # Calculate intersection
        intersection_x1 = max(bench_x1, pose_x1)
        intersection_y1 = max(bench_y1, pose_y1)
        intersection_x2 = min(bench_x2, pose_x2)
        intersection_y2 = min(bench_y2, pose_y2)
        
        # If no intersection, return 0
        if intersection_x1 >= intersection_x2 or intersection_y1 >= intersection_y2:
            return 0.0
            
        # Calculate areas
        intersection_area = (intersection_x2 - intersection_x1) * (intersection_y2 - intersection_y1)
        pose_area = pose_width * pose_height
        bench_area = bench_width * bench_height
        
        # Calculate various metrics
        overlap_ratio = intersection_area / pose_area
        horizontal_alignment = 1.0 - (abs(pose_center_x - bench_center_x) / (bench_width / 2))
        vertical_position = (pose_y2 - bench_y1) / bench_height
        
        # Calculate camera-specific weights
        if self.camera_manager.get_current_camera() == 'camera1':
            # Side view weights
            weights = {
                'overlap': 0.3,
                'horizontal': 0.3,
                'vertical': 0.4
            }
            # Adjust thresholds
            overlap_threshold = 0.25
            horizontal_threshold = 0.3
            vertical_min = 0.4
            vertical_max = 1.2
        else:
            # Front/angled view weights (Camera 2)
            weights = {
                'overlap': 0.4,
                'horizontal': 0.2,
                'vertical': 0.4
            }
            # More lenient thresholds for angled view
            overlap_threshold = 0.2
            horizontal_threshold = 0.2
            vertical_min = 0.3
            vertical_max = 1.3
        
        # Calculate normalized scores
        overlap_score = min(1.0, overlap_ratio / overlap_threshold) if overlap_ratio > 0 else 0
        horizontal_score = max(0.0, min(1.0, horizontal_alignment / horizontal_threshold))
        vertical_score = max(0.0, min(1.0, 
            1.0 - abs((vertical_position - vertical_min) / (vertical_max - vertical_min) - 0.5) * 2
        ))
        
        # Calculate weighted final score
        final_score = (
            weights['overlap'] * overlap_score +
            weights['horizontal'] * horizontal_score +
            weights['vertical'] * vertical_score
        )
        
        return final_score
        
    def handle_audio_announcements(self):
        """Handle audio announcements in a separate thread."""
        # Initial announcements
        self.audio_guide.provide_welcome_message()
        time.sleep(0.5)
        self.audio_guide.provide_safety_reminder()
        
        # Get initial bench status and announce available benches
        occupied_benches = [int(bench_id[-1]) for bench_id, status in self.bench_history.items() 
                          if status['occupied']]
        self.audio_guide.announce_available_benches(occupied_benches)
        
        # Process any queued announcements
        while self.running:
            if self.audio_queue:
                announcement = self.audio_queue.pop(0)
                announcement()
            time.sleep(0.1)
            
    def run(self):
        """Main loop for processing camera feed."""
        self.running = True
        
        print("\nControls:")
        print("'q' - Quit")
        print("'r' - Switch camera")
        print("'u' - Update bench occupancy")
        print("'e' - Get exit guidance")
        print("'i' - Toggle entry guidance")
        print("'h' - Show this help menu")
        
        # Start audio announcements in a separate thread
        self.audio_thread = threading.Thread(target=self.handle_audio_announcements)
        self.audio_thread.daemon = True
        self.audio_thread.start()
        
        try:
            while self.running:
                # Process current GoPro camera feed
                results = self.process_camera_feed()
                
                if results:
                    # Get current bench occupancy status
                    current_occupied_benches = set()
                    for bench_id, status in self.bench_history.items():
                        if status['occupied']:
                            current_occupied_benches.add(int(bench_id[-1]))
                    
                    # Check for changes in bench occupancy
                    newly_occupied = current_occupied_benches - self.last_occupied_benches
                    newly_available = self.last_occupied_benches - current_occupied_benches
                    
                    # Queue bench status change announcements
                    if newly_occupied or newly_available:
                        for bench in newly_occupied:
                            self.audio_queue.append(
                                lambda b=bench: self.audio_guide.announce_bench_status_change(b, True)
                            )
                        
                        for bench in newly_available:
                            self.audio_queue.append(
                                lambda b=bench: self.audio_guide.announce_bench_status_change(b, False)
                            )
                            
                        # If any benches became available, queue available benches announcement
                        if newly_available:
                            self.audio_queue.append(
                                lambda benches=list(current_occupied_benches): 
                                self.audio_guide.announce_available_benches(benches)
                            )
                    
                    # Update last known state
                    self.last_occupied_benches = current_occupied_benches
                    
                    # Display results
                    current_camera = self.camera_manager.get_current_camera()
                    display_frame = results['frame']
                    
                    # Handle guidance if enabled
                    if results['pose_detections']:
                        if self.showing_entry_guidance:
                            guidance = self.get_entry_guidance(results['pose_detections'][0], current_camera)
                            if guidance:
                                display_frame = self.draw_guidance(display_frame, guidance, "Entry Guidance")
                        elif self.showing_exit_guidance:
                            guidance = self.get_exit_guidance(results['pose_detections'][0], current_camera)
                            if guidance:
                                display_frame = self.draw_guidance(display_frame, guidance, "Exit Guidance")
                    
                    cv2.imshow(f"GoPro Camera - {current_camera}", display_frame)
                    
                    # Handle key presses
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('r'):
                        self.camera_manager.switch_camera()
                        cv2.destroyAllWindows()
                    elif key == ord('u'):
                        print("\nUpdating bench occupancy...")
                        self.get_manual_bench_status()
                        cv2.destroyAllWindows()
                    elif key == ord('e'):
                        # Get currently occupied benches
                        occupied_benches = [int(bench_id[-1]) for bench_id, status in self.bench_history.items() 
                                         if status['occupied']]
                        if not occupied_benches:
                            self.audio_guide.speak("I don't see anyone sitting on any benches. Exit guidance is not needed at this time.")
                        else:
                            # Announce occupied benches and ask for selection
                            bench_list = ", ".join([str(b) for b in occupied_benches[:-1]]) + (f" or {occupied_benches[-1]}" if len(occupied_benches) > 1 else str(occupied_benches[0]))
                            self.audio_guide.speak(f"Please tell me which bench you are sitting on. Are you on bench {bench_list}?")
                            print("\nEnter the bench number (1, 2, or 3) or press Enter to cancel: ")
                            user_input = input().strip()
                            
                            if user_input and user_input.isdigit():
                                selected_bench = int(user_input)
                                if selected_bench in occupied_benches:
                                    self.audio_guide.provide_exit_instructions(selected_bench)
                                    # Update bench status after providing exit instructions
                                    bench_id = f'bench{selected_bench}'
                                    self.bench_history[bench_id]['occupied'] = False
                                    self.bench_history[bench_id]['last_occupant'] = None
                                    self.bench_history[bench_id]['last_seen'] = None
                                else:
                                    self.audio_guide.speak(f"Bench {selected_bench} is not currently occupied. Please try again.")
                            else:
                                self.audio_guide.speak("Exit guidance cancelled.")
                    elif key == ord('i'):
                        self.showing_entry_guidance = not self.showing_entry_guidance
                        self.showing_exit_guidance = False
                        print(f"\nEntry guidance {'enabled' if self.showing_entry_guidance else 'disabled'}")
                    elif key == ord('h'):
                        print("\nControls:")
                        print("'q' - Quit")
                        print("'r' - Switch camera")
                        print("'u' - Update bench occupancy")
                        print("'e' - Get exit guidance")
                        print("'i' - Toggle entry guidance")
                        print("'h' - Show this help menu")
                    
                    time.sleep(0.03)  # ~30 FPS
                    
        except KeyboardInterrupt:
            print("Stopping monitoring...")
        finally:
            self.running = False
            if self.audio_thread:
                self.audio_thread.join(timeout=1.0)
            self.stop()
            
    def stop(self):
        """Stop monitoring and cleanup resources."""
        self.running = False
        self.camera_manager.release_cameras()
        cv2.destroyAllWindows()



    def draw_guidance(self, frame: np.ndarray, guidance: Dict, title: str) -> np.ndarray:
        """Draw guidance (entry or exit) on frame with high contrast for better visibility."""
        if not guidance:
            return frame

        frame_with_guidance = frame.copy()
        
        # Draw darker semi-transparent overlay for better contrast
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), 
                     (0, 0, 0), -1)
        frame_with_guidance = cv2.addWeighted(overlay, 0.5, frame_with_guidance, 0.5, 0)  # Darker overlay
        
        # Use larger font sizes and high contrast colors
        TITLE_FONT_SIZE = 1.2
        TEXT_FONT_SIZE = 0.9
        TEXT_COLOR = (255, 255, 255)  # Bright white
        TEXT_THICKNESS = 3  # Thicker text
        
        # Draw title with background box for better visibility
        title_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, TITLE_FONT_SIZE, TEXT_THICKNESS)[0]
        cv2.rectangle(frame_with_guidance, (45, 25), (55 + title_size[0], 65),
                     (0, 0, 0), -1)
        cv2.putText(frame_with_guidance, title, 
                   (50, 50), cv2.FONT_HERSHEY_SIMPLEX, TITLE_FONT_SIZE, TEXT_COLOR, TEXT_THICKNESS)
        
        y_offset = 100
        
        # Draw orientation notes if available
        if 'orientation_notes' in guidance:
            cv2.putText(frame_with_guidance, "Current Orientation:", 
                       (50, y_offset), cv2.FONT_HERSHEY_SIMPLEX, TEXT_FONT_SIZE, TEXT_COLOR, TEXT_THICKNESS)
            y_offset += 40
            for note in guidance['orientation_notes']:
                cv2.putText(frame_with_guidance, f"• {note}", 
                           (70, y_offset), cv2.FONT_HERSHEY_SIMPLEX, TEXT_FONT_SIZE, TEXT_COLOR, TEXT_THICKNESS)
                y_offset += 40
            y_offset += 20
        
        # Draw current position
        pos_text = f"Current Position: {guidance['current_position']}"
        cv2.putText(frame_with_guidance, pos_text, 
                   (50, y_offset), cv2.FONT_HERSHEY_SIMPLEX, TEXT_FONT_SIZE, TEXT_COLOR, TEXT_THICKNESS)
        y_offset += 60
        
        # Draw steps
        if 'steps_to_door' in guidance:
            cv2.putText(frame_with_guidance, "Steps to Exit:", 
                       (50, y_offset), cv2.FONT_HERSHEY_SIMPLEX, TEXT_FONT_SIZE, TEXT_COLOR, TEXT_THICKNESS)
            steps = guidance['steps_to_door']
        else:
            cv2.putText(frame_with_guidance, "Steps to Take:", 
                       (50, y_offset), cv2.FONT_HERSHEY_SIMPLEX, TEXT_FONT_SIZE, TEXT_COLOR, TEXT_THICKNESS)
            steps = guidance['steps_to_bench']
            
        y_offset += 40
        for i, step in enumerate(steps, 1):
            step_text = f"{i}. {step}"
            # Draw background box for each step
            text_size = cv2.getTextSize(step_text, cv2.FONT_HERSHEY_SIMPLEX, TEXT_FONT_SIZE, TEXT_THICKNESS)[0]
            cv2.rectangle(frame_with_guidance, (65, y_offset - 25), (75 + text_size[0], y_offset + 10),
                         (0, 0, 0), -1)
            cv2.putText(frame_with_guidance, step_text, 
                       (70, y_offset), cv2.FONT_HERSHEY_SIMPLEX, TEXT_FONT_SIZE, TEXT_COLOR, TEXT_THICKNESS)
            y_offset += 45
        
        y_offset += 20
        
        # Draw safety notes
        cv2.putText(frame_with_guidance, "Safety Notes:", 
                   (50, y_offset), cv2.FONT_HERSHEY_SIMPLEX, TEXT_FONT_SIZE, TEXT_COLOR, TEXT_THICKNESS)
        y_offset += 40
        for note in guidance['safety_notes']:
            note_text = f"• {note}"
            # Draw background box for each note
            text_size = cv2.getTextSize(note_text, cv2.FONT_HERSHEY_SIMPLEX, TEXT_FONT_SIZE, TEXT_THICKNESS)[0]
            cv2.rectangle(frame_with_guidance, (65, y_offset - 25), (75 + text_size[0], y_offset + 10),
                         (0, 0, 0), -1)
            cv2.putText(frame_with_guidance, note_text, 
                       (70, y_offset), cv2.FONT_HERSHEY_SIMPLEX, TEXT_FONT_SIZE, TEXT_COLOR, TEXT_THICKNESS)
            y_offset += 45

        return frame_with_guidance

if __name__ == "__main__":
    monitor = SimulatorMonitor()
    
    if monitor.initialize():
        print("Starting simulator monitoring...")
        monitor.run()
    else:
        print("Failed to initialize system.") 

    
exit