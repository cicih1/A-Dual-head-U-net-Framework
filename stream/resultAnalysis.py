import cv2
import numpy as np
from typing import Dict, Any, Tuple, List, Optional
from utils.head import CatheterAnalyzer
import utils.fit_vessel as vesselFit
import utils.fit_catheter as catheterFit

class ResultAnalysis:
    def __init__(self):
        self.analyzer = CatheterAnalyzer()
        self.config = {
            'tip_region_points': 40,
            'vessel_line_length': 60,
            'visualization': True
        }

    def extract_skeleton_points(self, skeleton_img: np.ndarray) -> np.ndarray:
        points = np.column_stack(np.where(skeleton_img > 0))
        return np.flip(points, axis=1)

    def calculate_angle(self, line1_points: Tuple, line2_points: Tuple) -> float:
        start1, end1, _ = line1_points
        start2, end2, _ = line2_points

        vector1 = end1 - start1
        vector2 = end2 - start2

        dot_product = np.dot(vector1, vector2)
        norms = np.linalg.norm(vector1) * np.linalg.norm(vector2)

        cos_angle = np.clip(dot_product / norms, -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)

        return angle_deg if angle_deg <= 90 else 180 - angle_deg

    def calculate_adjustment(self, vessel_line_points: Tuple,
                             catheter_line_points: Tuple) -> Optional[int]:
        start_pt_v, _, center_pt_v = vessel_line_points
        start_pt_c, _, center_pt_c = catheter_line_points

        vessel_direction = np.array(center_pt_v) - np.array(start_pt_v)
        vessel_direction = vessel_direction / np.linalg.norm(vessel_direction)

        head_position = np.array(center_pt_c) - np.array(center_pt_v)
        tail_position = np.array(start_pt_c) - np.array(start_pt_v)

        head_cross = np.cross(vessel_direction[:2], head_position[:2])
        tail_cross = np.cross(vessel_direction[:2], tail_position[:2])
        head_distance = abs(head_cross)
        tail_distance = abs(tail_cross)

        same_side = (head_cross * tail_cross > 0)

        if same_side:
            if head_distance > tail_distance:
                return 1 if head_cross < 0 else -1
            return 0
        return 1 if head_cross < 0 else -1

    def classification(self, vessel_line_points: Tuple,
                        catheter_line_points: Tuple) -> Optional[int]:
        start_pt_v, _, center_pt_v = vessel_line_points
        start_pt_c, _, center_pt_c = catheter_line_points
        angle = self.calculate_angle(vessel_line_points, catheter_line_points)

        vessel_direction = np.array(center_pt_v) - np.array(start_pt_v)
        vessel_direction = vessel_direction / np.linalg.norm(vessel_direction)

        head_position = np.array(center_pt_c) - np.array(center_pt_v)
        tail_position = np.array(start_pt_c) - np.array(start_pt_v)

        head_cross = np.cross(vessel_direction[:2], head_position[:2])
        tail_cross = np.cross(vessel_direction[:2], tail_position[:2])
        head_distance = abs(head_cross)
        tail_distance = abs(tail_cross)

        same_side = (head_cross * tail_cross > 0)

        D_ALLOW = 5
        A_ALLOW = 10

        if head_distance < D_ALLOW and tail_distance < D_ALLOW and angle < A_ALLOW:
            classification = 'A'
        else:
            if same_side:
                if head_distance < tail_distance:
                    classification = 'B'
                else:
                    classification = 'C'
            else:
                classification = 'D'

        # print(same_side, ' ', head_distance, ' ', tail_distance, ' ', angle, ' ', classification)
        return angle, classification

    def visulaize_results(self, vessel_skeleton: np.ndarray, catheter_skeleton: np.ndarray,
                          tip: np.ndarray, vessel_line_points: Tuple,
                          catheter_line_points: Tuple) -> np.ndarray:
        height, width = vessel_skeleton.shape
        display_img = np.zeros((height, width, 3), dtype=np.uint8)

        display_img[vessel_skeleton > 0] = [255, 0, 0]
        display_img[catheter_skeleton > 0] = [0, 255, 0]

        start_pt_v, end_pt_v, center_pt_v = vessel_line_points
        start_pt_c, end_pt_c, center_pt_c = catheter_line_points

        angle = self.calculate_angle(vessel_line_points, catheter_line_points)

        cv2.line(display_img, tuple(map(int, start_pt_v)),
                 tuple(map(int, end_pt_v)), (0, 0, 255), 2)
        cv2.line(display_img, tuple(map(int, start_pt_c)),
                 tuple(map(int, end_pt_c)), (0, 255, 255), 2)

        cv2.circle(display_img, tuple(map(int, tip)), 5, (255, 255, 255), -1)

        text_position = (int(tip[0] - 40), int(tip[1] - 20))
        # cv2.putText(display_img, f'{angle:.1f}deg', text_position,
                    # cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return display_img

    def process(self, frame: np.ndarray, features: Dict) -> Dict[str, Any]:
        # try:
        vessel_skeleton = features['skeletons'].get('vessel')
        catheter_skeleton = features['skeletons'].get('catheter')

        if vessel_skeleton is None or catheter_skeleton is None:
            return None

        tip = self.analyzer.process_image(catheter_skeleton)
        if tip is None:
            return None

        catheter_points = self.extract_skeleton_points(catheter_skeleton)
        vessel_points = self.extract_skeleton_points(vessel_skeleton)

        # 拟合导管
        tip_region_points = catheterFit.get_tip_points(
            catheter_points, tip,
            n_points=self.config['tip_region_points']
        )
        start_pt_c, end_pt_c, center_pt_c = catheterFit.fit_centered_line(
            tip_region_points, tip
        )

        # 拟合血管
        nearest_point, nearest_idx = vesselFit.find_nearest_vessel_point(
            vessel_points, tip
        )
        local_vessel_points = vesselFit.get_local_vessel_points(
            vessel_points, nearest_idx,
            length=self.config['vessel_line_length']
        )
        start_pt_v, end_pt_v, center_pt_v = vesselFit.fit_vessel_line(
            local_vessel_points, start_pt_c, end_pt_c,
            line_length=self.config['vessel_line_length']
        )

        vessel_line_points = (start_pt_v, end_pt_v, center_pt_v)
        catheter_line_points = (start_pt_c, end_pt_c, center_pt_c)

        '''adjustment = self.calculate_adjustment(
            vessel_line_points,
            catheter_line_points
        )'''

        angle, classification = self.classification(
            vessel_line_points,
            catheter_line_points
        )

        if self.config['visualization']:
            visualization = self.visulaize_results(
                vessel_skeleton, catheter_skeleton,
                tip, vessel_line_points, catheter_line_points
            )
        else:
            visualization = None

        return {
            'tip_position': tip,
            'vessel_line': vessel_line_points,
            'catheter_line': catheter_line_points,
            # 'adjustment': adjustment,
            'classification': classification,
            'visualization': visualization,
            'angle': angle
        }

        '''except Exception as e:
            print(f'结果分析错误：{str(e)}')
            return None'''

    def update_config(self, new_config: dict):
        self.config.update(new_config)

