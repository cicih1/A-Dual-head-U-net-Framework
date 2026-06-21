import numpy as np
import torch
import cv2
from utils.model import UNet
from torchvision import transforms
from PIL import Image, ImageEnhance
from typing import Dict, Any


class Segmentation:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, ), (0.5, ))
        ])

        self.models = {}
        self.modes = ['vessel', 'catheter']

        for mode in self.modes:
            net = UNet(in_channels=1, num_classes=1)
            net.load_state_dict(torch.load(f'D:\\AAAResearch\\pose_state_robot_1\\code\\stream\\data\\{mode}.pth', map_location=self.device)['model_state_dict'])
            net.to(self.device)
            net.eval()
            self.models[mode] = net

    def preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        try:
            if len(frame.shape) == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            target_size = (512, 512)
            '''h, w = frame.shape[:2]
            th, tw = (480, 480)
            start_x = (w - tw) // 2
            start_y = (h - th) // 2
            frame = frame[start_y:start_y + th, start_x:start_x + tw]'''
            frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)

            pil_image = Image.fromarray(frame)
            enhanced_image = ImageEnhance.Contrast(pil_image).enhance(1.5)

            img_tensor = self.transform(enhanced_image)
            img_tensor = torch.unsqueeze(img_tensor, dim=0)

            return img_tensor
        except Exception as e:
            print(f"预处理错误: {str(e)}")
            return None

    def process(self, frame: np.ndarray) -> Dict[str, Any]:
        try:
            img_tensor = self.preprocess_frame(frame)

            results = {}
            with torch.no_grad():
                for mode in self.modes:
                    pred = self.models[mode](img_tensor.to(self.device))
                    pred = torch.squeeze(pred)
                    pred = pred.cpu().numpy()

                    pred[pred >= 0] = 255
                    pred[pred < 0] = 0
                    pred = np.uint8(pred)

                    results[mode] = pred

                    '''cv2.imshow(mode, pred)
                    cv2.waitKey(0)'''

            return {
                'segmentation_results': results,
                'original_frame': frame
            }
        except Exception as e:
            print(f"分割处理错误: {str(e)}")
            return None
