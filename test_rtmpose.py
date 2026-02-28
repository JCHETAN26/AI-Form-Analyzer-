import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path

class RTMPoseONNX:
    def __init__(self, model_path):
        # Optimized for Mac Silicon
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_size = (192, 256) # W, H
        self.mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self.std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def preprocess(self, img, bbox):
        """
        bbox as [x1, y1, x2, y2]
        """
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        center = np.array([x1 + w/2, y1 + h/2], dtype=np.float32)
        
        # Padding 1.25x
        scale = np.array([w * 1.25, h * 1.25], dtype=np.float32)
        
        # Simple crop and resize for now
        # In a real app we'd use get_affine_transform
        aspect_ratio = self.input_size[0] / self.input_size[1]
        if scale[0] > scale[1] * aspect_ratio:
            scale[1] = scale[0] / aspect_ratio
        else:
            scale[0] = scale[1] * aspect_ratio
            
        shift = scale / 2
        src_pts = np.array([
            center - shift,
            center + shift
        ], dtype=np.float32)
        
        # To avoid complex affine math in a script, let's just crop
        crop_x1, crop_y1 = int(center[0] - shift[0]), int(center[1] - shift[1])
        crop_x2, crop_y2 = int(center[0] + shift[0]), int(center[1] + shift[1])
        
        # Pad if out of bounds
        img_h, img_w = img.shape[:2]
        pad_l = max(0, -crop_x1)
        pad_t = max(0, -crop_y1)
        pad_r = max(0, crop_x2 - img_w)
        pad_b = max(0, crop_y2 - img_h)
        
        if pad_l or pad_t or pad_r or pad_b:
            img = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0)
            crop_x1 += pad_l; crop_x2 += pad_l
            crop_y1 += pad_t; crop_y2 += pad_t
            
        crop = img[max(0, crop_y1):crop_y2, max(0, crop_x1):crop_x2]
        resized = cv2.resize(crop, self.input_size)
        
        # Normalize
        input_data = (resized.astype(np.float32) - self.mean) / self.std
        input_data = input_data.transpose(2, 0, 1)[None, ...] # [1, 3, H, W]
        
        return input_data, (center, scale)

    def postprocess(self, outputs, center, scale):
        # SimCC decoding
        # outputs shape usually [1, 17, 384] and [1, 17, 512] for 192x256
        # simcc_x: [1, 17, 384], simcc_y: [1, 17, 512]
        simcc_x, simcc_y = outputs[0], outputs[1]
        
        # Get max indices
        x_idx = np.argmax(simcc_x, axis=2)[0]
        y_idx = np.argmax(simcc_y, axis=2)[0]
        
        # Scores
        x_score = np.max(simcc_x, axis=2)[0]
        y_score = np.max(simcc_y, axis=2)[0]
        scores = (x_score + y_score) / 2
        
        # Map to 0-1 range within crop
        # simcc_split_ratio = 2.0 -> width is input_w * 2 = 384
        kpts_x = x_idx / 2.0
        kpts_y = y_idx / 2.0
        
        # Map back to original image
        res_kpts = np.zeros((17, 2), dtype=np.float32)
        res_kpts[:, 0] = (kpts_x / self.input_size[0] - 0.5) * scale[0] + center[0]
        res_kpts[:, 1] = (kpts_y / self.input_size[1] - 0.5) * scale[1] + center[1]
        
        return res_kpts, scores

def test():
    model_path = "pipeline/models/rtmpose_m_onnx/20230831/rtmpose_onnx/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504/end2end.onnx"
    detector = RTMPoseONNX(model_path)
    
    # Check session info
    print("Inputs:", [i.name for i in detector.session.get_inputs()])
    print("Outputs:", [o.name for o in detector.session.get_outputs()])

if __name__ == "__main__":
    test()
