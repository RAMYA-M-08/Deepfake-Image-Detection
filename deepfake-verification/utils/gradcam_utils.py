import cv2
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

def generate_heatmap(model, input_tensor, original_img, target_layer):

    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=input_tensor)[0]

    rgb_img = np.array(original_img)/255.0
    heatmap = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    return heatmap
