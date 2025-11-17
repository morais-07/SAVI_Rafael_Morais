#!/usr/bin/env python3

import cv2  # import the opencv library
import numpy as np
from copy import deepcopy
import glob
# main function, where our code should be

def main():
    print("python main function")

    # Classify each pixel of the image as sky or not

    dataset_path = '/home/rafael-morais/Desktop/SAVI/SAVI_Rafael_Morais/Parte02/images/scene.png'
    image = cv2.imread(dataset_path, cv2.IMREAD_COLOR)
    H,W,numchannels = image.shape

    template_path = '/home/rafael-morais/Desktop/SAVI/SAVI_Rafael_Morais/Parte02/images/template.png'
    template = cv2.imread(dataset_path, cv2.IMREAD_COLOR)
    h,w,numchannels = template.shape   

    # Apply template Matching
    result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    print('result = ' + str(result))

    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    
    print('max_val = ' + str(max_val))

    # Draw a rectagle on the original image
    top_left = max_loc
    bottom_right = (top_left[0] + h, top_left[1] + w)
    
    cv2.rectangle(image, top_left,bottom_right, (255,0,0), 3)
    
    cv2.imshow('Template', template)
    cv2.imshow('Scene', image)
    cv2.imshow('Result', result)
    cv2.waitKey(0)  # 0 means wait forever until a key is




if __name__ == '__main__':
    main()
