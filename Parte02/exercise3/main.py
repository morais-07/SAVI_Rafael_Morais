#!/usr/bin/env python3

import cv2  # import the opencv library
import numpy as np
from copy import deepcopy
import glob
# main function, where our code should be

def main():
    print("python main function")

    # Classify each pixel of the image as sky or not

    dataset_path = '/home/rafael-morais/Desktop/SAVI/SAVI_Rafael_Morais/Parte02/images/praia.png'
    image = cv2.imread(dataset_path, cv2.IMREAD_COLOR)

    h,w,numchannels = image.shape

    cv2.imshow('Image', image)


    #--------------------------------------------------
    # DOING THE SEGMENTATION
    #--------------------------------------------------

    # We have three classes: sky, sand and neither

    # initialize the segmentation mask
    segmentation_mask = np.ndarray((h,w), dtype=np.uint8) # 0 means "not sky", 1 means "sky"

    # Iterate all pixels in the image

    for y in range(0,h):
        for x in range(0,w):
            b,g,r = image[y,x,:]
            if b > 180 and b > g and b > r:
                segmentation_mask[y,x] = 255 # Segmentation decision
            elif r > b and g > b:
                segmentation_mask[y,x] = 128
            elif b < 180 and b > r and b > g:
                segmentation_mask[y,x] = 0
            else:
                segmentation_mask[y,x] = 0
            
            
            # Segmentation decision

    # Show the segmentation mask
    cv2.imshow('Segmentation Mask', segmentation_mask) # multiply by 255
    cv2.waitKey(0)  # 0 means wait forever until a key is




if __name__ == '__main__':
    main()
