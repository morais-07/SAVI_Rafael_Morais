#!/usr/bin/env python3

import cv2  # import the opencv library
import numpy as np
from copy import deepcopy
# main function, where our code should be

def main():
    print("python main function")

    original_image = cv2.imread('lake.jpg', cv2.IMREAD_COLOR)
    
    #cv2.imshow('Original', image)
    # Make the image darker on the rigth side
    
    h, w, channels = original_image.shape
    factor = 1
    middle_width = round(w / 2)

    factors = np.linspace(1, 0, 100)
    print('factores = ' + str(factors)) 
    
    for factor in factors:

        image = deepcopy(original_image)

        for y in range(0, h):
            for x in range(middle_width, w):
                bgr = image[y, x, :]
                bgr_darkened = bgr * factor
                image[y, x, :] = bgr_darkened
        
        cv2.imshow('Darkened Right Side', image)    
        cv2.waitKey(25)  # 0 means wait forever until a key is pressed

    cv2.waitKey(0)

if __name__ == '__main__':
    main()
