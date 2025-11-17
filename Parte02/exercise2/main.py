#!/usr/bin/env python3

import cv2  # import the opencv library
import numpy as np
from copy import deepcopy
import glob
# main function, where our code should be

def main():
    print("python main function")

    dataset_path = '/home/rafael-morais/Desktop/SAVI/SAVI_Rafael_Morais/Parte02/cat_dog_savi'

    #--------------------------------------------------
    # READING THE DATASET
    #--------------------------------------------------

    image_filenames = glob.glob(dataset_path + '/*.jpeg')
    image_filenames.sort()
    print(image_filenames)

    # Read all images
    images = []
    for image_filename in image_filenames:
        image = cv2.imread(image_filename, cv2.IMREAD_COLOR)
        images.append(image)

    #for image in images:
    #    cv2.imshow('Image X', image)
    #    cv2.waitKey(0)  # 0 means wait forever until a key is pressed

    # Read the label file
    label_filename = dataset_path + '/labels.txt'
    file_handle = open(label_filename, 'r')
    labels = []
    for line in file_handle:
        line = line[:-1]  # remove the \n at the end of the line
        labels.append(line)

    print('Labels = ' + str(labels))

    #for idx, (image, label) in enumerate(zip(images,labels)):
    #    winname = ' image ' + str(idx) + ' is a ' + label
    #    cv2.imshow(winname, image)
    #    key = cv2.waitKey(0)  # 0 means wait forever until a

    #--------------------------------------------------
    # DOING THE CLASSIFICATION
    #--------------------------------------------------

    predicted_labels = []
    for idx, (image, label) in enumerate(zip(images,labels)):

        print('image idx = ' + str(idx))

        bgr = image[10,10,:]
        b, g, r = bgr # extract the blue, green and red values into separate variables
        if g > r and g > b:
            predicted_label = 'cat'
        else:
            predicted_label = 'dog'

        predicted_labels.append(predicted_label)

    print('Predicted labels = ' + str(predicted_labels))

    # Shows all images with their labels and their predicted labels
    for idx, (image, label, predicted_label) in enumerate(zip(images,labels,predicted_labels)):
        winname = ' image ' + str(idx) + ' is a ' + label + ' pred as ' + predicted_label
        cv2.imshow(winname, image)
        key = cv2.waitKey(0)  # 0 means wait forever

    exit(0)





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
