#!/usr/bin/env python3
# shebang line for linux / mac

from copy import deepcopy
import glob
import cv2  # import the opencv library
import numpy as np
import argparse


def main():

    # ------------------------------------
    # Setu pargparse
    # ------------------------------------
    parser = argparse.ArgumentParser(
        prog='Traffic car couter',
        description='Counts cars',
        epilog='This is finished')

    parser.add_argument('-if', '--input_filename', type=str, default='../docs/traffic.mp4')

    args = vars(parser.parse_args())
    print(args)

    # ------------------------------------
    # Open the video file
    # -------------------------------------
    capture = cv2.VideoCapture(args['input_filename'])

    # Check if the sequence was opened successfully
    if not capture.isOpened():
        print("Error: Could not open image sequence.")
    else:
        print("Image sequence opened successfully!")


    # ------------------------------------
    # Read and display all frames
    # ------------------------------------


    bbox = {'x': 700, 'y': 300, 'w': 108, 'h': 100}

    # compute the sub image

    bbox['x2']= bbox['x'] + bbox['w']
    bbox['y2']= bbox['y'] + bbox['h']
    previous_average = None
    while True:

        ret, frame = capture.read()
        if ret == False:
            break

        frame_gui = deepcopy(frame)
        
        cv2.rectangle(frame_gui, (bbox['x'], bbox['y']), (bbox['x2'], bbox['y2']), (255, 0, 0), 2)

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        box_values = frame_gray[bbox['y']:bbox['y2'], bbox['x']:bbox['x2']]
        # print('frame_gray_box.shape = ' + str(frame_gray_box))
        average = round(np.mean(box_values),1)

        cv2.putText(frame_gui, 'Average = ' + str(int(average)), (bbox['x'], bbox['y'] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        #print('average = ' + str(average))

        if previous_average is None:
            difference = average
        else:
            difference = round(abs(average - previous_average),1)

        cv2.putText(frame_gui, 'Diff = ' + str(int(difference)), (bbox['x'], bbox['y'] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        previous_average = average

        change_detection_threshold = 10
        if difference > change_detection_threshold:
            cv2.putText(frame_gui, 'CHANGE', (bbox['x'], bbox['y'] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            print('CHANGE detected!')
            

        cv2.imshow('Current frame', frame_gui)

        # Break if q is pressed
        key = cv2.waitKey(20)
        # print('key = ' + str(key))
        if key == 113:
            print('You pressed q. Quitting.')
            break


        # Read the cars passing in one lane

        
    

    cv2.destroyAllWindows()  # Close the window


if __name__ == '__main__':
    main()
