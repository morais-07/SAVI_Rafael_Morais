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

    # Define bbox coordinates
    bbox = {'x': 699, 'y': 300, 'w': 808-699, 'h': 402-300}
    # Copute bottom right corner
    bbox['x2'] = bbox['x'] + bbox['w']
    bbox['y2'] = bbox['y'] + bbox['h']

    # Define other bboxes
    bbox2 = {'x': 500, 'y': 450, 'w': 608-500, 'h': 552-450}
    bbox2['x2'] = bbox2['x'] + bbox2['w']
    bbox2['y2'] = bbox2['y'] + bbox2['h']

    bbox3 = {'x': 808, 'y': 300, 'w': 926-808, 'h': 402-300}
    bbox3['x2'] = bbox3['x'] + bbox3['w']
    bbox3['y2'] = bbox3['y'] + bbox3['h']

    bbox4 = {'x': 926, 'y': 300, 'w': 1044-926, 'h': 402-300}
    bbox4['x2'] = bbox4['x'] + bbox4['w']
    bbox4['y2'] = bbox4['y'] + bbox4['h']

    # ------------------------------------
    # Read and display all frames
    # ------------------------------------
    previous_average = None
    previous_change_event = False
    number_of_cars = 0
    frame_count = 0
    car_active = False          # new: latch to avoid multiple counts
    stable_frames = 0           # new: how many frames with no change
    reset_threshold = 10         # new: how many stable frames before we can detect next car

    while True:

        ret, frame = capture.read()
        if ret == False:
            break

        # create image for drawing
        frame_gui = deepcopy(frame)

        # Draw the frame count
        cv2.putText(
            frame_gui, '#frame ' + str(frame_count),
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Draw the box on the image
        cv2.rectangle(frame_gui, (bbox['x'], bbox['y']), (bbox['x2'], bbox['y2']),
                      (255, 0, 0), 2)

        # Compute grayscale image for analysing
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        box_values = frame_gray[bbox['y']:bbox['y2'],  bbox['x']:bbox['x2']]
        # print('box_values = ' + str(box_values))

        average = round(np.mean(box_values), 1)  # type: ignore
        # print('average = ' + str(average))
        cv2.putText(
            frame_gui, 'mean ' + str(average),
            (bbox['x'],
             bbox['y'] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

        # Compute the difference between the previous and the current
        if previous_average is None:
            difference = 0  # TODO João has questions
        else:
            difference = round(abs(average - previous_average), 1)

        previous_average = average  # update previous average
        cv2.putText(
            frame_gui, 'dif ' + str(difference),
            (bbox['x'],
             bbox['y'] - 35),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

        # Change detection event
        change_detection_threshold = 10
        if difference > change_detection_threshold:
            change_event = True
        else:
            change_event = False

        # Selecting color for putting the change event text as a function of the value
        if change_event == True:
            color = (0, 0, 255)
        else:
            color = (255, 0, 0)

        cv2.putText(
            frame_gui, 'event ' + str(change_event),
            (bbox['x'],
             bbox['y'] - 70),
            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

        # ---------------------------
        # Count a car
        # ---------------------------
        # Option 1: Count the rising edges
        #if previous_change_event == False and change_event == True:  # a rising edge
            #number_of_cars += 1

        #previous_change_event = change_event

        # Option 2
        if change_event and not car_active:
            number_of_cars += 1
            car_active = True
            stable_frames = 0 

        if not change_event and car_active:
            stable_frames += 1
            if stable_frames >= reset_threshold:
                car_active = False 

        print('car_active = ' + str(car_active) + ' stable_frames = ' + str(stable_frames))

        # Draw the number of cars
        cv2.putText(
            frame_gui, '#cars ' + str(number_of_cars),
            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Draw image
        # cv2.imshow('Image GUI', frame_gui)
        # cv2.imshow('Image gray', frame_gray)

        # Break if q is pressed
        key = cv2.waitKey(20)
        # print('key = ' + str(key))
        if key == 113:
            print('You pressed q. Quitting.')
            break

        frame_count += 1  # update the frame count

        # Now to the other lanes

        # Draw the other boxes
        cv2.rectangle(frame_gui, (bbox2['x'], bbox2['y']), (bbox2['x2'], bbox2['y2']),
                      (0, 255, 0), 2)
        cv2.rectangle(frame_gui, (bbox3['x'], bbox3['y']), (bbox3['x2'], bbox3['y2']),
                      (0, 255, 255), 2)
        cv2.rectangle(frame_gui, (bbox4['x'], bbox4['y']), (bbox4['x2'], bbox4['y2']),
                      (255, 255, 0), 2)
        

        # Mean values for the other boxes

        box_values2 = frame_gray[bbox2['y']:bbox2['y2'],  bbox2['x']:bbox2['x2']]
        average2 = round(np.mean(box_values2), 1)  # type: ignore
        cv2.putText(
            frame_gui, 'mean ' + str(average2),
            (bbox2['x'],
             bbox2['y'] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
        box_values3 = frame_gray[bbox3['y']:bbox3['y2'],  bbox3['x']:bbox3['x2']]
        average3 = round(np.mean(box_values3), 1)  # type: ignore 
        cv2.putText(
            frame_gui, 'mean ' + str(average3),
            (bbox3['x'],
             bbox3['y'] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
        
        box_values4 = frame_gray[bbox4['y']:bbox4['y2'],  bbox4['x']:bbox4['x2']]
        average4 = round(np.mean(box_values4), 1)  # type: ignore
        cv2.putText(
            frame_gui, 'mean ' + str(average4),
            (bbox4['x'],
             bbox4['y'] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)
        
        # Compute the difference between the previous and the current for the other boxes

        if previous_average is None:
            difference2 = 0  
            difference3 = 0
            difference4 = 0
        else:
            difference2 = round(abs(average2 - previous_average), 1)
            difference3 = round(abs(average3 - previous_average), 1)
            difference4 = round(abs(average4 - previous_average), 1)

        if difference2 > change_detection_threshold:
            change_event2 = True
        else:
            change_event2 = False

        if difference3 > change_detection_threshold:
            change_event3 = True
        else:
            change_event3 = False

        if difference4 > change_detection_threshold:
            change_event4 = True
        else:
            change_event4 = False

        # Selecting color for putting the change event text as a function of the value
        if change_event2 == True:
            color2 = (0, 0, 255)
        else:
            color2 = (0, 255, 0)

        if change_event3 == True:
            color3 = (0, 0, 255)
        else:
            color3 = (0, 255, 255)

        if change_event4 == True:
            color4 = (0, 0, 255)
        else:
            color4 = (255, 255, 0)

        # Draw the change events for the other boxes
        cv2.putText(
            frame_gui, 'event ' + str(change_event2),
            (bbox2['x'],
             bbox2['y'] - 70),
            cv2.FONT_HERSHEY_SIMPLEX, 1, color2, 2, cv2.LINE_AA)
        
        cv2.putText(
            frame_gui, 'event ' + str(change_event3),
            (bbox3['x'],
             bbox3['y'] - 70),
            cv2.FONT_HERSHEY_SIMPLEX, 1, color3, 2, cv2.LINE_AA)
        
        cv2.putText(
            frame_gui, 'event ' + str(change_event4),
            (bbox4['x'],
             bbox4['y'] - 70),
            cv2.FONT_HERSHEY_SIMPLEX, 1, color4, 2, cv2.LINE_AA)
        
        # Show the final image with all the annotations

        cv2.imshow('Image GUI', frame_gui)
        
    cv2.destroyAllWindows()  # Close the window


if __name__ == '__main__':
    main()
