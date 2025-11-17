import cv2  # import the opencv library


# main function, where our code should be
def main():
    print("python main function")

    image = cv2.imread('lake.jpg', cv2.IMREAD_COLOR)
    cv2.imshow('Original', image)

    # Make the image darker on the rigth side
    h, w, channels = image.shape

    middle_width = round(w / 2)
    for y in range(0, h):
        for x in range(middle_width, w):
            bgr = image[y, x, :]
            bgr_darkened = bgr * 0.5
            image[y, x, :] = bgr_darkened
        
    cv2.imshow('Darkened Right Side', image)    
    cv2.waitKey(0)  # 0 means wait forever until a key is pressed


if __name__ == '__main__':
    main()
