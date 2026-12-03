import cv2
import numpy as np
from matplotlib import pyplot as plt
from typing import List
import scipy.ndimage.filters as flt

def clahe(img, clip=2.0, size=32):
    #contrast enhancement
    if size == None:
        clahe = cv2.createCLAHE(clipLimit=clip)
    else:
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(size,size)) # depois deixar esse
    
    cl = clahe.apply(np.array(img).astype(np.uint8))
    return cl

def draw_contours(contours: List, image: np.array, biggest: bool = True) -> tuple:
    """
    Draw contour on images

    contours: The list of the contour of the image
    image: The screening mammography
    biggest: If True, draws the biggest contour, else draw other contours

    returns: image with associate contours, binary mask of the contour
    """

    biggest_contour = max(contours, key=cv2.contourArea)
    # Create a mask image with the same size as the original image
    mask = np.zeros_like(image)
    # Convert the mask image to grayscale
    if len(image.shape) == 3:
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask

    if biggest:
        # Draw the biggest contour on the mask image
        # cv2.drawContours(mask_gray, [biggest_contour], -1, (255, 255, 255), -1)
        cv2.drawContours(mask_gray, [biggest_contour], -1, 255, -1)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.drawContours(image, [biggest_contour], -1, (255, 0, 0), 3)

        # Set the pixels inside the removed contours to red
    # image[mask_gray == 255] = 255
    else:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        for contour in contours:
            if cv2.contourArea(contour) != cv2.contourArea(biggest_contour):
                cv2.drawContours(mask_gray, [contour], -1, (255, 255, 255), -1)
                cv2.drawContours(image, [contour], -1, (255, 0, 0), 2)
    return image, mask_gray

def get_contours(image, thresh_low: int = 5, thresh_high: int = 255) -> List:
    """
    Get the list of contours of an image with opencv

    image: The screening mammography
    thresh_low: Lower bound for the threshold of the image
    thresh_high : Upper bound for the threshold of the image

    returns: The list of contours of the image
    """
    cinza = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Perform thresholding to create a binary image
    _, binary = cv2.threshold(cinza, thresh_low, thresh_high, cv2.THRESH_BINARY)

    # Find contours in the binary image
    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return contours

def remove_annotation(
        image: np.array, thresh_high: int = 255, thresh_low: int = 5
    ) -> np.array:
        """
        Remove annotation in image

        image: The screening mammography

        returns: Image without annotation
        """
        shape = image.shape
        # Get contours
        contours = get_contours(
            image, thresh_low=thresh_low, thresh_high=thresh_high
        )
        biggest_contour = max(contours, key=cv2.contourArea)
        # Apply mask on biggest contour
        mask = draw_contours(contours, image, biggest=True)[1]
        # # Remove small spaces at the top and bottom of image
        # _, y, _, h = cv2.boundingRect(biggest_contour)
        # image = image[y + 50 : y + h, :]
        # # Resize image to correct shape
        #image = cv2.resize(image, shape)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        print(f'Image shape after resizing: {image.shape} and mask shape: {mask.shape}')
        return cv2.bitwise_and(image, mask), mask


def crop(img):
    """
    Crop ROI from image.
    """

    # Otsu's thresholding after Gaussian filtering
    img_normalized = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    img_uint8 = img_normalized.astype(np.uint8)
    blur = cv2.GaussianBlur(img_uint8,(3,3),1)
    _, breast_mask = cv2.threshold(blur,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    
    cnts, _ = cv2.findContours(breast_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key = cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)

    return img[y:y+h, x:x+w]