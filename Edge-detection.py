import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load your custom image here
img = cv2.imread('indians-1748464_640.webp')  # Replace with your image path
if img is None:
    raise ValueError("Image not found. Check the file path!")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img_gaussian = cv2.GaussianBlur(gray, (3, 3), 0)

# Edge Detection Techniques

# 1. Canny
img_canny = cv2.Canny(img, 100, 200)

# 2. Sobel
img_sobelx = cv2.Sobel(img_gaussian, cv2.CV_8U, 1, 0, ksize=5)
img_sobely = cv2.Sobel(img_gaussian, cv2.CV_8U, 0, 1, ksize=5)
img_sobel = img_sobelx + img_sobely

# 3. Prewitt
kernelx = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
kernely = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
img_prewittx = cv2.filter2D(img_gaussian, -1, kernelx)
img_prewitty = cv2.filter2D(img_gaussian, -1, kernely)
img_prewitt = img_prewittx + img_prewitty

# 4. LoG
img_log = cv2.Laplacian(img_gaussian, cv2.CV_64F)

# 5. Scharr
scharrx = cv2.Scharr(img_gaussian, cv2.CV_64F, 1, 0)
scharry = cv2.Scharr(img_gaussian, cv2.CV_64F, 0, 1)
img_scharr = cv2.convertScaleAbs(scharrx + scharry)

# 6. Roberts
roberts_cross_v = np.array([[1, 0], [0, -1]])
roberts_cross_h = np.array([[0, 1], [-1, 0]])
img_robertsx = cv2.filter2D(img_gaussian, -1, roberts_cross_v)
img_robertsy = cv2.filter2D(img_gaussian, -1, roberts_cross_h)
img_roberts = img_robertsx + img_robertsy

# 7. Thresholding
_, img_thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# 8. Adaptive Thresholding
img_adapt_thresh = cv2.adaptiveThreshold(img_gaussian, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 11, 2)

# 9. Morphological Gradient
kernel = np.ones((3, 3), np.uint8)
morph_gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)

# 10. DoG
blur1 = cv2.GaussianBlur(gray, (5, 5), 1)
blur2 = cv2.GaussianBlur(gray, (9, 9), 2)
img_dog = blur1 - blur2

# 11. Gabor Filter
gabor_kernel = cv2.getGaborKernel((21, 21), 8.0, np.pi/4, 10.0, 0.5, 0, ktype=cv2.CV_32F)
img_gabor = cv2.filter2D(gray, cv2.CV_8UC3, gabor_kernel)

# Titles and Descriptions
titles = ['Original Image', 'Canny', 'Sobel', 'Prewitt',
          'LoG', 'Scharr', 'Roberts', 'Thresholding',
          'Adaptive Thresholding', 'Morph Gradient', 'DoG', 'Gabor']

images = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB), img_canny, img_sobel, img_prewitt,
          img_log, img_scharr, img_roberts, img_thresh,
          img_adapt_thresh, morph_gradient, img_dog, img_gabor]

descriptions = [
    "Reference image used for all comparisons.",
    "Canny: Accurate, good for detecting thin edges, low noise.",
    "Sobel: Detects horizontal & vertical edges, better than Prewitt.",
    "Prewitt: Simpler than Sobel, used for teaching basic gradient edges.",
    "LoG: Detects edges using second-order derivative + Gaussian smoothing.",
    "Scharr: Better gradient approximation than Sobel, highlights detail.",
    "Roberts: Detects diagonal edges, simple but sensitive to noise.",
    "Thresholding: Quick segmentation based on fixed pixel values.",
    "Adaptive Thresholding: Useful for uneven lighting, localized segmentation.",
    "Morphological Gradient: Detects boundaries using dilation - erosion.",
    "DoG: Difference of two Gaussians; highlights fine structures.",
    "Gabor: Best for texture and direction-based edge detection."
]

# Display Edge Images
plt.figure(figsize=(20, 15))
for i in range(len(images)):
    plt.subplot(3, 4, i + 1)
    cmap = 'gray' if len(images[i].shape) == 2 else None
    plt.imshow(images[i], cmap=cmap)
    plt.title(titles[i], fontsize=12)
    plt.xlabel(descriptions[i], fontsize=8)
    plt.xticks([])
    plt.yticks([])
plt.tight_layout()
plt.show()

# Plot and Save Histograms
for i in range(1, len(images)):  # Skip 'Original Image'
    plt.figure(figsize=(6, 4))
    img_gray = images[i] if len(images[i].shape) == 2 else cv2.cvtColor(images[i], cv2.COLOR_RGB2GRAY)
    plt.hist(img_gray.ravel(), bins=256, range=(0, 256), color='black')
    plt.title(f"Histogram of {titles[i]}")
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.tight_layout()

    # Save the histogram image
    filename = f"{titles[i].replace(' ', '_').lower()}_histogram.png"
    plt.savefig(filename)
    plt.show()
