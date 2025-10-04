Edge Detection & Image Processing Comparison 

Multi-Algorithm Edge Detection and Comparison
A Python project to compare 11 different image processing and edge detection techniques (Canny, Sobel, LoG, Gabor, etc.) side-by-side and visualize their results, including pixel intensity histograms.

**#Techniques Implemented**
This script demonstrates and compares the following algorithms:

Technique	Description	Key Feature
1. Canny	Multi-stage algorithm for optimal edge detection.	Accurate, thin edges, low noise.
2. Sobel	Gradient-based operator using a separable filter.	Detects horizontal & vertical gradients.
3. Prewitt	A simple gradient operator (similar to Sobel).	Basic gradient-based edge detection.
4. LoG (Laplacian of Gaussian)	Second-order derivative after Gaussian smoothing.	Finds zero-crossings (edge centers).
5. Scharr	Enhanced gradient operator for a more accurate result.	Better gradient approximation than Sobel.
6. Roberts Cross	Simple 2×2 mask to detect diagonal edges.	Highly sensitive to noise.
7. Thresholding	Simple global segmentation at a fixed intensity (127).	Quick segmentation by pixel value.
8. Adaptive Thresholding	Localized thresholding for varying illumination.	Best for unevenly lit images.
9. Morphological Gradient	Boundary detection using Dilation - Erosion.	Highlights boundaries/contours.
10. DoG (Difference of Gaussians)	Subtracts two Gaussian-blurred versions of the image.	Highlights fine structures and details.
11. Gabor Filter	Directional and frequency-selective filtering.	Excellent for texture-based analysis.

Export to Sheets
🚀 Getting Started
Prerequisites
You need Python installed on your system.

Installation
Install the required computer vision and plotting libraries:

Bash

[pip install opencv-python numpy matplotlib]

Usage
Place Your Image: Add your desired input image (e.g., my_photo.jpg) to the root directory.

Update Script: Modify the image loading line in the script to point to your file:

Python

**# Load your custom image here
img = cv2.imread('my_photo.jpg')  # Update this line
Run the Comparison:**

Bash

[python your_script_name.py]

Output
The script will:

Display a single interactive window with a 3×4 plot comparing all 12 images.

Save 11 individual histogram PNG files (e.g., canny_histogram.png, sobel_histogram.png) to the root directory, showing the pixel intensity distribution of each processed image.

💡 Sample Input
The input image used for the sample output demonstration:
Input Image Example (indians-1748464_640.webp)


![indians-1748464_640](https://github.com/user-attachments/assets/dd023cd2-6c31-4dea-844a-5eadd0ad5490)





📊 Sample Output
Comparative Plot
A visual summary of all 11 algorithms and the original image:




<img width="1536" height="802" alt="Figure_1" src="https://github.com/user-attachments/assets/890d303c-c767-44c1-92b0-2657b4755aed" />






Side-by-Side Technique Comparison
(Note: Replace this with a screenshot of the main comparison plot.)

🤝 Contribution
Contributions are welcome! Feel free to suggest new filters, parameter tunings, or visualization methods by opening an issue or a pull request.

📜 License
This project is licensed under the MIT License.
