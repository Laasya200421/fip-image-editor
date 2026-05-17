
import cv2
import numpy as np

def denoise_image(img_bgr, median_ksize=3, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21):
    """
    Denoise a BGR image using:
      1) median filter (good for salt & pepper noise)
      2) fast non-local means denoising for color images (preserves edges)

    Returns a new denoised image.
    """
    if img_bgr is None:
        return None

    k = int(median_ksize)
    if k % 2 == 0:
        k += 1
    k = max(3, min(k, 21))  # keep it small; median gets expensive quickly

    h = float(h)
    hColor = float(hColor)
    templateWindowSize = int(templateWindowSize)
    searchWindowSize = int(searchWindowSize)

    # OpenCV expects odd window sizes >= 3 for NLM
    if templateWindowSize % 2 == 0:
        templateWindowSize += 1
    if searchWindowSize % 2 == 0:
        searchWindowSize += 1
    templateWindowSize = max(3, min(templateWindowSize, 21))
    searchWindowSize = max(7, min(searchWindowSize, 51))

    median = cv2.medianBlur(img_bgr, ksize=k)
    denoised = cv2.fastNlMeansDenoisingColored(
        median,
        None,
        h=h,
        hColor=hColor,
        templateWindowSize=templateWindowSize,
        searchWindowSize=searchWindowSize
    )
    return denoised

def clamp_roi(roi, shape):
    """
    roi: (x1,y1,x2,y2) may be unsorted
    shape: image shape (H,W,...) used to clamp
    returns normalized (x1,y1,x2,y2) or None if too small
    """
    if roi is None:
        return None
    x1, y1, x2, y2 = roi
    x1, x2 = sorted([int(x1), int(x2)])
    y1, y2 = sorted([int(y1), int(y2)])

    h, w = shape[:2]
    x1 = int(np.clip(x1, 0, w - 1))
    x2 = int(np.clip(x2, 1, w))
    y1 = int(np.clip(y1, 0, h - 1))
    y2 = int(np.clip(y2, 1, h))

    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None
    return x1, y1, x2, y2


def blur_region(img_bgr, roi, ksize=21, sigma=0.0):
    """
    Apply Gaussian blur inside ROI, return new image.
    """
    roi = clamp_roi(roi, img_bgr.shape)
    if roi is None:
        return None

    k = int(ksize)
    if k % 2 == 0:
        k += 1
    k = max(3, min(k, 101))
    sigma = float(sigma)

    x1, y1, x2, y2 = roi
    out = img_bgr.copy()
    region = out[y1:y2, x1:x2]
    out[y1:y2, x1:x2] = cv2.GaussianBlur(region, (k, k), sigmaX=sigma)
    return out


def copy_region(img_bgr, roi):
    """
    Return clipboard (ROI image) or None.
    """
    roi = clamp_roi(roi, img_bgr.shape)
    if roi is None:
        return None
    x1, y1, x2, y2 = roi
    return img_bgr[y1:y2, x1:x2].copy()


def cut_region(img_bgr, roi, fill_color=(255, 255, 255)):
    """
    Return (new_image, clipboard) or (None, None) if ROI invalid.
    """
    roi = clamp_roi(roi, img_bgr.shape)
    if roi is None:
        return None, None
    x1, y1, x2, y2 = roi
    clip = img_bgr[y1:y2, x1:x2].copy()
    out = img_bgr.copy()
    out[y1:y2, x1:x2] = fill_color
    return out, clip


def paste_clipboard(img_bgr, clip_bgr, top_left_xy):
    """
    Paste clip_bgr into img_bgr at top-left (x,y), clipped to image bounds.
    Return new image or None if no clip or invalid.
    """
    if clip_bgr is None:
        return None

    x, y = map(int, top_left_xy)
    h, w = img_bgr.shape[:2]
    ch, cw = clip_bgr.shape[:2]

    x1 = int(np.clip(x, 0, w - 1))
    y1 = int(np.clip(y, 0, h - 1))
    x2 = min(w, x1 + cw)
    y2 = min(h, y1 + ch)

    paste_w = x2 - x1
    paste_h = y2 - y1
    if paste_w <= 1 or paste_h <= 1:
        return None

    out = img_bgr.copy()
    out[y1:y2, x1:x2] = clip_bgr[:paste_h, :paste_w]
    return out


def brightness_contrast(img_bgr, alpha=1.0, beta=0):
    """
    new = alpha*img + beta (OpenCV convertScaleAbs)
    """
    alpha = float(alpha)
    beta = int(beta)
    return cv2.convertScaleAbs(img_bgr, alpha=alpha, beta=beta)


def sharpen(img_bgr, strength=1.0):
    """
    Unsharp mask-like: out = (1+s)*img - s*blur
    """
    s = float(strength)
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=2.0)
    out = cv2.addWeighted(img_bgr, 1.0 + s, blurred, -s, 0)
    return out


def to_grayscale_bgr(img_bgr):
    """
    Convert to grayscale, then back to BGR for consistent display.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def edge_detect_bgr(img_bgr, t1=50, t2=150):
    """
    Canny edges, returned as BGR image for consistent display.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, int(t1), int(t2))
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

def rotate_image(img_bgr, clockwise=True):
    """
    Rotates the image 90 degrees.
    """
    # cv2.rotate is highly optimized for 90-degree increments
    code = cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE
    return cv2.rotate(img_bgr, code)

def flip_image(img_bgr, flip_code):
    """
    Flips the image: 
    0 = vertical, 1 = horizontal, -1 = both
    """
    return cv2.flip(img_bgr, flip_code)

# ---------- Advanced Filters ----------

def histogram_equalization_bgr(img_bgr):
    """
    Global Histogram Equalization with Blending.
    Uses YCrCb color space for better luminance separation,
    then blends 50/50 with the original to prevent the "washed out" look.
    """
    # 1. Convert to YCrCb (Better for separation than LAB for simple equalization)
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    # 2. Equalize ONLY the Y (Luminance) channel
    y_eq = cv2.equalizeHist(y)

    # 3. Merge back
    merged = cv2.merge((y_eq, cr, cb))
    processed = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    # 4. BLEND: Mix the processed image with the original (e.g., 50% strength)
    # Adjust 'alpha' (0.5) to change strength. 0.3 = subtle, 0.7 = strong.
    return cv2.addWeighted(img_bgr, 0.5, processed, 0.5, 0)


def clahe_bgr(img_bgr, clip_limit=2.0, tile_grid=(8, 8)):
    """Adaptive histogram equalization (CLAHE) that preserves color."""
    # 1. Convert to LAB color space
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    
    # 2. Split the channels
    l, a, b = cv2.split(lab)
    
    # 3. Create CLAHE and apply it ONLY to the L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_clahe = clahe.apply(l)
    
    # 4. Merge back
    merged = cv2.merge((l_clahe, a, b))
    
    # 5. Convert back to BGR
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def median_filter(img_bgr, ksize=5):
    """Noise reduction using median filtering."""
    ksize = max(3, ksize | 1)
    return cv2.medianBlur(img_bgr, ksize)


def bilateral_filter(img_bgr, d=9, sigma_color=75, sigma_space=75):
    """Edge-preserving smoothing."""
    return cv2.bilateralFilter(img_bgr, d, sigma_color, sigma_space)


# ---------- Improved Artistic Filters ----------

def pencil_sketch(img_bgr, ksize=21, color=False):
    """
    Improved Pencil Sketch.
    - ksize: Controls the 'fuzziness' of the shading (odd number).
    - color: If True, blends the sketch with original colors (Color Pencil effect).
    """
    # Ensure ksize is odd
    k = int(ksize) | 1
    
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    
    # Gaussian blur performs the "smudge"
    blur = cv2.GaussianBlur(inv, (k, k), 0)
    
    # Color Dodge Logic: Divide gray by inverted blur
    sketch = cv2.divide(gray, 255 - blur, scale=256)
    
    if color:
        # Merge the sketch back into the original color image
        # We convert sketch to BGR then blend using "Multiply" mode logic
        sketch_bgr = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
        return cv2.multiply(img_bgr, sketch_bgr, scale=1/255.0, dtype=cv2.CV_8U)
    else:
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


def cartoonize(img_bgr, edges_val=9, smooth_val=7):
    """
    High-Quality Cartoon Effect using Pyramid Filtering.
    - smooth_val: Number of repetitions for the bilateral filter (makes it look 'painted').
    - edges_val: Block size for adaptive threshold (controls edge thickness).
    """
    # 1. Edge Detection
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Median blur reduces noise before finding edges
    gray_blur = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(
        gray_blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        blockSize=max(3, edges_val | 1), # Ensure odd
        C=2
    )
    
    # 2. Color Smoothing (Pyramid Down/Up trick)
    # Downscaling speeds up processing and abstracts details
    color = img_bgr
    for _ in range(2): 
        color = cv2.pyrDown(color)
        
    # Apply bilateral filter repeatedly for a "flat" look
    for _ in range(smooth_val):
        color = cv2.bilateralFilter(color, d=9, sigmaColor=9, sigmaSpace=7)
        
    # Upscale back to original size
    for _ in range(2): 
        color = cv2.pyrUp(color)
    
    # Resize to match original exactly (handle rounding errors in pyramids)
    h, w = img_bgr.shape[:2]
    color = cv2.resize(color, (w, h)) 
    
    # 3. Combine Color + Edges
    # Convert single-channel edges to 3-channel for bitwise operation
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_and(color, edges_bgr)


def oil_painting_effect(img_bgr, radius=4, dyn_ratio=1):
    """
    Simulates oil painting using OpenCV's stylization (if available) 
    or a manual erosion/dilation sequence for standard OpenCV.
    """
    # This is a manual approximation of oil painting that works in standard OpenCV
    # without needing the 'opencv-contrib' extra modules.
    
    # 1. Reduce color palette (Quantization)
    data = img_bgr.reshape((-1, 3))
    data = np.float32(data)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    K = 8  # Number of colors
    _, label, center = cv2.kmeans(data, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    center = np.uint8(center)
    res = center[label.flatten()]
    quantized = res.reshape((img_bgr.shape))

    # 2. Apply "wet paint" look
    # Opening (Erosion followed by Dilation) removes small details/texture
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
    oil = cv2.morphologyEx(quantized, cv2.MORPH_OPEN, kernel)
    
    return oil

def get_histogram_image(img_bgr):
    """
    Creates a visual plot of the RGB histogram using pure OpenCV.
    Returns an image (BGR) of the plot.
    """
    h, w = img_bgr.shape[:2]
    # Create a black canvas for the plot
    hist_w, hist_h = 512, 300
    hist_img = np.zeros((hist_h, hist_w, 3), dtype=np.uint8)
    
    # Calculate histogram for each channel
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)] # B, G, R
    for i, color in enumerate(colors):
        # Calculate hist: [image], [channel], mask, [size], [range]
        hist = cv2.calcHist([img_bgr], [i], None, [256], [0, 256])
        # Normalize to fit in the plot height
        cv2.normalize(hist, hist, 0, hist_h, cv2.NORM_MINMAX)
        
        # Draw the line
        for x in range(1, 256):
            pt1 = (int((x - 1) * (hist_w / 256)), hist_h - int(hist[x - 1]))
            pt2 = (int(x * (hist_w / 256)), hist_h - int(hist[x]))
            cv2.line(hist_img, pt1, pt2, color, 2)
            
    return hist_img