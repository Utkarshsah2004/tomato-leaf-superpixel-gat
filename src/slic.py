from skimage.segmentation import slic
from skimage.color import rgb2lab

NUM_SUPERPIXELS=50
def create_superpixels(image):
    
    # SLIC expects image values in a reasonable image range.
    # Convert normalized [-1,1] image back to [0,1].
    image_01 = (image + 1.0) / 2.0
    
    segments = slic(
        image_01,
        n_segments=NUM_SUPERPIXELS,
        compactness=10,
        start_label=0
    )
    
    return segments