import torchvision.transforms as T
from PIL import Image

class Augmentation:
    def __init__(self, color_jitter=True, brightness=0.1, contrast=0.05, saturation=0.05, random_grayscale=0.05):
        self.color_jitter = color_jitter
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.random_grayscale = random_grayscale

    def __call__(self, image):
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        if self.color_jitter:
            image = T.ColorJitter(self.brightness, self.contrast, self.saturation)(image)
        if self.random_grayscale:
            image = T.RandomGrayscale(self.random_grayscale)(image)
        return image