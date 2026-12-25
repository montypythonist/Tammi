from transformers import (
    BeitImageProcessor,
    BeitForImageClassification,
)
from PIL import Image # pip install pillow
import cv2 as cv # pip install opencv-python
import torch
import torchvision
import torch.nn.functional as F
import pyefficiency as pyef # i made this module !!!
import sounddevice as sd
import numpy as np
import threading
import noisereduce as nr
from collections import deque
import whisper # pip install openai-whisper

# why are the dependencies in a file by themselves? it makes it easier to organize them, leave me alone
print("dependencies imported successfully...")