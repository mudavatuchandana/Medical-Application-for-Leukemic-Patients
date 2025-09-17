from django.shortcuts import render
from .forms import NewPatientForm
import tensorflow as tf
import cv2 as cv
import os
import numpy as np

IMAGE_RESIZE_X = 200  
IMAGE_RESIZE_Y = 200  
KEEP_COLOR = False 

# Project root directory (where manage.py is)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  

def read_and_crop_image(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    thresh = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)[1]
    result = cv.bitwise_and(image, image, mask=thresh)
    result[thresh==0] = [255,255,255] 
    (x, y, z_) = np.where(result > 0)
    mnx = np.min(x)
    mxx = np.max(x)
    mny = np.min(y)
    mxy = np.max(y)
    crop_img = image[mnx:mxx, mny:mxy, :]
    
    border_v = 0
    border_h = 0
    if (IMAGE_RESIZE_Y/IMAGE_RESIZE_X) >= (crop_img.shape[0]/crop_img.shape[1]):
        border_v = int((((IMAGE_RESIZE_Y/IMAGE_RESIZE_X)*crop_img.shape[1])-crop_img.shape[0])/2)
    else:
        border_h = int((((IMAGE_RESIZE_Y/IMAGE_RESIZE_X)*crop_img.shape[0])-crop_img.shape[1])/2)
    
    crop_img = cv.copyMakeBorder(crop_img, border_v, border_v, border_h, border_h, cv.BORDER_CONSTANT, 0)
    resized_image = cv.resize(crop_img, (IMAGE_RESIZE_X, IMAGE_RESIZE_Y))
    
    if KEEP_COLOR:
        return resized_image
    else:
        return cv.cvtColor(resized_image, cv.COLOR_BGR2GRAY)

class Project():
    
    def __init__(self, im):
        self.image = im
        self.height, self.width, self.nbchannels = im.shape
        self.size = self.width * self.height
        self.maskONEValues = [1<<i for i in range(8)]
        self.maskONE = self.maskONEValues.pop(0)
        self.maskZEROValues = [255-(1<<i) for i in range(8)]
        self.maskZERO = self.maskZEROValues.pop(0)
        self.curwidth = 0
        self.curheight = 0
        self.curchan = 0

    def put_binary_value(self, bits):
        for c in bits:
            val = list(self.image[self.curheight,self.curwidth])
            if int(c):
                val[self.curchan] = int(val[self.curchan]) | self.maskONE 
            else:
                val[self.curchan] = int(val[self.curchan]) & self.maskZERO 
            self.image[self.curheight,self.curwidth] = tuple(val)
            self.next_slot() 

    def next_slot(self):
        if self.curchan == self.nbchannels-1:
            self.curchan = 0
            if self.curwidth == self.width-1:
                self.curwidth = 0
                if self.curheight == self.height-1:
                    self.curheight = 0
                    if self.maskONE == 128:
                        raise Exception("No available slot remaining (image filled)")
                    else:
                        self.maskONE = self.maskONEValues.pop(0)
                        self.maskZERO = self.maskZEROValues.pop(0)
                else:
                    self.curheight += 1
            else:
                self.curwidth += 1
        else:
            self.curchan += 1

    def read_bit(self):
        val = self.image[self.curheight,self.curwidth][self.curchan]
        val = int(val) & self.maskONE
        self.next_slot()
        return "1" if val > 0 else "0"
    
    def read_byte(self):
        return self.read_bits(8)

    def read_bits(self, nb): 
        bits = ""
        for _ in range(nb):
            bits += self.read_bit()
        return bits

    def byteValue(self, val):
        return self.binary_value(val, 8)

    def binary_value(self, val, bitsize):
        binval = bin(val)[2:]
        if len(binval) > bitsize:
            raise Exception("Binary value larger than the expected size, catastrophic failure.")
        while len(binval) < bitsize:
            binval = "0" + binval
        return binval

    def encode_text(self, txt):
        l = len(txt)
        binl = self.binary_value(l, 16)
        self.put_binary_value(binl)
        for char in txt:
            self.put_binary_value(self.byteValue(ord(char)))
        return self.image
       
    def decode_text(self):
        ls = self.read_bits(16)
        l = int(ls, 2)
        i = 0
        unhideTxt = ""
        while i < l:
            unhideTxt += chr(int(self.read_byte(), 2))
            i += 1
        return unhideTxt

def saveLocalFile(f, fname):
    assets_path = os.path.join(BASE_DIR, 'assets')
    os.makedirs(assets_path, exist_ok=True)
    with open(os.path.join(assets_path, str(fname)), 'wb') as localFile:
        for chunk in f.chunks():
            localFile.write(chunk)

def classify(f):
    model_path = os.path.join(BASE_DIR, "new_model.h5")
    model = tf.keras.models.load_model(model_path)
    
    img = cv.imread(f)
    changed_img = read_and_crop_image(img)
    
    X = np.expand_dims(changed_img, axis=0)
    if not KEEP_COLOR:
        X = np.expand_dims(X, axis=-1)
    X = X / 255.0
    
    ans = model.predict(X)
    return str(ans[0][0])

def encrypt(msg):
    img_path = os.path.join(BASE_DIR, "assets", str(file))
    img = cv.imread(img_path)
    obj = Project(img)
    return obj.encode_text(msg)

def index(request):
    if request.method == 'POST':
        _formData = NewPatientForm(request.POST, request.FILES)
        if _formData.is_valid():
            global file
            file = _formData.cleaned_data["file"]
            saveLocalFile(request.FILES["file"], file)
            
            f = os.path.join(BASE_DIR, "assets", str(file))
            output_folder = os.path.join(BASE_DIR, "media", "patient")
            os.makedirs(output_folder, exist_ok=True)
            output_file = str(file).split(".")[0] + ".png"
            output_path = os.path.join(output_folder, output_file)
            
            cv.imwrite(output_path, encrypt(classify(f)))
            
            return render(
                request,
                'patient/index.html',
                context={
                    'showDownload': True,
                    'form': NewPatientForm(),
                    'fname': output_file,
                    'file_url': f"/media/patient/{output_file}"
                }
            )

    # This is the default render if not POST or invalid form
    return render(
        request,
        'patient/index.html',
        {
            'showDownload': False,
            'form': NewPatientForm()
        }
    )
