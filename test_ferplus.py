# -*- coding: utf-8 -*-
r"""Checks that the face-expression CNN loads and answers.   python test_ferplus.py"""
import base64
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.ai.face_ferplus import FerPlusClassifier, FerPlusUnavailable

c = FerPlusClassifier()
print("model file present:", c.files_present())
grey = bytes([128] * 4096)          # a flat grey picture: only checks that the model runs
try:
    t = time.time()
    r = c.predict([base64.b64encode(grey).decode()])
    print("loaded + answered in %.1f s" % (time.time() - t))
    print(r[0]["label"], r[0]["confidence"])
    t = time.time()
    c.predict([base64.b64encode(grey).decode()] * 5)
    print("5 pictures: %.0f ms" % ((time.time() - t) * 1000))
    print("OK")
except FerPlusUnavailable as e:
    print("NOT READY:", e)
