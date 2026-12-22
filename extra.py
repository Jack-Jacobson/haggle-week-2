"""helper function about a sharper pic and where screen moves"""
import cv2
import numpy

from features import rolling_mean

def extra_features(frames):
    change = numpy.zeros(frames.shape[:3], numpy.float32)
    change[1:] = numpy.abs(numpy.diff(frames.astype(numpy.float32) / 255, axis = 0)).mean(axis=3)
    areas = numpy.stack([cv2.resize(c, (8, 5), interpolation=cv2.INTER_AREA).ravel() for c in change])
    where = numpy.hstack([rolling_mean(areas, 5), rolling_mean(areas, 15)])
    layout = numpy.stack([cv2.resize(f, (16, 9), interpolation=cv2.INTER_AREA).mean(axis=2).ravel() for f in frames]) / 255
    return where.astype(numpy.float32), layout.astype(numpy.float32)
    