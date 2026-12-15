# Turn the pictures in numbers 
import cv2
import numpy

def rolling_mean(x, radius):
    """Average of each row with rows up to `radius` seconds before and after"""
    total = numpy.cumsum(numpy.vstack([numpy.zeros((1, x.shape[1])), x]), axis = 0)
    i = numpy.arange(len(x))
    start = numpy.maximum(i - radius, 0)
    end = numpy.minimum(i + radius + 1, len(x))
    return (total[end] - total[start]) / (end-start) [:, None]

def make_features(frames, duration):
    n = len(frames)
    pixels = frames.astype(numpy.float32) / 255
    usual = numpy.median(pixels, axis=0)

    #How cmuch hsa changed since the previous second
    change = numpy.zeros(pixels.shape[:3], numpy.float32)
    change[1:] = numpy.abs(numpy.diff(pixels, axis=0)).mean(axis=3)

    hsv = numpy.stack([cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in frames]).astype(numpy.float32) / 255

    # AI ASSISTED:
    basic = numpy.column_stack([
        change.mean(axis=(1, 2)),                      # amount of change
        (change > 0.1).mean(axis=(1, 2)),              # share of the screen that changed
        numpy.abs(pixels - usual).mean(axis=(1, 2, 3)),   # how unusual this screen is
        hsv[..., 1].mean(axis=(1, 2)),                 # how colorful
        hsv[..., 2].mean(axis=(1, 2)),                 # how bright
        pixels.std(axis=(1, 2)).mean(axis=1),          # contrast
    ])

    tiny = numpy.stack([cv2.resize(f, (8, 5), interpolation=cv2.INTER_AREA).ravel() for f in frames]) / 255

    position = numpy.column_stack([
        numpy.arange(n),                        # seconds since the start
        numpy.arange(n)[::-1],                  # seconds until the end
        numpy.arange(n) / n,
        numpy.full(n, duration),
    ])

    # info about cikirs in screen
    gray = pixels.mean(axis=3)
    look = numpy.column_stack([
        (gray > 0.85).mean(axis=(1, 2)), # share that is mostly white
        (gray < 0.2).mean(axis=(1, 2)),  # share that is mostly black
        (numpy.abs(numpy.diff(gray, axis=2)) > 0.15).mean(axis=(1, 2)), # fine detail
        (numpy.abs(numpy.diff(gray, axis=1)) > 0.15).mean(axis=(1, 2)),
    ])

    return numpy.hstack([
        basic,
        basic - basic.mean(axis=0),          # compared with the rest of this video
        rolling_mean(basic, 3),
        rolling_mean(basic, 15),
        look,
        rolling_mean(look, 5),
        numpy.tile(basic.mean(axis=0), (n, 1)), 
        numpy.tile(look.mean(axis=0), (n, 1)),
        numpy.tile(tiny.mean(axis=0), (n, 1)),
        position,
        tiny,
    ]).astype(numpy.float32)