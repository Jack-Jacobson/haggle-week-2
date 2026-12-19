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

def jump_sizes(tiny, k):
    """How different each second is from the k seconds before it and after it"""
    i = numpy.arange(len(tiny))
    before = numpy.abs(tiny - tiny[numpy.maximum(i - k, 0)]).mean(axis=1)
    after = numpy.abs(tiny - tiny[numpy.minimum(i + k, len(tiny) - 1)]).mean(axis=1)
    return before, after

def quiet_runs(quiet):
    """For each second, how long is the quiet its in"""
    out = numpy.zeros(len(quiet))
    i = 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j+=1
            out[i:j] = j - i
            i = j
        else:
            i += 1
    return out

def quiet_so_far(quiet):
    """For each second: how many quiet seconds have passed up to it"""
    out = numpy.zeros(len(quiet))
    count = 0
    for i, q in enumerate(quiet):
        count = count + 1 if q else 0
        out[i] = count
    return out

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

    # How far each second is from typical screen, how big jumps are
    typical = numpy.median(tiny, axis = 0)
    from_typical = numpy.abs(tiny-typical).mean(axis=1)
    rank = from_typical.argsort().argsort() / max(n -1, 1) # 0 = common, 1 = rare
    jumps = [x for k in (3, 10, 30) for x in jump_sizes(tiny, k)]
    relative = numpy.column_stack([from_typical, rank, from_typical - from_typical.mean(), *jumps])
    video_level = numpy.column_stack([
        numpy.full(n, from_typical.std()),
        numpy.full(n, (from_typical > 0.1).mean()),
    ])


    levels = (frames // 86).astype(numpy.int32)
    bucket = levels[..., 0] * 9 + levels[..., 1]*3 + levels[..., 2]
    colors = numpy.stack([numpy.bincount(b.ravel(), minlength = 27) for b in bucket]) / bucket[0].size

    movement = change.mean(axis=(1, 2))
    if n > 1:
        movement[0] = movement[1]
    still = []

    for limit in (0.001, 0.003, 0.01):
        quiet = movement < limit
        still += [
            numpy.log1p(quiet_runs(quiet)), #length of still seconds
            numpy.log1p(quiet_so_far(quiet)), #How long up until now
            numpy.log1p(quiet_so_far(quiet[::-1])[::-1]), #how long after this
            numpy.full(n, quiet.mean()), #Share of video that is still
        ]
    still = numpy.column_stack(still)


    return numpy.hstack([
        still,
        relative,
        rolling_mean(relative, 5),
        rolling_mean(relative, 15),
        video_level,
        colors,
        rolling_mean(colors, 5),
        numpy.tile(colors.mean(axis=0), (n, 1)),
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