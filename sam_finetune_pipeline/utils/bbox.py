# handle all bbox related functions

def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)

def intersect(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x1 >= x2 or y1 >= y2:
        return None
    return [x1, y1, x2, y2]

def union_area(rects):
    """
    rects: list of [x1, y1, x2, y2]
    """
    events = []
    for x1, y1, x2, y2 in rects:
        events.append((x1, 1, y1, y2))   # entering
        events.append((x2, -1, y1, y2))  # leaving

    events.sort()
    active = []
    prev_x = None
    total_area = 0

    def y_coverage(intervals):
        intervals.sort()
        covered = 0
        cur_start, cur_end = None, None
        for y1, y2 in intervals:
            if cur_start is None:
                cur_start, cur_end = y1, y2
            elif y1 > cur_end:
                covered += cur_end - cur_start
                cur_start, cur_end = y1, y2
            else:
                cur_end = max(cur_end, y2)
        if cur_start is not None:
            covered += cur_end - cur_start
        return covered

    for x, typ, y1, y2 in events:
        if prev_x is not None:
            dx = x - prev_x
            if dx > 0 and active:
                total_area += dx * y_coverage(active)

        if typ == 1:
            active.append((y1, y2))
        else:
            active.remove((y1, y2))

        prev_x = x

    return total_area

def compute_overlap(box, boxes):
    """
    Returns: ratio of box area overlapped by boxes (no double counting)
    """
    clipped = []
    for b in boxes:
        inter = intersect(box, b)
        if inter is not None:
            clipped.append(inter)

    if not clipped:
        return 0.0

    overlapped_area = union_area(clipped)
    return overlapped_area / area(box)

def compute_overlap(box, boxes):
    """
    Returns: ratio of box area overlapped by boxes (no double counting)
    """
    clipped = []
    for b in boxes:
        inter = intersect(box, b)
        if inter is not None:
            clipped.append(inter)

    if not clipped:
        return 0.0

    overlapped_area = union_area(clipped)
    return overlapped_area / area(box)

def sort_bboxes_by_area(bboxes):
    # sort bboxes by area ascending
    bboxes_sorted = sorted(bboxes, key=lambda x: (x[2] - x[0]) * (x[3] - x[1]))
    return bboxes_sorted

def filter_bboxes_by_overlap(bboxes, overlap_threshold=0.5, verbose=False):
    # filter bbox by overlap even with different labels, start from the smallest bbox, 
    # each bbox only compare with the previous bboxes (only compare with smaller area bboxes), if iou > iou_threshold, remove the bbox
    # return the files to keep
    if len(bboxes) == 0:
        return bboxes
    bboxes_filtered = [bboxes[0]]
    for i in range(1, len(bboxes)):
        overlap = compute_overlap(bboxes[i], bboxes_filtered)
        if overlap < overlap_threshold:
            bboxes_filtered.append(bboxes[i])
        elif verbose:
            print(f"remove the bbox {bboxes[i]} with overlap {overlap}")
    if verbose:
        print(f"filtered bboxes: {bboxes_filtered}")
    return bboxes_filtered
