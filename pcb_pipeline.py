
# ============================================================
# PCB VISION LAB
# Core Digital Image Processing Pipeline
# ============================================================

import cv2
import numpy as np

from skimage.feature import hog, local_binary_pattern


# ============================================================
# 1. PIPELINE CONFIGURATION
# ============================================================

PATCH_SIZE = 64
MIN_AREA = 30

BEST = {
    "min_thr": 10,
    "use_otsu": False,
    "k_open": 3,
    "k_close": 9
}

FEATURE_GROUPS = {
    "hog_test": slice(0, 324),
    "hog_diff": slice(324, 648),
    "lbp": slice(648, 658),
    "shape": slice(658, 665),
    "change": slice(665, 674)
}


# ============================================================
# 2. IMAGE PREPROCESSING
# ============================================================

def preprocess_pcb(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    denoised = cv2.medianBlur(gray, 3)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    return gray, denoised, enhanced


# ============================================================
# 3. IMAGE REGISTRATION
# ============================================================

def register_to_template(template, test):

    tpl = preprocess_pcb(template)[2]
    tst = preprocess_pcb(test)[2]

    orb = cv2.ORB_create(nfeatures=5000)

    kp1, des1 = orb.detectAndCompute(tpl, None)
    kp2, des2 = orb.detectAndCompute(tst, None)

    if des1 is None or des2 is None:
        raise ValueError("ORB found no descriptors")

    pairs = cv2.BFMatcher(
        cv2.NORM_HAMMING
    ).knnMatch(des2, des1, k=2)

    good = [
        p[0] for p in pairs
        if len(p) == 2 and
        p[0].distance < 0.75 * p[1].distance
    ]

    if len(good) < 10:
        raise ValueError("Not enough good matches")

    src = np.float32([
        kp2[m.queryIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    dst = np.float32([
        kp1[m.trainIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(
        src, dst, cv2.RANSAC, 5.0
    )

    if H is None:
        raise ValueError("Homography estimation failed")

    size = (template.shape[1], template.shape[0])

    aligned = cv2.warpPerspective(
        test, H, size
    )

    valid = cv2.warpPerspective(
        np.full(test.shape[:2], 255, np.uint8),
        H,
        size,
        flags=cv2.INTER_NEAREST
    )

    valid = cv2.erode(
        valid,
        np.ones((7, 7), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return aligned, valid


# ============================================================
# 4. DIFFERENCE IMAGE & DEFECT SEGMENTATION
# ============================================================

def calculate_difference(template, aligned, valid):

    ref = cv2.GaussianBlur(
        cv2.cvtColor(template, cv2.COLOR_BGR2GRAY),
        (3, 3), 0
    )

    tst = cv2.GaussianBlur(
        cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY),
        (3, 3), 0
    )

    diff = cv2.absdiff(ref, tst)
    diff[valid == 0] = 0

    otsu = cv2.threshold(
        diff[valid > 0],
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[0]

    return diff, otsu


def make_mask(
    diff,
    otsu,
    min_thr=25,
    use_otsu=True,
    k_open=3,
    k_close=9
):

    thr = max(otsu, min_thr) if use_otsu else min_thr

    _, mask = cv2.threshold(
        diff,
        thr,
        255,
        cv2.THRESH_BINARY
    )

    if k_open > 1:

        kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (k_open, k_open)
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel_open
        )

    if k_close > 1:

        kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (k_close, k_close)
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel_close
        )

    return mask




def segment_defects(
    template,
    aligned,
    valid,
    method="baseline",
    min_thr=10,
    use_otsu=False,
    k_open=3,
    k_close=9,
    gamma=0.7,
    high_threshold=12,
    low_threshold=3,
    search_radius=10
):
    """
    Segment PCB defects using either the original baseline
    or spatially constrained morphological reconstruction.
    """

    diff, otsu = calculate_difference(template, aligned, valid)

    if method == "baseline":

        mask = make_mask(
            diff,
            otsu,
            min_thr=min_thr,
            use_otsu=use_otsu,
            k_open=k_open,
            k_close=k_close
        )

    elif method == "reconstruction":

        mask = reconstruct_defect_mask(
            diff,
            valid,
            gamma=gamma,
            high_threshold=high_threshold,
            low_threshold=low_threshold,
            search_radius=search_radius,
            k_open=k_open,
            k_close=k_close
        )

    else:
        raise ValueError(
            "method must be 'baseline' or 'reconstruction'"
        )

    return diff, otsu, mask


def localize_defects(mask):

    n, _, stats, centroids = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    detections = []

    for i in range(1, n):

        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])

        if area >= MIN_AREA:

            detections.append({
                "box": (x, y, w, h),
                "area": area,
                "centroid": tuple(centroids[i])
            })

    return detections


# ============================================================
# 6. STANDARDIZED PATCH EXTRACTION
# ============================================================

def crop_square(img, box, pad_value=0, scale=1.6, min_side=64):

    x, y, w, h = box[:4]

    side = int(max(
        min_side,
        scale * max(w, h)
    ))

    x1 = x + w // 2 - side // 2
    y1 = y + h // 2 - side // 2

    pad = side

    padded = cv2.copyMakeBorder(
        img,
        pad, pad, pad, pad,
        cv2.BORDER_CONSTANT,
        value=pad_value
    )

    crop = padded[
        y1 + pad:y1 + pad + side,
        x1 + pad:x1 + pad + side
    ]

    return cv2.resize(
        crop,
        (PATCH_SIZE, PATCH_SIZE),
        interpolation=cv2.INTER_AREA
    )


# ============================================================
# 7. FEATURE EXTRACTION (674 FEATURES)
# ============================================================

def extract_features(test, ref, mask, width, height):

    signed = test.astype(np.float32) - ref.astype(np.float32)

    m = (mask > 127).astype(np.uint8)

    if m.sum() == 0:
        m[PATCH_SIZE // 2, PATCH_SIZE // 2] = 1

    inside = m > 0

    ring = (
        cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0
    ) & ~inside

    if not ring.any():
        ring = ~inside

    # HOG descriptors
    hog_args = dict(
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    hog_test = hog(test, **hog_args)

    hog_diff = hog(
        cv2.absdiff(test, ref),
        **hog_args
    )

    # Local Binary Pattern
    lbp = local_binary_pattern(
        test,
        P=8,
        R=1,
        method="uniform"
    )

    lbp_hist = np.histogram(
        lbp,
        bins=10,
        range=(0, 10),
        density=True
    )[0]

    # Shape descriptors
    contours, _ = cv2.findContours(
        m,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    c = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    hull = cv2.contourArea(cv2.convexHull(c))

    shape = [
        np.log1p(width),
        np.log1p(height),
        width / max(height, 1),
        m.mean(),
        area / max(hull, 1),
        4 * np.pi * area / max(perimeter**2, 1),
        len(contours)
    ]

    # Change descriptors
    change = [
        signed[inside].mean() / 255,
        (signed[inside] > 25).mean(),
        (signed[inside] < -25).mean(),
        ref[inside].mean() / 255,
        test[inside].mean() / 255,
        ref[ring].mean() / 255,
        test[ring].mean() / 255,
        ref[ring].std() / 255,
        test[ring].std() / 255
    ]

    features = np.concatenate([
        hog_test,
        hog_diff,
        lbp_hist,
        shape,
        change
    ]).astype(np.float32)

    return features


# ============================================================
# 8. COMPLETE PCB INSPECTION
# ============================================================



def inspect_board_p(
    template,
    test,
    model,
    scaler=None,
    segmentation_method="baseline",
    **params
):
    """
    Complete PCB inspection pipeline.

    Supports:
        - baseline segmentation
        - spatially constrained reconstruction

    Classification and feature extraction remain unchanged.
    """

    aligned, valid = register_to_template(template, test)

    # Preserve the original baseline configuration
    config = BEST.copy()
    config.update(params)

    diff, otsu, mask = segment_defects(
        template,
        aligned,
        valid,
        method=segmentation_method,
        **config
    )

    components = localize_defects(mask)

    tpl_g = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    tst_g = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)

    detections = []

    for component in components:

        x, y, w, h = component["box"]

        test_patch = crop_square(tst_g, (x, y, w, h))
        ref_patch = crop_square(tpl_g, (x, y, w, h))
        mask_patch = crop_square(mask, (x, y, w, h))

        features = extract_features(
            test_patch,
            ref_patch,
            mask_patch,
            w,
            h
        ).reshape(1, -1)

        if features.shape[1] != 674:
            raise ValueError(
                f"Expected 674 features, got {features.shape[1]}"
            )

        model_features = (
            scaler.transform(features)
            if scaler is not None
            else features
        )

        prediction = model.predict(model_features)[0]
        probabilities = model.predict_proba(model_features)[0]
        confidence = float(probabilities.max())

        detections.append({
            "box": (x, y, x + w, y + h),
            "label": prediction,
            "conf": confidence,
            "area": component["area"],
            "centroid": component["centroid"]
        })

    return {
        "aligned": aligned,
        "valid": valid,
        "diff": diff,
        "otsu": otsu,
        "mask": mask,
        "detections": detections,
        "segmentation_method": segmentation_method
    }


def draw_detections(img, detections, gt=None):

    output = img.copy()

    # Ground-truth boxes: green
    if gt is not None:

        for g in gt.itertuples(index=False):

            cv2.rectangle(
                output,
                (int(g.xmin), int(g.ymin)),
                (int(g.xmax), int(g.ymax)),
                (0, 255, 0),
                3
            )

    # Predicted detections: red
    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        cv2.rectangle(
            output,
            (x1 - 6, y1 - 6),
            (x2 + 6, y2 + 6),
            (0, 0, 255),
            3
        )

        label = (
            f'{detection["label"]} '
            f'{detection["conf"]:.2f}'
        )

        cv2.putText(
            output,
            label,
            (x1, max(30, y1 - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    return output


# ============================================================
# SPATIALLY CONSTRAINED MORPHOLOGICAL RECONSTRUCTION
# ============================================================

def reconstruct_defect_mask(
    diff,
    valid,
    gamma=0.7,
    high_threshold=12,
    low_threshold=3,
    search_radius=10,
    k_open=3,
    k_close=9
):
    """
    Reconstruct sparse defect regions using spatially constrained
    hysteresis thresholding.

    Strong pixels act as seeds. Weak pixels are retained only when
    connected to a seed inside its spatial search neighborhood.
    """

    # 1. Gamma correction
    normalized = diff.astype(np.float32) / 255.0
    gamma_image = np.power(normalized, gamma) * 255.0
    gamma_image = np.clip(gamma_image, 0, 255).astype(np.uint8)

    gamma_image[valid == 0] = 0

    # 2. Strong and weak threshold masks
    strong = (
        (gamma_image >= high_threshold) & (valid > 0)
    ).astype(np.uint8)

    weak = (
        (gamma_image >= low_threshold) & (valid > 0)
    ).astype(np.uint8)

    # 3. Spatial search region around strong pixels
    radius = int(search_radius)

    kernel_search = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1)
    )

    search_region = cv2.dilate(strong, kernel_search)

    candidate = weak & search_region

    # 4. Connected-component reconstruction
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        candidate,
        connectivity=8
    )

    seed_labels = np.unique(labels[strong > 0])
    seed_labels = seed_labels[seed_labels != 0]

    reconstructed = (
        np.isin(labels, seed_labels).astype(np.uint8) * 255
    )

    # 5. Morphological refinement
    if k_open > 1:
        kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (k_open, k_open)
        )

        reconstructed = cv2.morphologyEx(
            reconstructed,
            cv2.MORPH_OPEN,
            kernel_open
        )

    if k_close > 1:
        kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (k_close, k_close)
        )

        reconstructed = cv2.morphologyEx(
            reconstructed,
            cv2.MORPH_CLOSE,
            kernel_close
        )

    # 6. Enforce valid PCB region
    reconstructed[valid == 0] = 0

    return reconstructed





def registration_diagnostics(template, test):

    tpl = preprocess_pcb(template)[2]
    tst = preprocess_pcb(test)[2]

    orb = cv2.ORB_create(nfeatures=5000)

    kp1, des1 = orb.detectAndCompute(tpl, None)
    kp2, des2 = orb.detectAndCompute(tst, None)

    if des1 is None or des2 is None:
        raise ValueError("ORB found no descriptors")

    pairs = cv2.BFMatcher(
        cv2.NORM_HAMMING
    ).knnMatch(des2, des1, k=2)

    good = [
        p[0] for p in pairs
        if len(p) == 2 and
        p[0].distance < 0.75 * p[1].distance
    ]

    if len(good) < 10:
        raise ValueError("Not enough good matches")

    src = np.float32([
        kp2[m.queryIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    dst = np.float32([
        kp1[m.trainIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(
        src, dst, cv2.RANSAC, 5.0
    )

    if H is None or inlier_mask is None:
        raise ValueError("Homography estimation failed")

    inliers = inlier_mask.ravel().astype(bool)

    return {
        "template_keypoints": len(kp1),
        "test_keypoints": len(kp2),
        "good_matches": len(good),
        "inliers": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()),
        "homography": H,
        "good_matches_data": good,
        "inlier_mask": inliers,
        "template_keypoints_data": kp1,
        "test_keypoints_data": kp2
    }

