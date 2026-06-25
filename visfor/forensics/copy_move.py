import numpy as np
from PIL import Image

from visfor.schemas.forensics import CopyMoveResult, MatchedRegion
from visfor.utils.logging import get_logger

logger = get_logger(__name__)

LOWE_RATIO = 0.75
RANSAC_THRESHOLD = 5.0
MIN_MATCH_COUNT = 10
BLOCK_SIZE = 16


class CopyMoveDetector:
    def detect(self, image: Image.Image) -> CopyMoveResult:
        try:
            return self._detect_keypoint(image)
        except Exception as exc:
            logger.warning("SIFT copy-move failed, using DCT fallback", error=str(exc))
            return self._detect_dct(image)

    def _detect_keypoint(self, image: Image.Image) -> CopyMoveResult:
        import cv2

        gray = np.array(image.convert("L"))

        sift = cv2.SIFT_create(nfeatures=2000)
        kp, des = sift.detectAndCompute(gray, None)

        if des is None or len(kp) < MIN_MATCH_COUNT:
            return CopyMoveResult(clone_probability=0.0, matched_region_pairs=0, score=0.0)

        index_params = {"algorithm": 1, "trees": 5}
        search_params = {"checks": 50}
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(des, des, k=3)

        # Filter: good matches that aren't self-matches
        good = []
        for match_group in matches:
            for m in match_group:
                if m.queryIdx == m.trainIdx:
                    continue
                # Check distance to next match
                others = [x for x in match_group if x.trainIdx != m.queryIdx]
                if others and m.distance < LOWE_RATIO * others[0].distance:
                    good.append(m)

        if len(good) < MIN_MATCH_COUNT:
            return CopyMoveResult(clone_probability=0.0, matched_region_pairs=0, score=0.0)

        src_pts = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, RANSAC_THRESHOLD)
        if mask is None:
            return CopyMoveResult(clone_probability=0.0, matched_region_pairs=0, score=0.0)

        inliers = int(mask.sum())
        inlier_ratio = inliers / len(good)

        clone_probability = min(1.0, inlier_ratio * 2.0) if inlier_ratio > 0.3 else 0.0

        matched_regions: list[MatchedRegion] = []
        if clone_probability > 0.3:
            inlier_src = src_pts[mask.ravel() == 1]
            inlier_dst = dst_pts[mask.ravel() == 1]
            if len(inlier_src) > 0:
                sx1, sy1 = inlier_src[:, 0, 0].min(), inlier_src[:, 0, 1].min()
                sx2, sy2 = inlier_src[:, 0, 0].max(), inlier_src[:, 0, 1].max()
                dx1, dy1 = inlier_dst[:, 0, 0].min(), inlier_dst[:, 0, 1].min()
                dx2, dy2 = inlier_dst[:, 0, 0].max(), inlier_dst[:, 0, 1].max()
                matched_regions.append(MatchedRegion(
                    source_box=[int(sx1), int(sy1), int(sx2), int(sy2)],
                    target_box=[int(dx1), int(dy1), int(dx2), int(dy2)],
                ))

        return CopyMoveResult(
            clone_probability=round(clone_probability, 4),
            matched_region_pairs=len(matched_regions),
            matched_regions=matched_regions,
            score=round(clone_probability * 100.0, 2),
        )

    def _detect_dct(self, image: Image.Image) -> CopyMoveResult:
        import cv2

        gray = np.array(image.convert("L"), dtype=np.float32)
        h, w = gray.shape
        blocks: list[tuple[np.ndarray, tuple[int, int]]] = []

        for r in range(0, h - BLOCK_SIZE + 1, BLOCK_SIZE):
            for c in range(0, w - BLOCK_SIZE + 1, BLOCK_SIZE):
                block = gray[r:r + BLOCK_SIZE, c:c + BLOCK_SIZE]
                dct_block = cv2.dct(block)
                # Use top-left 4x4 DCT coefficients as feature
                feat = dct_block[:4, :4].flatten()
                blocks.append((feat, (r, c)))

        if len(blocks) < 2:
            return CopyMoveResult(clone_probability=0.0, matched_region_pairs=0, score=0.0)

        # Sort blocks by feature vector lexicographically
        blocks.sort(key=lambda x: x[0].tolist())

        duplicates = 0
        for i in range(len(blocks) - 1):
            diff = np.linalg.norm(blocks[i][0] - blocks[i + 1][0])
            r1, c1 = blocks[i][1]
            r2, c2 = blocks[i + 1][1]
            distance = ((r1 - r2) ** 2 + (c1 - c2) ** 2) ** 0.5
            if diff < 5.0 and distance > BLOCK_SIZE * 2:
                duplicates += 1

        total_blocks = len(blocks)
        clone_probability = min(1.0, duplicates / max(total_blocks * 0.02, 1))

        return CopyMoveResult(
            clone_probability=round(clone_probability, 4),
            matched_region_pairs=duplicates,
            score=round(clone_probability * 100.0, 2),
        )
