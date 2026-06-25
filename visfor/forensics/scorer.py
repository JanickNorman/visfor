from visfor.schemas.forensics import (
    CopyMoveResult,
    ELAResult,
    EXIFResult,
    ForensicsLayerResult,
    NoiseResult,
)

# Weights within Layer 1
ELA_WEIGHT = 0.40
NOISE_WEIGHT = 0.30
COPY_MOVE_WEIGHT = 0.15
EXIF_WEIGHT = 0.15


class ForensicsScorer:
    def score(
        self,
        ela: ELAResult,
        noise: NoiseResult,
        copy_move: CopyMoveResult,
        exif: EXIFResult,
    ) -> ForensicsLayerResult:
        weighted = (
            ela.score * ELA_WEIGHT
            + noise.score * NOISE_WEIGHT
            + copy_move.score * COPY_MOVE_WEIGHT
            + exif.score * EXIF_WEIGHT
        )
        layer_score = round(min(100.0, weighted), 2)

        return ForensicsLayerResult(
            score=layer_score,
            ela=ela,
            sensor_noise=noise,
            copy_move=copy_move,
            exif=exif,
        )
