# # # """Application settings. Env prefix OPH_, nested values use '__' (e.g. OPH_QUALITY__BLUR_LAPVAR_WARN=3)."""
# # # from __future__ import annotations

# # # import logging
# # # import secrets
# # # from functools import lru_cache
# # # from pathlib import Path
# # # from typing import Literal

# # # from pydantic import BaseModel, model_validator
# # # from pydantic_settings import BaseSettings, SettingsConfigDict

# # # log = logging.getLogger(__name__)


# # # class QualityThresholds(BaseModel):
# # #     """Heuristic image-quality thresholds.

# # #     UNVALIDATED defaults: there was no labelled image-quality data in the project bundle.
# # #     Only objectively unusable images (too small, no fundus region, almost black) are hard
# # #     failures; everything else is a warning. Calibrate on your own cameras with
# # #     scripts/quality_stats.py before relying on these.
# # #     """

# # #     min_side_px: int = 512                # shorter image side below this -> fail (model works at 512 internally)
# # #     work_size: int = 512                  # metrics are computed on a copy resized to this longest side
# # #     bg_threshold: int = 15                # same background threshold the model's crop step uses
# # #     min_fov_fraction_fail: float = 0.15   # fundus area / image area below this -> fail
# # #     fov_aspect_range: tuple[float, float] = (0.75, 1.33)  # fundus bbox w/h outside -> warn (cut off / not circular)
# # #     dark_mean_fail: float = 15.0          # mean luminance inside fundus below this -> fail
# # #     dark_mean_warn: float = 40.0
# # #     bright_mean_warn: float = 200.0
# # #     saturated_fraction_warn: float = 0.10  # share of fundus pixels with a channel >= 250
# # #     contrast_std_warn: float = 20.0       # std of green channel inside fundus
# # #     blur_lapvar_warn: float = 5.0         # variance of Laplacian (green, eroded mask, at work_size)
# # #     erosion_px: int = 10                  # keeps the fundus rim out of the sharpness estimate
# # #     red_green_ratio_warn: float = 1.0     # mean R / mean G below this -> warn (may not be a colour fundus photo)


# # # class Settings(BaseSettings):
# # #     model_config = SettingsConfigDict(env_file=".env", env_prefix="OPH_", env_nested_delimiter="__", extra="ignore")

# # #     env: Literal["development", "production", "test"] = "development"
# # #     database_url: str = "sqlite:///./data/app.db"
# # #     cors_origins: list[str] = []

# # #     # Auth
# # #     secret_key: str = ""
# # #     jwt_algorithm: str = "HS256"
# # #     access_token_minutes: int = 60
# # #     login_max_failures: int = 5
# # #     login_lockout_minutes: int = 15

# # #     # Image storage / upload limits
# # #     storage_dir: Path = Path("data/images")
# # #     max_upload_bytes: int = 25 * 1024 * 1024
# # #     max_image_pixels: int = 100_000_000

# # #     # Model
# # #     model_dir: Path = Path("models/convnext_tiny_v1")
# # #     model_device: str | None = None
# # #     require_model: bool = False
# # #     gradcam_cache_items: int = 64         # in-memory LRU of rendered attention maps (0 = no caching)

# # #     # Optional optic disc/cup measurement model (the app runs without it)
# # #     glaucoma_model_dir: Path = Path("models/glaucoma_unet_v1")
# # #     glaucoma_device: str | None = None
# # #     require_glaucoma_model: bool = False

# # #     # Policy
# # #     patient_can_see_ai_results: bool = False

# # #     quality: QualityThresholds = QualityThresholds()

# # #     @model_validator(mode="after")
# # #     def _check_secret(self) -> "Settings":
# # #         if self.env == "production":
# # #             if len(self.secret_key) < 32:
# # #                 raise ValueError("OPH_SECRET_KEY must be set (>= 32 chars) when OPH_ENV=production")
# # #         elif not self.secret_key:
# # #             self.secret_key = secrets.token_urlsafe(48)
# # #             log.warning("OPH_SECRET_KEY not set: using an ephemeral key; all tokens become invalid on restart.")
# # #         return self


# # # @lru_cache
# # # def get_settings() -> Settings:
# # #     return Settings()



# # """Application settings. Env prefix OPH_, nested values use '__' (e.g. OPH_QUALITY__BLUR_LAPVAR_WARN=3)."""
# # from __future__ import annotations

# # import logging
# # import secrets
# # from functools import lru_cache
# # from pathlib import Path
# # from typing import Literal

# # from pydantic import BaseModel, model_validator
# # from pydantic_settings import BaseSettings, SettingsConfigDict

# # log = logging.getLogger(__name__)


# # class QualityThresholds(BaseModel):
# #     """Heuristic image-quality thresholds.

# #     UNVALIDATED defaults: there was no labelled image-quality data in the project bundle.
# #     Only objectively unusable images (too small, no fundus region, almost black) are hard
# #     failures; everything else is a warning. Calibrate on your own cameras with
# #     scripts/quality_stats.py before relying on these.
# #     """

# #     min_side_px: int = 512                # shorter image side below this -> fail (model works at 512 internally)
# #     work_size: int = 512                  # metrics are computed on a copy resized to this longest side
# #     bg_threshold: int = 15                # same background threshold the model's crop step uses
# #     min_fov_fraction_fail: float = 0.15   # fundus area / image area below this -> fail
# #     fov_aspect_range: tuple[float, float] = (0.75, 1.33)  # fundus bbox w/h outside -> warn (cut off / not circular)
# #     dark_mean_fail: float = 15.0          # mean luminance inside fundus below this -> fail
# #     dark_mean_warn: float = 40.0
# #     bright_mean_warn: float = 200.0
# #     saturated_fraction_warn: float = 0.10  # share of fundus pixels with a channel >= 250
# #     contrast_std_warn: float = 20.0       # std of green channel inside fundus
# #     blur_lapvar_warn: float = 5.0         # variance of Laplacian (green, eroded mask, at work_size)
# #     erosion_px: int = 10                  # keeps the fundus rim out of the sharpness estimate
# #     red_green_ratio_warn: float = 1.0     # mean R / mean G below this -> warn (may not be a colour fundus photo)

# #     # "Is this a fundus photograph at all?" gate. Failing it is a HARD FAIL (code `not_fundus`): the model was trained on
# #     # fundus images only, so it returns confident but meaningless scores on faces, documents, X-rays, etc.
# #     # Heuristic (shape + colour), NOT a trained classifier: tune on your own cameras with scripts/quality_stats.py.
# #     fundus_gate: bool = True
# #     fov_bbox_fill_range: tuple[float, float] = (0.65, 0.92)  # lit area / its bounding box: a disc is pi/4 = 0.785; flat-clipped discs are higher
# #     corner_dark_min: float = 0.6          # share of the four image corners that must be dark background (fundus is a disc on black)
# #     min_red_green_ratio_fail: float = 1.15  # mean R / mean G inside the field: retina is red/orange dominant (typically 1.5-2.5)
# #     max_blue_red_ratio_fail: float = 0.6  # mean B / mean R: retina has little blue (typically 0.1-0.35)


# # class Settings(BaseSettings):
# #     model_config = SettingsConfigDict(env_file=".env", env_prefix="OPH_", env_nested_delimiter="__", extra="ignore")

# #     env: Literal["development", "production", "test"] = "development"
# #     database_url: str = "sqlite:///./data/app.db"
# #     cors_origins: list[str] = []

# #     # Auth
# #     secret_key: str = ""
# #     jwt_algorithm: str = "HS256"
# #     access_token_minutes: int = 60
# #     login_max_failures: int = 5
# #     login_lockout_minutes: int = 15

# #     # Image storage / upload limits
# #     storage_dir: Path = Path("data/images")
# #     max_upload_bytes: int = 25 * 1024 * 1024
# #     max_image_pixels: int = 100_000_000

# #     # Model
# #     model_dir: Path = Path("models/convnext_tiny_v1")
# #     model_device: str | None = None
# #     require_model: bool = False
# #     gradcam_cache_items: int = 64         # in-memory LRU of rendered attention maps (0 = no caching)

# #     # Optional optic disc/cup measurement model (the app runs without it)
# #     glaucoma_model_dir: Path = Path("models/glaucoma_unet_v1")
# #     glaucoma_device: str | None = None
# #     require_glaucoma_model: bool = False

# #     # Policy
# #     patient_can_see_ai_results: bool = False

# #     quality: QualityThresholds = QualityThresholds()

# #     @model_validator(mode="after")
# #     def _check_secret(self) -> "Settings":
# #         if self.env == "production":
# #             if len(self.secret_key) < 32:
# #                 raise ValueError("OPH_SECRET_KEY must be set (>= 32 chars) when OPH_ENV=production")
# #         elif not self.secret_key:
# #             self.secret_key = secrets.token_urlsafe(48)
# #             log.warning("OPH_SECRET_KEY not set: using an ephemeral key; all tokens become invalid on restart.")
# #         return self


# # @lru_cache
# # def get_settings() -> Settings:
# #     return Settings()



# """Application settings. Env prefix OPH_, nested values use '__' (e.g. OPH_QUALITY__BLUR_LAPVAR_WARN=3)."""
# from __future__ import annotations

# import logging
# import secrets
# from functools import lru_cache
# from pathlib import Path
# from typing import Literal

# from pydantic import BaseModel, model_validator
# from pydantic_settings import BaseSettings, SettingsConfigDict

# log = logging.getLogger(__name__)


# class QualityThresholds(BaseModel):
#     """Heuristic image-quality thresholds.

#     UNVALIDATED defaults: there was no labelled image-quality data in the project bundle.
#     Only objectively unusable images (too small, no fundus region, almost black) are hard
#     failures; everything else is a warning. Calibrate on your own cameras with
#     scripts/quality_stats.py before relying on these.
#     """

#     min_side_px: int = 512                # shorter image side below this -> fail (model works at 512 internally)
#     work_size: int = 512                  # metrics are computed on a copy resized to this longest side
#     bg_threshold: int = 15                # same background threshold the model's crop step uses
#     min_fov_fraction_fail: float = 0.15   # fundus area / image area below this -> fail
#     fov_aspect_range: tuple[float, float] = (0.75, 1.33)  # fundus bbox w/h outside -> warn (cut off / not circular)
#     dark_mean_fail: float = 15.0          # mean luminance inside fundus below this -> fail
#     dark_mean_warn: float = 40.0
#     bright_mean_warn: float = 200.0
#     saturated_fraction_warn: float = 0.10  # share of fundus pixels with a channel >= 250
#     contrast_std_warn: float = 20.0       # std of green channel inside fundus
#     blur_lapvar_warn: float = 5.0         # variance of Laplacian (green, eroded mask, at work_size)
#     erosion_px: int = 10                  # keeps the fundus rim out of the sharpness estimate
#     red_green_ratio_warn: float = 1.0     # mean R / mean G below this -> warn (may not be a colour fundus photo)

#     # "Is this a fundus photograph at all?" gate. Failing it is a HARD FAIL (code `not_fundus`): the model was trained on
#     # fundus images only, so it returns confident but meaningless scores on faces, documents, X-rays, etc.
#     # Heuristic (shape + colour), NOT a trained classifier: tune on your own cameras with scripts/quality_stats.py.
#     fundus_gate: bool = True
#     fov_bbox_fill_range: tuple[float, float] = (0.65, 0.92)  # lit area / its bounding box: a disc is pi/4 = 0.785; flat-clipped discs are higher
#     corner_dark_min: float = 0.6          # share of the four image corners that must be dark background (fundus is a disc on black)
#     min_red_green_ratio_fail: float = 1.15  # mean R / mean G inside the field: retina is red/orange dominant (typically 1.5-2.5)
#     max_blue_red_ratio_fail: float = 0.6  # mean B / mean R: retina has little blue (typically 0.1-0.35)

#     # Left/right label check (warning only). Right eye = optic disc on the right of the picture, left eye = disc on the left.
#     laterality_check: bool = True
#     laterality_min_offset: float = 0.20   # disc closer than this (fraction of field radius) to the centre -> side unknown
#     laterality_min_disc_contrast: float = 20.0  # smoothed green-channel peak must exceed the field median by this much (0-255 scale)
#     laterality_min_confidence: float = 0.5  # only warn about a mismatch when the estimate is at least this confident


# class Settings(BaseSettings):
#     model_config = SettingsConfigDict(env_file=".env", env_prefix="OPH_", env_nested_delimiter="__", extra="ignore")

#     env: Literal["development", "production", "test"] = "development"
#     database_url: str = "sqlite:///./data/app.db"
#     cors_origins: list[str] = []

#     # Auth
#     secret_key: str = ""
#     jwt_algorithm: str = "HS256"
#     access_token_minutes: int = 60
#     login_max_failures: int = 5
#     login_lockout_minutes: int = 15

#     # Image storage / upload limits
#     storage_dir: Path = Path("data/images")
#     max_upload_bytes: int = 25 * 1024 * 1024
#     max_image_pixels: int = 100_000_000

#     # Model
#     model_dir: Path = Path("models/convnext_tiny_v1")
#     model_device: str | None = None
#     require_model: bool = False
#     gradcam_cache_items: int = 64         # in-memory LRU of rendered attention maps (0 = no caching)

#     # Optional optic disc/cup measurement model (the app runs without it)
#     glaucoma_model_dir: Path = Path("models/glaucoma_unet_v1")
#     glaucoma_device: str | None = None
#     require_glaucoma_model: bool = False

#     # Policy
#     patient_can_see_ai_results: bool = False

#     quality: QualityThresholds = QualityThresholds()

#     @model_validator(mode="after")
#     def _check_secret(self) -> "Settings":
#         if self.env == "production":
#             if len(self.secret_key) < 32:
#                 raise ValueError("OPH_SECRET_KEY must be set (>= 32 chars) when OPH_ENV=production")
#         elif not self.secret_key:
#             self.secret_key = secrets.token_urlsafe(48)
#             log.warning("OPH_SECRET_KEY not set: using an ephemeral key; all tokens become invalid on restart.")
#         return self


# @lru_cache
# def get_settings() -> Settings:
#     return Settings()





"""Application settings. Env prefix OPH_, nested values use '__' (e.g. OPH_QUALITY__BLUR_LAPVAR_WARN=3)."""
from __future__ import annotations

import logging
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger(__name__)


class QualityThresholds(BaseModel):
    """Heuristic image-quality thresholds.

    UNVALIDATED defaults: there was no labelled image-quality data in the project bundle.
    Only objectively unusable images (too small, no fundus region, almost black) are hard
    failures; everything else is a warning. Calibrate on your own cameras with
    scripts/quality_stats.py before relying on these.
    """

    min_side_px: int = 512                # shorter image side below this -> fail (model works at 512 internally)
    work_size: int = 512                  # metrics are computed on a copy resized to this longest side
    bg_threshold: int = 15                # same background threshold the model's crop step uses
    min_fov_fraction_fail: float = 0.15   # fundus area / image area below this -> fail
    fov_aspect_range: tuple[float, float] = (0.75, 1.33)  # fundus bbox w/h outside -> warn (cut off / not circular)
    dark_mean_fail: float = 15.0          # mean luminance inside fundus below this -> fail
    dark_mean_warn: float = 40.0
    bright_mean_warn: float = 200.0
    saturated_fraction_warn: float = 0.10  # share of fundus pixels with a channel >= 250
    contrast_std_warn: float = 20.0       # std of green channel inside fundus
    blur_lapvar_warn: float = 5.0         # variance of Laplacian (green, eroded mask, at work_size)
    erosion_px: int = 10                  # keeps the fundus rim out of the sharpness estimate
    red_green_ratio_warn: float = 1.0     # mean R / mean G below this -> warn (may not be a colour fundus photo)

    # "Is this a fundus photograph at all?" gate. Failing it is a HARD FAIL (code `not_fundus`): the model was trained on
    # fundus images only, so it returns confident but meaningless scores on faces, documents, X-rays, etc.
    # Heuristic (shape + colour), NOT a trained classifier: tune on your own cameras with scripts/quality_stats.py.
    fundus_gate: bool = True
    fov_bbox_fill_range: tuple[float, float] = (0.65, 0.97)  # lit area / its bounding box: a disc is pi/4 = 0.785; fundus fields clipped flat at top/bottom reach ~0.92
    corner_dark_min: float = 0.6          # share of the four image corners that must be dark background (fundus is a disc on black)
    # The SHAPE test above (bright disc on a black frame) is what tells a fundus photo from a chart/poster/screenshot. The colour test is only a
    # safety net for blue/grey/green pictures, so it is deliberately loose: pale or grey-brown retinas (R/G ~1.1-1.25, B/R ~0.7) must NOT be rejected.
    min_red_green_ratio_fail: float = 1.0   # mean R / mean G inside the field: retina is red-dominant (pale ~1.1-1.25, orange ~1.9; grey/blue/green pictures <= 1.0)
    max_blue_red_ratio_fail: float = 0.95  # mean B / mean R: retina has little blue (orange ~0.15, pale grey-brown ~0.7; a grey-scale picture is 1.0)
    reject_non_fundus: bool = True        # uploads that are NOT a fundus photograph are refused (HTTP 422) before anything is stored; poor-quality fundus photos are still kept and flagged for retake

    # Left/right label check (warning only). Right eye = optic disc on the right of the picture, left eye = disc on the left.
    laterality_check: bool = True
    laterality_disc_blur: float = 0.05    # smoothing (x field radius) used to find the optic disc; a disc is ~0.15 of the radius, so much more than ~0.1 blurs it away
    laterality_min_offset: float = 0.20   # disc closer than this (fraction of field radius) to the centre -> side unknown
    laterality_min_disc_contrast: float = 20.0  # smoothed green-channel peak must exceed the field median by this much (0-255 scale)
    laterality_min_confidence: float = 0.5  # only warn about a mismatch when the estimate is at least this confident


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="OPH_", env_nested_delimiter="__", extra="ignore")

    env: Literal["development", "production", "test"] = "development"
    database_url: str = "sqlite:///./data/app.db"
    cors_origins: list[str] = []

    # Auth
    secret_key: str = ""
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 60
    login_max_failures: int = 5
    login_lockout_minutes: int = 15

    # Image storage / upload limits
    storage_dir: Path = Path("data/images")
    max_upload_bytes: int = 25 * 1024 * 1024
    max_image_pixels: int = 100_000_000

    # Model
    model_dir: Path = Path("models/convnext_tiny_v1")
    model_device: str | None = None
    require_model: bool = False
    gradcam_cache_items: int = 64         # in-memory LRU of rendered attention maps (0 = no caching)

    # Optional optic disc/cup measurement model (the app runs without it)
    glaucoma_model_dir: Path = Path("models/glaucoma_unet_v1")
    glaucoma_device: str | None = None
    require_glaucoma_model: bool = False

    # Policy
    patient_can_see_ai_results: bool = False

    quality: QualityThresholds = QualityThresholds()

    @model_validator(mode="after")
    def _check_secret(self) -> "Settings":
        if self.env == "production":
            if len(self.secret_key) < 32:
                raise ValueError("OPH_SECRET_KEY must be set (>= 32 chars) when OPH_ENV=production")
        elif not self.secret_key:
            self.secret_key = secrets.token_urlsafe(48)
            log.warning("OPH_SECRET_KEY not set: using an ephemeral key; all tokens become invalid on restart.")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
