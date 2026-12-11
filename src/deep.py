"""Cellpose segmentation (default settings), returning an int32 label array.

Two ways to run the same model (Cellpose-SAM):
  segment()        locally with PyTorch. Fine on a GPU or a fast CPU; on a laptop
                   CPU with limited RAM it can take many minutes per image.
  segment_cloud()  on the official Hugging Face Space `mouseland/cellpose`, which
                   runs it on a shared GPU (ZeroGPU). ~15 s per image including
                   upload. The image LEAVES this computer.
"""
import os
import tempfile

import numpy as np

from .io import normalise

SPACE = "mouseland/cellpose"
_model = None


class CloudError(RuntimeError):
    """Cellpose cloud call failed (quota, Space asleep or changed, network)."""


def segment_cloud(img: np.ndarray, token: str | None = None) -> np.ndarray:
    """img: 2-D raw-count image. Returns an int32 label array of the same shape.

    Why we send an 8-bit image: the Space casts whatever it receives to uint8
    WITHOUT rescaling (app.py, image_resize: `img.astype(np.uint8)`). A 16-bit
    pixel of 700 would become 700 % 256 = 188, scrambling nuclei and background.
    So we do the percentile stretch here and send 0..255, which loses little:
    Cellpose rescales intensities internally anyway.

    token: a Hugging Face access token. Anonymous users get almost no GPU quota;
    a free account's token is needed for regular use. Defaults to $HF_TOKEN."""
    import tifffile
    from gradio_client import Client, handle_file
    from gradio_client.exceptions import AppError

    token = token or os.environ.get("HF_TOKEN") or None
    img8 = (normalise(img) * 255).round().astype(np.uint8)
    with tempfile.TemporaryDirectory() as tmp:  # input and downloaded results are deleted afterwards
        src = os.path.join(tmp, "image.tif")
        tifffile.imwrite(src, img8)
        try:
            client = Client(SPACE, token=token, verbose=False, download_files=tmp,
                            analytics_enabled=False)
            out = client.predict([handle_file(src)], 1000, 250, 0.4, 0.0,
                                 api_name="/cellpose_segment")
        except AppError as e:
            msg = str(e)
            if "quota" in msg.lower():
                hint = ("set HF_TOKEN to a Hugging Face access token for more GPU time"
                        if not token else "your Hugging Face GPU quota is used up; it refills over time")
                raise CloudError(f"Hugging Face ZeroGPU quota exceeded: {hint}") from e
            raise CloudError(f"Cellpose Space error: {msg}") from e
        except Exception as e:  # network, Space sleeping, API changed
            raise CloudError(f"could not reach the Cellpose Space ({type(e).__name__}: {e})") from e
        mask_file = out[2]["value"] if isinstance(out[2], dict) else out[2]  # Space returns an "update" dict
        masks = tifffile.imread(mask_file).astype(np.int32)
    if masks.shape != img.shape:
        raise CloudError(f"Space returned masks of shape {masks.shape} for an image of shape {img.shape}")
    from skimage.segmentation import relabel_sequential
    return relabel_sequential(masks)[0]  # ids 1..N, since we count objects as labels.max()


def get_model(gpu: bool = False):
    """Load the default Cellpose model once (weights are downloaded on first use)."""
    global _model
    if _model is None:
        from cellpose import models
        _model = models.CellposeModel(gpu=gpu)
    return _model


def segment(img: np.ndarray, gpu: bool = False) -> np.ndarray:
    """img: 2-D raw-count float image. Cellpose does its own intensity
    normalisation internally (1st-99th percentile), so we pass raw counts
    rather than our background-subtracted image. Default settings, no tuning."""
    masks, _flows, _styles = get_model(gpu).eval(img, batch_size=1)
    return masks.astype(np.int32)
