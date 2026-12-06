#!/usr/bin/env python3
"""
SAM2 Mobile Server - Receives video streams and bounding boxes from mobile clients
and returns segmentation results (bounding boxes and object IDs).

Usage:
    python tools/sam_mobile_server.py \
        --config sam2/configs/sam2.1/sam2.1_hiera_s.yaml \
        --checkpoint checkpoints/sam2.1_hiera_small.pt \
        --port 8080
"""

import argparse
import base64
import contextlib
import gzip
import io
import json
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS

from sam2.build_sam import build_sam2_camera_predictor
from sam2.utils.amg import batched_mask_to_box

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for mobile clients

# Global predictor instance
predictor = None
predictor_lock = threading.Lock()
session_states: Dict[str, Dict] = {}  # Store session states for tracking across frames
args = None  # Global args for access in route handlers

# Note: Currently using a single global predictor instance.
# Each session initialization resets the predictor state via load_first_frame().
# This means only one active session is supported at a time.
# For multiple concurrent sessions, we would need separate predictor instances per session.
#
# current_session_id is the session whose state the predictor currently holds.
# It is read and written only while holding predictor_lock. /track requests for
# any other session are rejected with 409 instead of running on the wrong state.
current_session_id: Optional[str] = None

# Number of requests currently waiting to acquire predictor_lock (for logging).
_lock_waiters = 0
_lock_waiters_guard = threading.Lock()

# Inference precision, decided once at startup (see configure_precision).
use_bf16_autocast = False


def configure_precision(args) -> None:
    """Decide whether to run inference under bf16 autocast and log the choice."""
    global use_bf16_autocast
    if args.no_autocast:
        use_bf16_autocast = False
        reason = "disabled by --no-autocast"
    elif not args.device.startswith("cuda") or not torch.cuda.is_available():
        use_bf16_autocast = False
        reason = "CUDA not available"
    elif not torch.cuda.is_bf16_supported():
        use_bf16_autocast = False
        reason = f"GPU ({torch.cuda.get_device_name()}) does not support bf16"
    else:
        use_bf16_autocast = True
        reason = f"GPU: {torch.cuda.get_device_name()}"
    precision = "bf16 (torch.autocast)" if use_bf16_autocast else "fp32"
    logger.info(f"Inference precision: {precision} ({reason})")


def inference_context():
    """Autocast context for one predictor call.

    Autocast state is thread-local, so it must be entered inside each request thread.
    """
    if use_bf16_autocast:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def cuda_sync() -> None:
    """Wait for queued GPU work so timings measure the real inference time."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_memory_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0


@contextlib.contextmanager
def acquire_predictor_lock():
    """Acquire predictor_lock; yields (wait_ms, waiters_ahead) for logging.

    waiters_ahead is the number of other requests already waiting when this one arrived.
    """
    global _lock_waiters
    with _lock_waiters_guard:
        waiters_ahead = _lock_waiters
        _lock_waiters += 1
    t0 = time.perf_counter()
    predictor_lock.acquire()
    wait_ms = (time.perf_counter() - t0) * 1000
    with _lock_waiters_guard:
        _lock_waiters -= 1
    try:
        yield wait_ms, waiters_ahead
    finally:
        predictor_lock.release()


def log_request_metrics(
    endpoint: str,
    recv_wall: float,
    recv_perf: float,
    session_id: Optional[str],
    status: int,
    frame_index: Optional[int] = None,
    decode_ms: Optional[float] = None,
    lock_wait_ms: Optional[float] = None,
    waiters: Optional[int] = None,
    infer_ms: Optional[float] = None,
) -> None:
    """Emit one key=value line per request (easy to grep / parse)."""

    def fmt(v):
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.1f}"
        return str(v)

    total_ms = (time.perf_counter() - recv_perf) * 1000
    recv_str = datetime.fromtimestamp(recv_wall).strftime("%H:%M:%S.%f")[:-3]
    logger.info(
        "METRICS "
        f"endpoint={endpoint} status={status} recv={recv_str} "
        f"session={fmt(session_id)} frame_index={fmt(frame_index)} "
        f"decode_ms={fmt(decode_ms)} lock_wait_ms={fmt(lock_wait_ms)} "
        f"waiters={fmt(waiters)} infer_ms={fmt(infer_ms)} total_ms={total_ms:.1f} "
        f"cuda_mem_mb={cuda_memory_mb():.1f}"
    )

# Fixed BGR color palette for up to eight objects (same as camera_stream_demo.py)
PALETTE = (
    (0, 255, 0),      # Green
    (0, 165, 255),    # Orange
    (255, 0, 0),      # Blue
    (255, 105, 180),  # Pink
    (255, 255, 0),    # Cyan
    (138, 43, 226),   # Purple
    (0, 255, 255),    # Yellow
    (255, 140, 0),    # Dark Orange
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SAM2 Mobile Server - Receives video streams and bounding boxes from mobile clients."
    )
    parser.add_argument(
        "--config",
        default="sam2/configs/sam2.1/sam2.1_hiera_s.yaml",
        help="Path to SAM 2 config YAML.",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/sam2.1_hiera_small.pt",
        help="Path to model checkpoint.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device for inference (default: cuda).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Server port (default: 8080).",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Server host (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="Sigmoid threshold for binary masks (default: 0.5).",
    )
    parser.add_argument(
        "--no-autocast",
        action="store_true",
        help="Disable torch.autocast even when running on CUDA.",
    )
    parser.add_argument(
        "--vos-optimized",
        action="store_true",
        help="Switch to the VOS-optimized camera predictor variant.",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Save analyzed images to disk for testing/debugging.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/mobile_server_images",
        help="Directory to save analyzed images (default: outputs/mobile_server_images).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.6,
        help="Overlay opacity for masks in [0, 1] (default: 0.6).",
    )
    parser.add_argument(
        "--mask-downscale",
        type=int,
        default=2,
        help="Downscale masks by this factor before encoding (1=no downscale, 2=half size, 4=quarter size). Higher = faster but lower resolution (default: 2).",
    )
    parser.add_argument(
        "--no-mask-compress",
        action="store_true",
        help="Disable gzip compression of masks (faster encoding but larger payload).",
    )
    return parser.parse_args()


def decode_image(image_data: str) -> np.ndarray:
    """Decode base64 encoded image or handle raw bytes."""
    try:
        # Try to decode as base64
        if isinstance(image_data, str):
            # Remove data URL prefix if present
            if "," in image_data:
                image_data = image_data.split(",")[1]
            image_bytes = base64.b64decode(image_data)
        else:
            image_bytes = image_data
        
        # Decode image from bytes
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image")
        return img
    except Exception as e:
        logger.error(f"Error decoding image: {e}")
        raise


def extract_bbox_from_mask(mask: np.ndarray) -> Optional[List[float]]:
    """Extract bounding box from binary mask in format [x0, y0, x1, y1]."""
    if not np.any(mask):
        return None
    
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    
    if not np.any(rows) or not np.any(cols):
        return None
    
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    
    return [float(x0), float(y0), float(x1 + 1), float(y1 + 1)]  # x1, y1 are exclusive


def extract_bboxes_from_masks(mask_probs: torch.Tensor, threshold: float = 0.5) -> List[Optional[List[float]]]:
    """Extract bounding boxes from mask probabilities."""
    try:
        # Ensure shape is (num_obj, H, W)
        if mask_probs.dim() == 2:
            mask_probs = mask_probs.unsqueeze(0)
        elif mask_probs.dim() == 4:
            # If shape is (B, C, H, W), squeeze channel dim
            if mask_probs.shape[1] == 1:
                mask_probs = mask_probs.squeeze(1)
            else:
                # Flatten batch and channel dims
                B, C, H, W = mask_probs.shape
                mask_probs = mask_probs.view(B * C, H, W)
        
        # Convert to numpy for easier processing
        mask_probs_np = mask_probs.detach().cpu().numpy()
        bboxes = []
        
        # Extract bounding box for each mask
        for i in range(mask_probs_np.shape[0]):
            mask = mask_probs_np[i] > threshold
            bbox = extract_bbox_from_mask(mask)
            bboxes.append(bbox)
        
        return bboxes
    except Exception as e:
        logger.error(f"Error extracting bounding boxes: {e}", exc_info=True)
        # Fallback: return None for all objects
        if mask_probs.dim() >= 2:
            num_objs = mask_probs.shape[0] if mask_probs.dim() >= 3 else 1
            return [None] * num_objs
        return []


def format_masks(mask_logits: torch.Tensor) -> torch.Tensor:
    """Ensure mask tensor shape is (num_obj, H, W) and apply sigmoid."""
    if mask_logits.ndim == 4 and mask_logits.shape[1] == 1:
        mask_logits = mask_logits[:, 0]
    elif mask_logits.ndim == 4:
        mask_logits = mask_logits.squeeze(1)
    elif mask_logits.ndim == 3 and mask_logits.shape[0] == 1:
        mask_logits = mask_logits.squeeze(0)
    mask_probs = mask_logits.sigmoid()
    if mask_probs.dim() == 2:
        mask_probs = mask_probs.unsqueeze(0)
    return mask_probs


def mask_logits_to_binary_masks(
    mask_logits: torch.Tensor,
    threshold: float = 0.5,
    frame_shape: Optional[Tuple[int, int]] = None,
    downscale_factor: int = 1,
) -> List[Optional[np.ndarray]]:
    """Convert mask logits to binary masks (0/1 numpy arrays).
    
    Args:
        mask_logits: Tensor of shape (num_obj, H, W) or similar
        threshold: Threshold for binarization
        frame_shape: Optional (height, width) to resize masks to match frame dimensions
        downscale_factor: Downscale masks by this factor (1=no downscale, 2=half size, 4=quarter size)
    
    Returns:
        List of binary masks (numpy arrays of 0s and 1s), one per object
    """
    if mask_logits is None:
        return []
    
    try:
        # Process on GPU first, then move to CPU once
        mask_probs = format_masks(mask_logits)
        
        # Binarize on GPU (faster)
        binary_tensor = (mask_probs > threshold).to(torch.uint8)
        
        # Calculate target shape with downscaling
        if frame_shape is not None:
            h, w = frame_shape
            target_h = h // downscale_factor
            target_w = w // downscale_factor
        else:
            # Use original mask dimensions if frame_shape not provided
            target_h = binary_tensor.shape[1] // downscale_factor if downscale_factor > 1 else binary_tensor.shape[1]
            target_w = binary_tensor.shape[2] // downscale_factor if downscale_factor > 1 else binary_tensor.shape[2]
        
        # Batch resize on GPU if possible, otherwise batch on CPU
        binary_masks = []
        for i in range(binary_tensor.shape[0]):
            mask = binary_tensor[i].detach().cpu().numpy()
            
            # Resize if needed (batch resize would be faster but cv2 doesn't support it well)
            if frame_shape is not None:
                h, w = frame_shape
                if mask.shape[0] != target_h or mask.shape[1] != target_w:
                    # Resize to downscaled target size
                    mask = cv2.resize(
                        mask,
                        (target_w, target_h),
                        interpolation=cv2.INTER_NEAREST
                    )
            
            binary_masks.append(mask)
        
        return binary_masks
    except Exception as e:
        logger.error(f"Error converting mask logits to binary masks: {e}", exc_info=True)
        return []


def encode_binary_mask(mask: Optional[np.ndarray], compress: bool = True) -> Optional[str]:
    """Encode binary mask to base64 string for JSON transmission.
    
    Args:
        mask: Binary mask as numpy array (0s and 1s) or None
        compress: If True, compress mask with gzip before base64 encoding (much smaller)
    
    Returns:
        Base64-encoded string of the mask data (compressed if compress=True), or None if mask is None/empty
    """
    if mask is None:
        return None
    
    try:
        # Flatten the mask and encode
        mask_bytes = mask.tobytes()
        
        # Compress if requested (significantly reduces size for sparse masks)
        if compress:
            mask_bytes = gzip.compress(mask_bytes, compresslevel=1)  # Level 1 for speed
        
        # Base64 encode
        mask_encoded = base64.b64encode(mask_bytes).decode('utf-8')
        return mask_encoded
    except Exception as e:
        logger.error(f"Error encoding binary mask: {e}", exc_info=True)
        return None


def overlay_masks_and_bboxes(
    frame: np.ndarray,
    obj_ids: List[int],
    mask_logits: Optional[torch.Tensor],
    threshold: float,
    alpha: float,
    bboxes: Optional[List[List[float]]] = None,
) -> np.ndarray:
    """Overlay masks and bounding boxes on frame for visualization."""
    output = frame.copy()
    
    # Draw masks if available
    if mask_logits is not None:
        mask_probs = format_masks(mask_logits).detach().cpu().numpy()
        frame_h, frame_w = output.shape[:2]
        
        for idx, obj_id in enumerate(obj_ids):
            if idx >= mask_probs.shape[0]:
                break
            mask = mask_probs[idx] > threshold
            
            # Resize mask to match frame dimensions if needed
            mask_h, mask_w = mask.shape[:2]
            if mask_h != frame_h or mask_w != frame_w:
                mask = cv2.resize(mask.astype(np.uint8), (frame_w, frame_h), interpolation=cv2.INTER_NEAREST).astype(bool)
            
            if not np.any(mask):
                continue
            color = np.array(PALETTE[idx % len(PALETTE)], dtype=np.float32)
            overlay_region = output[mask]
            blended = (1.0 - alpha) * overlay_region + alpha * color
            output[mask] = blended.astype(np.uint8)
    
    # Draw bounding boxes if provided
    if bboxes is not None:
        for idx, bbox in enumerate(bboxes):
            if len(bbox) == 4:
                x0, y0, x1, y1 = map(int, bbox)
                color = tuple(map(int, PALETTE[idx % len(PALETTE)]))
                # Draw bounding box
                cv2.rectangle(output, (x0, y0), (x1, y1), color, 3)
                # Draw label
                if idx < len(obj_ids):
                    label = f"ID: {obj_ids[idx]}"
                else:
                    label = f"Obj {idx + 1}"
                (text_width, text_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                # Background for label
                cv2.rectangle(
                    output,
                    (x0, y0 - text_height - 8),
                    (x0 + text_width + 4, y0),
                    (0, 0, 0),
                    -1,
                )
                cv2.putText(
                    output,
                    label,
                    (x0 + 2, y0 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )
    
    return output


def save_analyzed_image(
    frame: np.ndarray,
    session_id: str,
    frame_index: int,
    obj_ids: List[int],
    mask_logits: Optional[torch.Tensor],
    bboxes: Optional[List[List[float]]],
    output_dir: str,
    threshold: float = 0.5,
    alpha: float = 0.6,
    is_interactive: bool = False,
):
    """Save analyzed image with masks and bounding boxes overlaid.
    
    Args:
        is_interactive: If True, saves to a subfolder named after the session_id.
    """
    try:
        # Use subfolder for interactive mode - create a directory per session
        if is_interactive:
            output_dir = os.path.join(output_dir, session_id)
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Overlay masks and bounding boxes
        vis_frame = overlay_masks_and_bboxes(
            frame, obj_ids, mask_logits, threshold, alpha, bboxes
        )
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{session_id}_frame{frame_index:04d}_{timestamp}.jpg"
        filepath = os.path.join(output_dir, filename)
        
        # Save image
        cv2.imwrite(filepath, vis_frame)
        logger.info(f"Saved analyzed image: {filepath}")
        
    except Exception as e:
        logger.error(f"Error saving analyzed image: {e}", exc_info=True)


@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "ok", "predictor_loaded": predictor is not None})


@app.route("/initialize", methods=["POST"])
def initialize_session():
    global args
    """
    Initialize a new tracking session with initial frame and bounding boxes.
    
    This endpoint:
    1. Receives the first frame and bounding boxes from the mobile client
    2. Initializes SAM2 to track the objects defined by the bounding boxes
    3. Returns the initial segmentation results (masks converted to bounding boxes)
    
    IMPORTANT: The bounding boxes are only needed for the FIRST request.
    Subsequent frames sent via /track will automatically track these objects.
    
    Request body:
    {
        "session_id": "unique_session_id",
        "image": "base64_encoded_image_or_data_url",
        "bounding_boxes": [[x0, y0, x1, y1], ...],  # List of bounding boxes (ONLY in first request)
        "object_ids": [1, 2, ...],  # Optional: custom object IDs
        "include_masks": true  # Optional: if true, returns binary masks in response
    }
    
    Response:
    {
        "success": true,
        "session_id": "unique_session_id",
        "object_ids": [1, 2, ...],
        "bounding_boxes": [[x0, y0, x1, y1], ...],  # Bounding boxes extracted from segmentation masks
        "frame_shape": [height, width],
        "masks": ["base64_encoded_mask", ...]  # Optional: binary masks (base64 encoded) if include_masks=true
    }
    
    Note: Masks are base64-encoded binary arrays (0s and 1s). To decode:
    1. Decode base64 string to bytes
    2. Convert bytes to numpy array: np.frombuffer(mask_bytes, dtype=np.uint8)
    3. Reshape to (height, width) using frame_shape
    
    Note: Currently only one active session is supported at a time.
    Initializing a new session will reset the tracking state.
    """
    global predictor, session_states, current_session_id

    m = {"recv_wall": time.time(), "recv_perf": time.perf_counter(),
         "session_id": None, "status": 200}
    try:
        response, status = _initialize_session(m)
        m["status"] = status
        return response, status
    finally:
        log_request_metrics("initialize", **m)


def _initialize_session(m: Dict):
    global predictor, session_states, current_session_id

    if predictor is None:
        return jsonify({"error": "Predictor not initialized"}), 500

    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        session_id = data.get("session_id", f"session_{int(time.time())}")
        m["session_id"] = session_id
        image_data = data.get("image")
        bounding_boxes = data.get("bounding_boxes", [])
        object_ids = data.get("object_ids", None)
        include_masks = data.get("include_masks", False)
        
        if not image_data:
            return jsonify({"error": "No image data provided"}), 400
        
        if not bounding_boxes:
            return jsonify({"error": "No bounding boxes provided"}), 400
        
        # Decode image
        t_decode = time.perf_counter()
        frame = decode_image(image_data)
        height, width = frame.shape[:2]
        m["decode_ms"] = (time.perf_counter() - t_decode) * 1000

        with acquire_predictor_lock() as (lock_wait_ms, waiters), inference_context():
            m["lock_wait_ms"], m["waiters"] = lock_wait_ms, waiters
            t_infer = time.perf_counter()
            # Check if this session already exists - if so, reset it first
            if session_id in session_states:
                logger.warning(f"Session {session_id} already exists. Resetting predictor state for new initialization.")

            # Initialize predictor with first frame
            # This resets the predictor state completely (via _init_state())
            # This means only one active session is supported at a time
            predictor.load_first_frame(frame)
            # From here on the predictor holds this session's state; /track for any
            # other session_id is rejected as stale.
            current_session_id = session_id
            
            # Initialize objects with bounding boxes
            # The bounding boxes define what to track in subsequent frames
            initialized_obj_ids = []
            mask_logits_list = []
            
            for idx, bbox in enumerate(bounding_boxes):
                if len(bbox) != 4:
                    continue
                
                # Use provided object ID or generate one
                obj_id = object_ids[idx] if object_ids and idx < len(object_ids) else (idx + 1)
                
                # Add prompt with bounding box on frame 0
                # This tells SAM2 what objects to track in subsequent frames
                # Each object has a unique obj_id, so clear_old_points=True is safe for all objects
                # (it only clears points for that specific object, not all objects)
                _, returned_obj_ids, mask_logits = predictor.add_new_prompt(
                    frame_idx=0,
                    obj_id=obj_id,
                    bbox=bbox,
                    clear_old_points=True,  # Safe for all objects since each has unique obj_id
                    normalize_coords=True,
                )
                
                # Use the explicitly assigned obj_id, not what's returned from predictor
                # This ensures 1:1 mapping between bounding boxes and object IDs
                initialized_obj_ids.append(obj_id)
                
                if mask_logits is not None:
                    if mask_logits.dim() == 2:
                        mask_logits = mask_logits.unsqueeze(0)
                    # float32 so .numpy() works even if autocast produced bf16
                    mask_logits_list.append(mask_logits.float())

            # Store session state with original object IDs for consistent ID mapping
            session_states[session_id] = {
                "initialized": True,
                "frame_count": 0,
                "initial_frame_shape": [height, width],
                "original_object_ids": initialized_obj_ids.copy(),  # Store original IDs for consistent mapping
                "frame_shape": (height, width),  # Store frame shape for mask encoding
            }
            m["frame_index"] = 0
            cuda_sync()
            m["infer_ms"] = (time.perf_counter() - t_infer) * 1000
        
        # Extract bounding boxes from masks for response
        result_bboxes = []
        combined_mask_logits = None
        if mask_logits_list:
            combined_mask_logits = torch.cat(mask_logits_list, dim=0)
            mask_probs = format_masks(combined_mask_logits)
            
            # Extract bounding boxes using efficient batched function
            extracted_bboxes = extract_bboxes_from_masks(mask_probs, threshold=0.5)
            
            for idx, obj_id in enumerate(initialized_obj_ids):
                if idx < len(extracted_bboxes):
                    bbox = extracted_bboxes[idx]
                    if bbox:
                        result_bboxes.append(bbox)
                    else:
                        # Fallback to input bbox if mask extraction fails
                        if idx < len(bounding_boxes):
                            result_bboxes.append(bounding_boxes[idx])
                else:
                    # Fallback to input bbox if index out of range
                    if idx < len(bounding_boxes):
                        result_bboxes.append(bounding_boxes[idx])
        
        # Image saving disabled - uncomment below to re-enable
        # if args.save_images:
        #     # Check if this is an interactive session (session_id contains "interactive")
        #     is_interactive = "interactive" in session_id.lower()
        #     save_analyzed_image(
        #         frame=frame,
        #         session_id=session_id,
        #         frame_index=0,
        #         obj_ids=initialized_obj_ids,
        #         mask_logits=combined_mask_logits,
        #         bboxes=result_bboxes if result_bboxes else bounding_boxes,
        #         output_dir=args.output_dir,
        #         threshold=args.mask_threshold,
        #         alpha=args.alpha,
        #         is_interactive=is_interactive,
        #     )
        
        # Prepare response
        response_data = {
            "success": True,
            "session_id": session_id,
            "object_ids": initialized_obj_ids,
            "bounding_boxes": result_bboxes,
            "frame_shape": [height, width]
        }
        
        # Include masks if requested
        if include_masks and combined_mask_logits is not None:
            binary_masks = mask_logits_to_binary_masks(
                combined_mask_logits,
                threshold=args.mask_threshold,
                frame_shape=(height, width),
                downscale_factor=args.mask_downscale
            )
            # Encode masks to base64 (with compression by default)
            encoded_masks = []
            for idx, obj_id in enumerate(initialized_obj_ids):
                if idx < len(binary_masks):
                    encoded_mask = encode_binary_mask(binary_masks[idx], compress=not args.no_mask_compress)
                    encoded_masks.append(encoded_mask)
                else:
                    encoded_masks.append(None)
            response_data["masks"] = encoded_masks

        return jsonify(response_data), 200

    except Exception as e:
        logger.error(f"Error initializing session: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/track", methods=["POST"])
def track_frame():
    global args
    """
    Track objects in a new frame from the video stream.
    
    This endpoint:
    1. Receives a new frame from the mobile client (no bounding boxes needed!)
    2. Uses SAM2's internal memory to track the objects defined during /initialize
    3. Returns updated bounding boxes and object IDs for the tracked objects
    
    The predictor maintains temporal memory across frames, so it can track objects
    even if they move, change appearance, or are temporarily occluded.
    
    Request body:
    {
        "session_id": "unique_session_id",
        "image": "base64_encoded_image_or_data_url",  # No bounding boxes needed!
        "include_masks": true  # Optional: if true, returns binary masks in response
    }
    
    Response:
    {
        "success": true,
        "session_id": "unique_session_id",
        "object_ids": [1, 2, ...],  # Same object IDs from initialization
        "bounding_boxes": [[x0, y0, x1, y1], ...],  # Updated bounding boxes from segmentation (null for lost objects)
        "frame_index": 1,  # Increments with each tracked frame
        "frame_shape": [height, width],  # Frame dimensions (needed to decode masks)
        "masks": ["base64_encoded_mask", ...]  # Optional: binary masks (base64 encoded) if include_masks=true (null for lost objects)
    }
    
    Note: Masks are base64-encoded binary arrays (0s and 1s). To decode:
    1. Decode base64 string to bytes
    2. Convert bytes to numpy array: np.frombuffer(mask_bytes, dtype=np.uint8)
    3. Reshape to (height, width) using frame_shape
    """
    m = {"recv_wall": time.time(), "recv_perf": time.perf_counter(),
         "session_id": None, "status": 200}
    try:
        response, status = _track_frame(m)
        m["status"] = status
        return response, status
    finally:
        log_request_metrics("track", **m)


def stale_session_response():
    return jsonify({"success": False, "error": "stale session"}), 409


def _track_frame(m: Dict):
    global predictor, session_states

    if predictor is None:
        return jsonify({"error": "Predictor not initialized"}), 500

    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        session_id = data.get("session_id")
        image_data = data.get("image")
        include_masks = data.get("include_masks", False)
        m["session_id"] = session_id

        if not session_id:
            return jsonify({"error": "No session_id provided"}), 400

        if not image_data:
            return jsonify({"error": "No image data provided"}), 400

        # Check if session exists
        if session_id not in session_states:
            return jsonify({"error": f"Session {session_id} not found. Please initialize first."}), 404

        # The predictor only holds the state of the most recently initialized session.
        # Reject other sessions before decoding (unlocked read; re-checked under the lock).
        if session_id != current_session_id:
            return stale_session_response()

        # Decode image
        t_decode = time.perf_counter()
        frame = decode_image(image_data)
        height, width = frame.shape[:2]
        m["decode_ms"] = (time.perf_counter() - t_decode) * 1000

        # Get original object IDs and frame shape from session state
        session_state = session_states[session_id]
        original_object_ids = session_state.get("original_object_ids", [])
        frame_shape = session_state.get("frame_shape", (height, width))

        with acquire_predictor_lock() as (lock_wait_ms, waiters), inference_context():
            m["lock_wait_ms"], m["waiters"] = lock_wait_ms, waiters
            # A newer /initialize (or /reset) may have run while this request waited.
            if session_id != current_session_id:
                return stale_session_response()

            t_infer = time.perf_counter()
            # Track objects in the new frame
            # The predictor maintains internal state (memory) from previous frames
            # and uses it to track the objects defined during initialization
            tracked_obj_ids, mask_logits = predictor.track(frame)
            if mask_logits is not None:
                # float32 so .numpy() works even if autocast produced bf16
                mask_logits = mask_logits.float()
            cuda_sync()
            m["infer_ms"] = (time.perf_counter() - t_infer) * 1000

            # Update session state
            session_states[session_id]["frame_count"] += 1
            frame_index = session_states[session_id]["frame_count"]
            m["frame_index"] = frame_index
        
        # Map tracked object IDs back to original IDs to maintain consistency
        # Create a mapping from tracked IDs to their indices in the mask_logits
        tracked_obj_ids_list = list(tracked_obj_ids)
        tracked_id_to_index = {obj_id: idx for idx, obj_id in enumerate(tracked_obj_ids_list)}
        
        # Extract bounding boxes from masks
        extracted_bboxes = []
        if mask_logits is not None:
            mask_probs = format_masks(mask_logits)
            # Extract bounding boxes using efficient batched function
            extracted_bboxes = extract_bboxes_from_masks(mask_probs, threshold=0.5)
        
        # Build result with consistent object IDs
        # For each original object ID, find its bounding box if it's still tracked
        result_bboxes = []
        result_object_ids = []
        result_masks = []  # For masks if requested
        
        # Convert masks to binary if requested
        binary_masks_list = []
        if include_masks and mask_logits is not None:
            binary_masks_list = mask_logits_to_binary_masks(
                mask_logits,
                threshold=args.mask_threshold,
                frame_shape=frame_shape,
                downscale_factor=args.mask_downscale
            )
        
        for original_obj_id in original_object_ids:
            if original_obj_id in tracked_id_to_index:
                # Object is still tracked - get its bounding box
                idx = tracked_id_to_index[original_obj_id]
                if idx < len(extracted_bboxes) and extracted_bboxes[idx] is not None:
                    result_bboxes.append(extracted_bboxes[idx])
                    result_object_ids.append(original_obj_id)
                    # Include mask if requested
                    if include_masks and idx < len(binary_masks_list):
                        encoded_mask = encode_binary_mask(binary_masks_list[idx], compress=not args.no_mask_compress)
                        result_masks.append(encoded_mask)
                    elif include_masks:
                        result_masks.append(None)
                else:
                    # Object tracked but no valid bounding box - return None
                    result_bboxes.append(None)
                    result_object_ids.append(original_obj_id)
                    if include_masks:
                        result_masks.append(None)
            else:
                # Object is lost - return None for bounding box but keep the ID
                result_bboxes.append(None)
                result_object_ids.append(original_obj_id)
                if include_masks:
                    result_masks.append(None)
        
        # For visualization, we need to create a mask_logits tensor that matches original IDs
        # This is tricky because mask_logits only has masks for tracked objects
        # We'll create a mapping for visualization purposes
        visualization_mask_logits = None
        visualization_obj_ids = []
        if mask_logits is not None:
            # For visualization, only include objects that are actually tracked
            visualization_obj_ids = tracked_obj_ids_list
            visualization_mask_logits = mask_logits
        else:
            visualization_obj_ids = []
            visualization_mask_logits = None
        
        # Image saving disabled - uncomment below to re-enable
        # if args.save_images:
        #     # Check if this is an interactive session (session_id contains "interactive")
        #     is_interactive = "interactive" in session_id.lower()
        #     save_analyzed_image(
        #         frame=frame,
        #         session_id=session_id,
        #         frame_index=frame_index,
        #         obj_ids=visualization_obj_ids,  # Use tracked IDs for visualization
        #         mask_logits=visualization_mask_logits,
        #         bboxes=[bbox for bbox in result_bboxes if bbox is not None],  # Only non-None bboxes for visualization
        #         output_dir=args.output_dir,
        #         threshold=args.mask_threshold,
        #         alpha=args.alpha,
        #         is_interactive=is_interactive,
        #     )
        
        # Convert None to null for JSON (Flask handles this automatically, but be explicit)
        # Filter out None values or keep them as null - we'll keep them as null to maintain ID consistency
        response_bboxes = [bbox if bbox is not None else None for bbox in result_bboxes]
        
        # Prepare response
        response_data = {
            "success": True,
            "session_id": session_id,
            "object_ids": result_object_ids,  # Always return original IDs in order
            "bounding_boxes": response_bboxes,  # null for lost objects, bbox for tracked objects
            "frame_index": frame_index,
            "frame_shape": [height, width]  # Frame dimensions (needed to decode masks)
        }
        
        # Include masks if requested
        if include_masks:
            response_data["masks"] = result_masks  # null for lost objects, base64 string for tracked objects

        return jsonify(response_data), 200
    
    except Exception as e:
        logger.error(f"Error tracking frame: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/reset", methods=["POST"])
def reset_session():
    """
    Reset a tracking session.
    
    Request body:
    {
        "session_id": "unique_session_id"
    }
    """
    global predictor, session_states, current_session_id

    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        session_id = data.get("session_id")
        if not session_id:
            return jsonify({"error": "No session_id provided"}), 400

        with predictor_lock:
            # Only clear the predictor if it holds this session's state; resetting a
            # stale session must not wipe the session that is currently tracking.
            if session_id == current_session_id:
                if predictor is not None:
                    predictor.reset_state()
                current_session_id = None

            if session_id in session_states:
                del session_states[session_id]
        
        return jsonify({
            "success": True,
            "message": f"Session {session_id} reset"
        })
    
    except Exception as e:
        logger.error(f"Error resetting session: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/sessions", methods=["GET"])
def list_sessions():
    """List all active sessions."""
    return jsonify({
        "sessions": list(session_states.keys()),
        "count": len(session_states)
    })


def initialize_predictor(args):
    """Initialize the SAM2 predictor."""
    global predictor
    
    logger.info("Initializing SAM2 predictor...")
    predictor = build_sam2_camera_predictor(
        config_file=args.config,
        ckpt_path=args.checkpoint,
        device=args.device,
        vos_optimized=args.vos_optimized,
    )
    logger.info("SAM2 predictor initialized successfully")


def cleanup_output_directory(output_dir: str):
    """Delete all files and subdirectories in the output directory."""
    try:
        output_path = Path(output_dir)
        if not output_path.exists():
            return
        
        # Delete all files and subdirectories
        for item in output_path.iterdir():
            if item.is_file():
                item.unlink()
                logger.debug(f"Deleted file: {item}")
            elif item.is_dir():
                shutil.rmtree(item)
                logger.debug(f"Deleted directory: {item}")
        
        logger.info(f"Cleaned up output directory: {output_dir}")
    except Exception as e:
        logger.warning(f"Failed to clean up output directory {output_dir}: {e}")


def get_network_ips(port: int) -> List[str]:
    """Get network IP addresses that other devices can use to connect.
    
    Returns a list of IP addresses (excluding localhost and WSL bridge IPs).
    """
    network_ips = []
    
    try:
        # Get Windows host IP from WSL (if running in WSL)
        try:
            with open('/etc/resolv.conf', 'r') as f:
                for line in f:
                    if line.startswith('nameserver'):
                        windows_host_ip = line.split()[1]
                        # Filter out WSL bridge IPs (172.x.x.x range)
                        if not windows_host_ip.startswith('172.'):
                            network_ips.append(windows_host_ip)
                        break
        except (FileNotFoundError, IndexError):
            pass
        
        # Get all network interfaces using socket
        hostname = socket.gethostname()
        try:
            # Get IP by hostname
            ip = socket.gethostbyname(hostname)
            if ip not in ['127.0.0.1', 'localhost'] and not ip.startswith('172.21.'):
                if ip not in network_ips:
                    network_ips.append(ip)
        except socket.gaierror:
            pass
        
        # Get IPs from all network interfaces
        try:
            import netifaces
            for interface in netifaces.interfaces():
                addrs = netifaces.ifaddresses(interface)
                if netifaces.AF_INET in addrs:
                    for addr_info in addrs[netifaces.AF_INET]:
                        ip = addr_info.get('addr')
                        if ip and ip != '127.0.0.1' and not ip.startswith('172.21.'):
                            if ip not in network_ips:
                                network_ips.append(ip)
        except (ImportError, AttributeError):
            # netifaces not available, try alternative method
            try:
                # Try to get IP from socket connection
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    # Connect to a remote address (doesn't actually send data)
                    s.connect(('8.8.8.8', 80))
                    ip = s.getsockname()[0]
                    if ip and ip != '127.0.0.1' and not ip.startswith('172.21.'):
                        if ip not in network_ips:
                            network_ips.append(ip)
                finally:
                    s.close()
            except Exception:
                pass
        
        # Try to get Windows network IP via PowerShell (from WSL)
        try:
            # Use powershell.exe directly (available in WSL)
            result = subprocess.run(
                ['powershell.exe', '-Command', 
                 "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object {$_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.IPAddress -notlike '172.21.*' -and $_.IPAddress -notlike '100.64.*'} | Select-Object -First 1 -ExpandProperty IPAddress).Trim()"],
                capture_output=True,
                text=True,
                timeout=3
            )
            if result.returncode == 0:
                windows_ip = result.stdout.strip()
                if windows_ip and windows_ip not in network_ips and len(windows_ip.split('.')) == 4:
                    network_ips.append(windows_ip)
        except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
            pass
        
    except Exception as e:
        logger.debug(f"Error detecting network IPs: {e}")
    
    return network_ips


def log_server_addresses(host: str, port: int):
    """Log server addresses that clients can use to connect."""
    logger.info("=" * 60)
    logger.info("SAM2 Mobile Server - Connection Information")
    logger.info("=" * 60)
    
    # Localhost addresses
    logger.info(f"Local access:")
    logger.info(f"  http://127.0.0.1:{port}")
    logger.info(f"  http://localhost:{port}")
    
    # WSL IP (if in WSL)
    try:
        wsl_ip = socket.gethostbyname(socket.gethostname())
        if wsl_ip.startswith('172.21.'):
            logger.info(f"WSL IP (Windows host only):")
            logger.info(f"  http://{wsl_ip}:{port}")
    except Exception:
        pass
    
    # Network IPs (for other devices on same network)
    network_ips = get_network_ips(port)
    if network_ips:
        logger.info(f"Network access (for other devices on same network):")
        for ip in network_ips:
            logger.info(f"  http://{ip}:{port}")
    else:
        logger.warning("Could not detect network IP. Other devices may not be able to connect.")
        logger.info("  To find your network IP, run: ipconfig (Windows) or hostname -I (Linux)")
    
    logger.info("=" * 60)
    logger.info("Note: Ensure port forwarding and firewall are configured if needed.")
    logger.info("=" * 60)


def main():
    global args
    args = parse_args()
    
    # Create output directory if saving images
    if args.save_images:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        # Clean up existing images before starting
        cleanup_output_directory(args.output_dir)
        logger.info(f"Image saving enabled. Output directory: {args.output_dir}")
    
    # Initialize predictor
    initialize_predictor(args)
    configure_precision(args)
    
    # Log server addresses
    log_server_addresses(args.host, args.port)
    
    # Start Flask server
    logger.info(f"Starting SAM2 Mobile Server on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()

