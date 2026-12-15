"""Miscellaneous util functions mostly image processing."""

import os
import sys
import nibabel as nb
import logging
import cv2

sys.path.append("..")
from typing import Any, List, Optional, Tuple

import matplotlib

matplotlib.use("TkAgg")
import numpy as np
import skimage
from scipy import ndimage
import pandas as pd

from utils import constants, io_utils, metrics


def remove_small_objects(mask: np.ndarray, scale: float = 0.1):
    """Remove small unconnected voxels in the mask.

    Args:
        mask (np.ndarray): boolean mask
        scale (float, optional): scalaing factor to determin minimum size.
            Defaults to 0.015.

    Returns:
        Mask with the unconnected voxels removed
    """
    min_size = np.sum(mask) * scale
    return skimage.morphology.remove_small_objects(
        ar=mask, min_size=min_size, connectivity=1
    ).astype("bool")


def flip_image_complex(image: np.ndarray) -> np.ndarray:
    """Flip image of complex type along all axes.

    Args:
        image (np.ndarray): image to flip
    Returns:
        Flipped image.
    """
    return np.flip(np.flip(np.flip(np.transpose(image, (2, 1, 0)), 0), 1), 2)


def rotate_axial_to_coronal(image: np.ndarray) -> np.ndarray:
    """Rotate axial image to coronal.

    Image is assumed to be of complex datatype.

    Args:
        image (np.ndarray): image viewed in axial orientation.
    Returns:
        Rotated coronal image.
    """
    real = ndimage.rotate(ndimage.rotate(np.real(image), 90, (1, 2)), 270)
    imag = ndimage.rotate(ndimage.rotate(np.imag(image), 90, (1, 2)), 270)
    return real + 1j * imag


def rotate_sagittal_to_coronal(image: np.ndarray) -> np.ndarray:
    """Rotate sagittal image to coronal.

    Image is assumed to be of complex datatype.

    Args:
        image (np.ndarray): image viewed in sagittal orientation.
    Returns:
        Rotated coronal image.
    """
    real = ndimage.rotate(ndimage.rotate(np.real(image), 90, (1, 2)), 180)
    imag = ndimage.rotate(ndimage.rotate(np.imag(image), 90, (1, 2)), 180)
    return real + 1j * imag


def flip_and_rotate_image(
    image: np.ndarray,
    orientation: str = constants.Orientation.CORONAL.value,
    system_vendor: str = constants.SystemVendor.SIEMENS.value,
) -> np.ndarray:
    """Flip and rotate image based on orientation.

    Args:
        image (np.ndarray): image to flip and rotate.
        orientation (str, optional): orientation of the image. Defaults to coronal.
    Returns:
        Flipped and rotated image.
    """

    # Siemens vendor code block
    if system_vendor.lower() == constants.SystemVendor.SIEMENS.value.lower():
        if orientation == constants.Orientation.CORONAL.value:
            image = np.rot90(np.rot90(image, 3, axes=(1, 2)), 1, axes=(0, 2))
            image = np.rot90(image, 1, axes=(0, 1))
            image = np.flip(np.flip(image, axis=1), axis=2)
            return image
        elif orientation == constants.Orientation.SAGITTAL.value:
            return rotate_sagittal_to_coronal(flip_image_complex(image))
        elif orientation == constants.Orientation.TRANSVERSE.value:
            return rotate_axial_to_coronal(flip_image_complex(image))
        elif orientation == constants.Orientation.AXIAL.value:
            image = np.rot90(np.rot90(image, 1, axes=(1, 2)), 3, axes=(0, 2))
            image = np.rot90(image, 1, axes=(0, 1))
            image = np.flip(image, axis=2)
            return image
        elif orientation == constants.Orientation.NONE.value:
            return image
        else:
            raise ValueError(
                "Orientation not currently supported: {}.".format(orientation)
            )

    # Philips vendor code block
    elif system_vendor.lower() == constants.SystemVendor.PHILIPS.value.lower():
        if orientation == constants.Orientation.CORONAL.value:
            image = np.rot90(np.rot90(image, 3, axes=(1, 2)), 1, axes=(0, 2))
            image = np.flip(image, axis=2)
            return image
        elif orientation == constants.Orientation.NONE.value:
            return image
        else:
            raise ValueError(
                "Orientation not currently supported: {}.".format(orientation)
            )

    # GE vendor code block
    elif system_vendor.lower() == constants.SystemVendor.GE.value.lower():
        if orientation == constants.Orientation.CORONAL.value:

            def complex_rot_axial_iowa(x):
                from scipy.ndimage import rotate

                real = rotate(np.real(x), 180, (1, 2))
                imag = rotate(np.imag(x), 180, (1, 2))
                return real + 1j * imag

            def complex_align(x):
                return np.flip(np.flip(np.flip(np.transpose(x, (2, 1, 0)), 0), 1), 2)

            image = complex_rot_axial_iowa(complex_align(image))
            image = np.flip(image, axis=0)
            return image
        elif orientation == constants.Orientation.NONE.value:
            return image
        else:
            raise ValueError(
                "Orientation not currently supported: {}.".format(orientation)
            )

    else:
        raise ValueError("Invalid system_vendor: {}.".format(system_vendor))


def standardize_image(image: np.ndarray) -> np.ndarray:
    """Standardize image.

    Args:
        image (np.ndarray): image to standardize.
    Returns:
        Standardized image.
    """
    image = np.abs(image)
    image = 255 * (image - np.min(image)) / (np.max(image) - np.min(image))
    image = (image - np.mean(image)) / np.std(image)
    return image


def erode_image(image: np.ndarray, erosion: int) -> np.ndarray:
    """Erode image.

    Erodes image slice by slice.

    Args:
        image (np.ndarray): 3-D image to erode.
        erosion (int): size of erosion kernel.
    Returns:
        Eroded image.
    """
    kernel = np.ones((erosion, erosion), np.uint8)
    for i in range(image.shape[2]):
        image[:, :, i] = cv2.erode(image[:, :, i], kernel, iterations=1)
    return image


def divide_images(
    image1: np.ndarray, image2: np.ndarray, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """Divide image1 by image2 inside the masked region.

    Sets negative values to 0.

    Args:
        image1 (np.ndarray): image to divide.
        image2 (np.ndarray): image to divide by.
        mask (np.ndarray, optional): boolean mask to apply to the image. Defaults to None.
    Returns:
        Divided image.
    """
    out = np.zeros_like(image1)
    if isinstance(mask, np.ndarray):
        out[mask] = np.divide(image1[mask], image2[mask])
    else:
        out = np.divide(image1, image2)
    # set negative values to 0
    out[out < 0] = 0
    return out


def smooth_image(image: np.ndarray, kernel: int = 3) -> np.ndarray:
    """Smooth the image using a blurring kernel.

    Args:
        image (np.ndarray): 3D image to smooth.
        kernel (int, optional): size of the kernel. Defaults to 3.
    """
    kernel = np.ones((kernel, kernel, kernel)) / (kernel**3)  # type: ignore
    return ndimage.convolve(image, kernel, mode="constant")


def interp(img: np.ndarray, factor: int = 1):
    """Interpolate the image to be of size factor times the original size.

    Args:
        img (np.ndarray): image to interpolate
        factor (int): factor to interpolate by
    """
    img_real = ndimage.zoom(np.real(img), [factor, factor, factor])
    img_imag = ndimage.zoom(np.imag(img), [factor, factor, factor])
    return img_real + 1j * img_imag


def normalize(
    image: np.ndarray,
    mask: np.ndarray = np.array([0.0]),
    method: str = constants.NormalizationMethods.GLB_99.value,  # default method = GLB_99
    percentile: float = 99.0,
    bag_volume: float = None,  # Add bag_volume as a parameter with a default value
) -> np.ndarray:
    """Normalize the image to be between [0, 1.0].

    Args:
        image (np.ndarray): image matrix
        method (int): normalization method
        mask (np.ndarray): boolean mask
        percentile (np.ndarray): if normalization via max percentile, scale by
            percentile and set everything else to 1.0

    Returns:
        np.ndarray: normalized image
    """
    # Only require bag_volume when doing GLB_FV normalization

    if method == constants.NormalizationMethods.MAX.value:
        return image * 1.0 / np.max(image)
    elif method == constants.NormalizationMethods.PERCENTILE.value:
        return image * 1.0 / np.percentile(image, percentile)
    elif method == constants.NormalizationMethods.GLB_99.value:
        image_thre = np.percentile(image[mask], percentile)
        image_n = np.divide(np.multiply(image, mask), image_thre)
        image_n[image_n > 1] = 1
        return image_n
    elif method == constants.NormalizationMethods.MEAN.value:
        image[np.isnan(image)] = 0
        image[np.isinf(image)] = 0
        return image / np.mean(image[mask])
    elif method == constants.NormalizationMethods.GLB_MA.value:
        image_mean = np.mean(image[mask])
        image_n = np.divide(np.multiply(image, mask), image_mean)
        image_clip = np.percentile(image_n[mask], 99)
        image_n[image_n > image_clip] = image_clip
        return image_n
    elif method == constants.NormalizationMethods.THRESHOLD_MA.value:
        image_mean = np.mean(image[mask])
        image_n = np.divide(np.multiply(image, mask), image_mean)
        return image_n
    elif method == constants.NormalizationMethods.GLB_FV.value:

        if (
            bag_volume is None
            or bag_volume in ("None", "NA", "")
            or pd.isna(bag_volume)
        ):
            raise ValueError(
                "GLB_FV normalization requires bag_volume to be numeric (liters). "
                f"Got bag_volume={bag_volume!r}. "
                "Fix: set config.bag_volume to a number (e.g., 1.0–2.0 L) or ensure AGE/SEX/HEIGHT "
                "are present so predicted bag volume can be computed."
            )
        elif not isinstance(bag_volume, (int, float)):
            logging.info(
                f"WARNING :GLB_FV: bag_volume provided as string {bag_volume!r}; coercing to float.",
                RuntimeWarning,
                stacklevel=2,
            )

            bag_volume = float(bag_volume)
        bag_volume = bag_volume * 1000  # convert L to mL
        tcv_gas_vol = bag_volume - 10  # new estimate in mL
        voxel_side = 0.3125  # cm
        voxel_vol = voxel_side**3  # cm^3 = ml
        vent_img_mask = image.copy()
        vent_img_mask[mask == 0] = 0.0
        signal_total = np.sum(vent_img_mask)
        sig_vol_rat = tcv_gas_vol / signal_total
        GLB_FV = (image * sig_vol_rat) / voxel_vol
        nifti_img = nb.Nifti1Image(GLB_FV, affine=np.eye(4))
        nifti_img.to_filename("tmp/GLB_FV_output.nii")
        GLB_FV_mask = GLB_FV[mask == 1]
        flat_array = GLB_FV_mask.flatten()
        mean = np.mean(flat_array)
        return GLB_FV
    else:
        raise ValueError("Invalid normalization method")


def correct_b0(
    image: np.ndarray, mask: np.ndarray, max_iterations: int = 100
) -> np.ndarray:
    """Correct B0 inhomogeneity.

    Args:
        image (np.ndarray): image to correct.
        mask (np.ndarray): mask of the image. must be same shape as image.
        max_iterations (int, optional): maximum number of iterations. Defaults to 20.
    Returns:
        Corrected phase of the corrected image.
    """
    index = 0
    meanphase = 1

    while abs(meanphase) > 1e-7:
        index = index + 1
        diffphase = np.angle(image)
        meanphase = np.mean(diffphase[mask])  # type: ignore
        image = np.multiply(image, np.exp(-1j * meanphase))
        if index > max_iterations:
            break
    return np.angle(image)  # type: ignore


def dixon_decomposition(
    image_gas: np.ndarray,
    image_dissolved: np.ndarray,
    mask: np.ndarray,
    rbc_m_ratio: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply 1-point dixon decomposition on images.

    Applies phase shift to the dissolved image such that the RBC and membrane are
    separated into the imaginary and real channel respectively. Also applies B0
    inhomogeneity correction by shifting the gas image to have zero mean phase and
    applying the same phase shift to the dissolved image.

    Args:
        image_gas (np.ndarray): gas image
        image_dissolved (np.ndarray): dissolved image
        mask (np.ndarray): boolean mask of the lung. must be the same size as the images.
        rbc_m_ratio (float): RBC:m ratio
    Returns:
        Tuple of decomposed RBC and membrane images respectively.
    """
    # correct for B0 inhomogeneity
    diffphase = correct_b0(image_gas, mask)
    # calculate phase shift to separate RBC and membrane
    desired_angle = np.arctan2(rbc_m_ratio, 1.0)
    current_angle = np.angle(np.sum(image_dissolved[mask > 0]))
    delta_angle = desired_angle - current_angle
    image_dixon = np.multiply(image_dissolved, np.exp(1j * (delta_angle)))
    image_dixon = np.multiply(image_dixon, np.exp(1j * (-diffphase)))
    # separate RBC and membrane components
    image_rbc = (
        np.imag(image_dixon)
        if np.mean(np.imag(image_dixon)[mask]) > 0
        else -1 * np.imag(image_dixon)  # type: ignore
    )
    image_membrane = (
        np.real(image_dixon)
        if np.mean(np.real(image_dixon)[mask]) > 0
        else -1 * np.real(image_dixon)  # type: ignore
    )
    return image_rbc, image_membrane


def calculate_rbc_oscillation(
    image_high: np.ndarray,
    image_low: np.ndarray,
    image_total: np.ndarray,
    mask: np.ndarray,
    method: str = constants.Methods.SMOOTH.value,
) -> np.ndarray:
    """Calculate RBC oscillation.

    Args:
        image_high (np.ndarray): high rbc image.
        image_low (np.ndarray): low rbc image.
        image_total (np.ndarray): total image.
        mask(np.ndarray): booleaan mask of the lung. Must be the same size as the images.
        method (str): method to use for normalizing oscillation image.
    Returns:
        RBC oscillation image in percentage.
    """
    image_total = image_total.copy()
    image_total[mask == 0] = np.max(image_total[mask > 0])
    if method == constants.Methods.ELEMENTWISE.value:
        return 100 * np.subtract(image_high, image_low) / image_total
    elif method == constants.Methods.MEAN.value:
        return (
            100
            * np.subtract(image_high, image_low)
            / np.abs(np.mean(image_total[mask > 0]))
        )
    elif method == constants.Methods.SMOOTH.value:
        return 100 * np.subtract(image_high, image_low) / smooth_image(image_total)
    else:
        raise ValueError("Invalid method: {}.".format(method))


def calculate_corrected_rbc_oscillation(
    image_high: np.ndarray,
    image_low: np.ndarray,
    image_total: np.ndarray,
    rbc2gas: np.ndarray,
    rbc_ref: float,
    mask: np.ndarray,
    age: int,
    sex: str,
    height: float,
    alveolar_volume: float,
    hemoglobin: float = 0.0,
    method: str = constants.Methods.SMOOTH.value,
    vc_correction_method: str = constants.VcCorrectionMethods.ANCHORED_SCALING.value,
    ns_sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate RBC oscillations corrected for relative capillary blood volume.

    Args:
        image_high (np.ndarray): high rbc image.
        image_low (np.ndarray): low rbc image.
        image_total (np.ndarray): total image.
        rbc2gas (np.ndarray): rbc image normalized to gas signal.
        rbc_ref (float): reference mean for rbc/gas image.
        mask(np.ndarray): booleaan mask of the lung. Must be the same size as the images.
        age (int): subject age in years.
        sex (str): subject sex (M or F).
        height (float): subject height in cm.
        alveolar_volume (float): measured subject alveolar volume in L.
        hemoglobin (float): subject hemoglobin concentration in g/dL.
        method (str): method to use for calculating oscillation.
        vc_correction_method (str): how the correction factor c is applied
            (constants.VcCorrectionMethods). ANCHORED_SCALING (default) is the
            original method; NEIGHBORHOOD_SHIFT computes
            corrected = raw - (1 - c) * max(smooth(raw), 0).
        ns_sigma (float): Gaussian kernel SD in voxels for NEIGHBORHOOD_SHIFT.
    Returns:
        Map of relative capillary blood volume, map of oscillation correction factor,
        and corrected rbc oscillation image in percentage.
    """
    image_total = image_total.copy()
    image_total[mask == 0] = np.max(image_total[mask > 0])

    relative_vc_map = metrics.relative_vc_map(
        age,
        sex,
        height,
        rbc2gas,
        rbc_ref,
        alveolar_volume,
        hemoglobin,
    )
    correction_map = np.divide(10.49, ((np.divide(3.73, relative_vc_map)) + 6.76))
    raw_oscillations = calculate_rbc_oscillation(
        image_high, image_low, image_total, mask, method
    )
    if vc_correction_method == constants.VcCorrectionMethods.NEIGHBORHOOD_SHIFT.value:
        corrected_oscillations = neighborhood_shift_correction(
            raw_oscillations, correction_map, mask, ns_sigma
        )
    elif vc_correction_method != constants.VcCorrectionMethods.ANCHORED_SCALING.value:
        raise ValueError(f"Unknown vc_correction_method: {vc_correction_method}")
    elif np.min(raw_oscillations[mask]) > -4.02:  # -3 SD healthy reference osc threshold
        corrected_oscillations = (
            np.multiply(
                correction_map,
                (raw_oscillations - np.min(raw_oscillations[mask]) + 0.01),
            )
            + np.min(raw_oscillations[mask])
            - 0.01
        )
    else:
        corrected_oscillations = (
            np.multiply(correction_map, (raw_oscillations + 4.02 + 0.01)) - 4.02 - 0.01
        )
    return (relative_vc_map, correction_map, corrected_oscillations)


def masked_gaussian_smooth(
    image: np.ndarray, mask: np.ndarray, sigma: float
) -> np.ndarray:
    """Gaussian-smooth an image using only voxels inside the mask.

    The blurred image is divided by the blurred mask, so voxels outside the mask
    do not pull values near the mask edge toward zero.

    Args:
        image (np.ndarray): image to smooth.
        mask (np.ndarray): boolean mask of voxels to include.
        sigma (float): Gaussian kernel standard deviation in voxels.
    Returns:
        Smoothed image (0 where the blurred mask is 0).
    """
    mask = mask.astype(bool)
    num = ndimage.gaussian_filter(np.where(mask, image, 0.0).astype(float), sigma)
    den = ndimage.gaussian_filter(mask.astype(float), sigma)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def neighborhood_shift_correction(
    raw_oscillations: np.ndarray,
    correction_map: np.ndarray,
    mask: np.ndarray,
    sigma: float = 2.0,
) -> np.ndarray:
    """Apply the V_c correction as a Neighborhood-Shift (NS).

    Each voxel is shifted down by (1 - c) times the oscillation of its neighborhood:
        corrected = raw - (1 - c) * max(smooth(raw), 0)
    The neighborhood estimate replaces the anchor of the anchored-scaling method;
    the clip at 0 only prevents an upward shift where a whole neighborhood averages
    below 0. Voxel-level spread (raw - smooth) is kept unscaled.

    Args:
        raw_oscillations (np.ndarray): uncorrected oscillation map in %.
        correction_map (np.ndarray): per-voxel correction factor c.
        mask (np.ndarray): boolean mask used for smoothing.
        sigma (float): Gaussian kernel standard deviation in voxels.
    Returns:
        Corrected oscillation map in %.
    """
    osc_smooth = np.maximum(masked_gaussian_smooth(raw_oscillations, mask, sigma), 0)
    return raw_oscillations - (1 - correction_map) * osc_smooth


def approximate_image_with_bspline(
    image: np.ndarray, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """Approximate image with B-spline.

    Args:
        image (np.ndarray): image to approximate.
        mask (np.ndarray, optional): mask of the image. Defaults to None.
    Returns:
        Approximated image
    """
    current_path = os.path.dirname(__file__)
    tmp_path = os.path.abspath(os.path.join(current_path, "..", "tmp"))
    bin_path = os.path.abspath(os.path.join(current_path, "..", "bin"))
    pathInput = os.path.join(tmp_path, "image.nii")
    pathOutput = os.path.join(tmp_path, "bspline.nii")
    pathMask = os.path.join(tmp_path, "mask.nii")
    pathExec = bin_path + "/ApproximateImageWithBSplines"
    # save the inputs into nii files so the executable can read in
    io_utils.export_nii(image, pathInput)
    if isinstance(mask, np.ndarray):
        io_utils.export_nii(mask.astype(float), pathMask)  # type: ignore
    # command string
    cmd = pathExec + " 3 " + pathInput + " " + pathOutput + " 3 4 1 "
    if isinstance(mask, np.ndarray):
        cmd = cmd + pathMask
    # registration command
    os.system(cmd)
    # read in the output
    return io_utils.import_nii(pathOutput)


def phantom_mask() -> np.ndarray:
    """Create a 128x128x128 fallback phantom mask.

    The mask contains two symmetric rectangular prisms. In each axial slice,
    each rectangle is 90 voxels tall (vertical) and 30 voxels wide (horizontal).
    The rectangles are extruded along z from slice 50 to 77.
    """
    mask = np.zeros((128, 128, 128), dtype=np.uint8)

    # Rectangle size in each axial slice
    rect_height = 90  # vertical
    rect_width = 30  # horizontal

    # Center vertically
    row_start = (128 - rect_height) // 2  # 19
    row_end = row_start + rect_height  # 109

    # Two symmetric rectangles placed left and right
    left_col_start = 18
    left_col_end = left_col_start + rect_width  # 48

    right_col_start = 80
    right_col_end = right_col_start + rect_width  # 110

    # Extrusion in z
    z_start = 50
    z_end = 78  # end-exclusive, so slices 50..77

    mask[row_start:row_end, left_col_start:left_col_end, z_start:z_end] = 1
    mask[row_start:row_end, right_col_start:right_col_end, z_start:z_end] = 1

    return mask


def crop_center(image: np.ndarray, image_size: int) -> np.ndarray:
    """Crop the image to the center.

    Args:
        image (np.ndarray): 3D image to crop
        image_size (int): size of the image to crop to.
    Returns:
        Cropped image.
    """
    if image.shape[0] < image_size:
        raise ValueError("Image size must be smaller than the image size to crop to.")
    start = image.shape[0] // 2 - image_size // 2
    end = start + image_size
    return image[start:end, start:end, start:end]
