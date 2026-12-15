"""Metrics for evaluating images."""

import heapq
import math
import sys
from datetime import datetime

import cv2
from scipy import ndimage

sys.path.append("..")
import numpy as np
from scipy.ndimage import binary_dilation

from utils import constants

import pandas as pd
import logging
import numpy as np


def _get_dilation_kernel(x: int) -> int:
    """Get dilation kernel for binary dilation in 1-dimension."""
    return int((math.ceil(x * 0.025) * 2 + 1))


def snr(image: np.ndarray, mask: np.ndarray, window_size: int = 8):
    """Calculate SNR using sliding windows.

    Args:
        image (np.ndarray): 3-D array of image data.
        mask (np.ndarray): 3-D array of mask data.
        window_size (int): size of the sliding window for noise calculation.
            Defaults to 8.
    Returns:
        Tuple of SNR and Rayleigh SNR and image noise
    """
    shape = np.shape(image)
    # dilate the mask to analyze noise area away from the signal
    kernel_shape = (
        _get_dilation_kernel(shape[0]),
        _get_dilation_kernel(shape[1]),
        _get_dilation_kernel(shape[2]),
    )
    dilate_struct = np.ones((kernel_shape))
    noise_mask = binary_dilation(mask, dilate_struct).astype(bool)

    noise_temp = np.copy(image)
    noise_temp[noise_mask] = np.nan
    # set up for using mini noise cubes through the image and calculate std for noise
    n_noise_vox = window_size * window_size * window_size
    mini_vox_std = 0.75 * n_noise_vox  # minimul number of voxels to calculate std

    stepper = 0
    total = 0
    std_dev_mini_noise_vol = []

    for ii in range(0, int(shape[0] / window_size)):
        for jj in range(0, int(shape[1] / window_size)):
            for kk in range(0, int(shape[2] / window_size)):
                mini_cube_noise_dist = noise_temp[
                    ii * window_size : (ii + 1) * window_size,
                    jj * window_size : (jj + 1) * window_size,
                    kk * window_size : (kk + 1) * window_size,
                ]
                mini_cube_noise_dist = mini_cube_noise_dist[
                    ~np.isnan(mini_cube_noise_dist)
                ]
                # only calculate std for the noise when it is long enough
                if len(mini_cube_noise_dist) > mini_vox_std:
                    std_dev_mini_noise_vol.append(np.std(mini_cube_noise_dist, ddof=1))
                    stepper = stepper + 1
                total = total + 1

    image_noise = np.median(std_dev_mini_noise_vol)
    image_signal = np.average(image[mask])

    SNR = image_signal / image_noise
    return SNR, SNR * 0.66, image_noise


def inflation_volume(mask: np.ndarray, fov: float) -> float:
    """Calculate the inflation volume of isotropic 3D image.

    Args:
        mask: np.ndarray thoracic cavity mask.
        fov: float field of view in cm
    Returns:
        Inflation volume in L.
    """
    return (
        np.sum(mask) * fov**3 / np.shape(mask)[0] ** 3
    ) / constants.FOVINFLATIONSCALE3D


def GLI_volume(age: float, sex: str, height: float, volume_type: str = "frc") -> float:
    """
    Calculate the GLI-predicted lung volume for a given age, sex, and height.

    Args:
        age: float, subject age in years.
        sex: str, subject sex ("M" or "F").
        height: float, subject height in cm.
        volume_type: str, either "frc" (functional residual capacity) or "fvc" (forced vital capacity).

    Returns:
        Predicted lung volume (float) based on GLI lookup table. Returns np.nan if input is missing or match not found.
    """
    if pd.isna(age) or pd.isna(sex) or pd.isna(height):
        return np.nan
    lookup_df = pd.read_pickle("./assets/lut/gli_new.pkl")

    # Ensure sex is upper case, and volume_type is lower case
    sex = sex.upper()
    volume_type = volume_type.lower()

    # Map parameter to dataframe column
    column_map = {
        "frc": "frc_predicted",
        "fvc": "fvc_predicted",
        "va": "va_predicted",
        "kco": "kcotr_predicted",
        "dlco": "dlco_predicted",
    }
    if volume_type not in column_map:
        raise ValueError(f"volume_type must be one of {list(column_map.keys())}")

    column_name = column_map[volume_type]

    # Helper to get predicted value at specific age and height
    def get_predicted(a, h):
        row = lookup_df[
            (lookup_df["age"] == a)
            & (lookup_df["height"] == h)
            & (lookup_df["sex"] == sex)
        ]
        if not row.empty:
            return row[column_name].values[0]
        else:
            return None

    age_int = int(age) == age
    height_int = int(height) == height

    if age_int and height_int:
        predicted_value = get_predicted(int(age), int(height))
        return predicted_value if predicted_value is not None else 0.0

    elif age_int or height_int:
        if age_int:
            h0 = int(np.floor(height))
            h1 = h0 + 1
            val0 = get_predicted(int(age), h0)
            val1 = get_predicted(int(age), h1)
            if val0 is not None and val1 is not None:
                predicted_value = val0 + (height - h0) * (val1 - val0)
                return predicted_value
        else:
            a0 = int(np.floor(age))
            a1 = a0 + 1
            val0 = get_predicted(a0, int(height))
            val1 = get_predicted(a1, int(height))
            if val0 is not None and val1 is not None:
                predicted_value = val0 + (age - a0) * (val1 - val0)
                return predicted_value

    else:
        a0 = int(np.floor(age))
        a1 = a0 + 1
        h0 = int(np.floor(height))
        h1 = h0 + 1
        val00 = get_predicted(a0, h0)
        val01 = get_predicted(a0, h1)
        val10 = get_predicted(a1, h0)
        val11 = get_predicted(a1, h1)

        if None not in [val00, val01, val10, val11]:
            wa1 = age - a0
            wa0 = 1 - wa1
            wh1 = height - h0
            wh0 = 1 - wh1

            predicted_value = (
                val00 * wa0 * wh0
                + val01 * wa0 * wh1
                + val10 * wa1 * wh0
                + val11 * wa1 * wh1
            )
            return predicted_value

    # Display warning message when the value is outside the GLI range
    logging.warning("\n" + "#" * 40)
    logging.warning("Age or height is outside the GLI estimated range")
    logging.warning("#" * 40 + "\n")

    return np.nan


def get_bag_volume(fvc_volume: float) -> float:
    """
    Given FVC volume, calculate the bag volume as 20% of FVC,
    rounded to the nearest 0.25 increment.

    Args:
        fvc_volume (float): The FVC volume in liters.

    Returns:
        float: Bag volume rounded to the nearest 0.25 increment.
    """
    bag_volume = 0.2 * fvc_volume
    # Round to the nearest 0.25
    bag_volume_rounded = round(bag_volume * 4) / 4.0
    return bag_volume_rounded


def process_date() -> str:
    """Return the current date in YYYY-MM-DD format."""
    now = datetime.now()
    return now.strftime("%Y-%m-%d")


def bin_percentage(image: np.ndarray, bins: np.ndarray, mask: np.ndarray) -> float:
    """Get the percentage of voxels in the given bins.

    Args:
        image: np.ndarray binned image. Assumes that the values in the image are
            integers representing the bin number. Bin 0 is the region outside the mask
            and Bin 1 is the lowest bin, etc.
        bins: np.ndarray list of bins to include in the percentage calculation.
        mask: np.ndarray mask of the region of interest.
    Returns:
        Percentage of voxels in the given bins.
    """
    return 100 * np.sum(np.isin(image, bins)) / np.sum(mask > 0)


def mean(image: np.ndarray, mask: np.ndarray) -> float:
    """Get the mean of the image.

    Args:
        image: np.ndarray. The image.
        mask: np.ndarray. mask of the region of interest.()
    Returns:
        Mean of the image.
    """
    return np.mean(image[mask])


def negative_percentage(image: np.ndarray, mask: np.ndarray) -> float:
    """Get the percentage voxels of image inside mask that are negative.

    Args:
        image: np.ndarray. The image.
        mask: np.ndarray. mask of the region of interest.
    Returns:
        Percentage of voxels in the image that are negative.
    """
    return 100 * np.sum(image[mask] < 0) / np.sum(mask)


def median(image: np.ndarray, mask: np.ndarray) -> float:
    """Get the median of the image.

    Args:
        image: np.ndarray. The image.
        mask: np.ndarray. mask of the region of interest.
    Returns:
        Median of the image.
    """
    return np.median(image[mask])


def std(image: np.ndarray, mask: np.ndarray) -> float:
    """Get the standard deviation of the image.

    Args:
        image: np.ndarray. The image.
        mask: np.ndarray. mask of the region of interest.
    Returns:
        Standard deviation of the image.
    """
    return np.std(image[mask])


def dlco(
    image_gas: np.ndarray,
    image_membrane: np.ndarray,
    image_rbc: np.ndarray,
    mask: np.ndarray,
    mask_vent: np.ndarray,
    fov: float,
    frequency: float,
    membrane_mean: float = constants.MEM_REF * 100,
    rbc_mean: float = constants.RBC_REF * 100,
) -> float:
    """Get the DLCO of the image.

    Reference: https://journals.physiology.org/doi/epdf/10.1152/japplphysiol.00702.2020
    Args:
        image_gas: np.ndarray. The ventilation image.
        image_membrane: np.ndarray. The membrane image.
        img_rbc: np.ndarray. The RBC image.
        mask: np.ndarray. thoracic cavity mask.
        mask_vent: np.ndarray. mask of the non-VDP region.
        fov: float. field of view in cm.
        membrane_mean: float. The mean membrane in healthy subjects.
        rbc_mean: float. The mean RBC in healthy subjects.
    """

    kco_v = kco(
        image_membrane, image_rbc, mask_vent, frequency, membrane_mean, rbc_mean
    )
    va_v = alveolar_volume(image_gas, mask, fov)
    dlco_v = kco_v * va_v
    return dlco_v


def get_capillary_blood_volume(
    alveolar_volume,
    rbc_mean,
    hemoglobin,
    excitation_ppm,
):
    """Return Vc in mL, or NA when calculation inputs are unavailable/invalid."""
    try:
        return capillary_blood_volume(
            alveolar_volume=alveolar_volume,
            rbc_mean=rbc_mean,
            hemoglobin=hemoglobin,
            excitation_ppm=excitation_ppm,
        )
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        logging.warning("Vc unavailable: %s; vc will be NA", exc)
        return "NA"


def get_relative_capillary_blood_volume(vc, age, sex, height):
    """Return (vc_rel, vc_ref), using NA for unavailable results.

    Retain a valid demographic reference even when measured Vc is unavailable.
    """
    try:
        vc_ref = capillary_blood_volume_reference(age=age, sex=sex, height=height)
    except (TypeError, ValueError, OverflowError) as exc:
        logging.warning("Vc reference unavailable: %s; vc_rel will be NA", exc)
        return "NA", "NA"
    try:
        return relative_capillary_blood_volume(vc, vc_ref), vc_ref
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        logging.warning("Relative Vc unavailable: %s; vc_rel will be NA", exc)
        return "NA", vc_ref


def get_capillary_blood_volume_map(
    alveolar_volume: float,
    rbc_image: np.ndarray,
    hemoglobin,
    excitation_ppm: float,
    mask: np.ndarray,
) -> np.ndarray:
    """Apply the Vc equation voxel-wise; return an array shaped like rbc_image.

    mask must match rbc_image and contain boolean or binary (0/1) values.
    Only masked RBC/gas values must be finite, nonnegative ratios. VA, Hb
    and frequency are subject-level scalars. Outside-mask output is zero.
    Invalid inputs inside the mask raise an error rather than becoming NA.
    This function does not connect the map to oscillation correction.
    """
    rbc_image = np.asarray(rbc_image, dtype=float)
    if rbc_image.ndim == 0:
        raise ValueError("Vc map requires an RBC/gas array")
    mask = np.asarray(mask)
    if mask.shape != rbc_image.shape:
        raise ValueError("Vc mask must have the same shape as the RBC/gas array")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Vc mask must contain boolean or binary values")
    mask = mask.astype(bool)
    vc_map = np.zeros_like(rbc_image, dtype=float)
    vc_map[mask] = capillary_blood_volume(
        alveolar_volume, rbc_image[mask], hemoglobin, excitation_ppm
    )
    return vc_map


def get_relative_capillary_blood_volume_map(
    vc_map: np.ndarray, age, sex, height, mask: np.ndarray
):
    """Return (relative Vc array, scalar demographic reference).

    mask must match vc_map and contain boolean or binary (0/1) values.
    Calculate only inside the mask; outside-mask output is zero. Invalid
    masked inputs or demographics raise an error. Input shape is preserved.
    This does not change the existing oscillation relative_vc_map.
    """
    vc_map = np.asarray(vc_map, dtype=float)
    if vc_map.ndim == 0:
        raise ValueError("Relative Vc map requires a Vc array")
    mask = np.asarray(mask)
    if mask.shape != vc_map.shape:
        raise ValueError("Relative Vc mask must have the same shape as the Vc array")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Relative Vc mask must contain boolean or binary values")
    mask = mask.astype(bool)
    vc_ref = capillary_blood_volume_reference(age=age, sex=sex, height=height)
    vc_rel_map = np.zeros_like(vc_map, dtype=float)
    vc_rel_map[mask] = relative_capillary_blood_volume(vc_map[mask], vc_ref)
    return vc_rel_map, vc_ref


def capillary_blood_volume(
    alveolar_volume: float,
    rbc_mean: float | np.ndarray,
    hemoglobin: float,
    excitation_ppm: float,
) -> float | np.ndarray:
    """Estimate absolute Vc in mL using the supplied manuscript equation.

    alveolar_volume is in L; hemoglobin is in g/dL. rbc_mean is the
    mean RBC/gas ratio over the ventilated mask, or an array of voxel-wise
    RBC/gas ratios. Array shape is preserved; scalar input returns a float.
    The 208 ppm mean is converted locally to the 218 ppm scale. Frequency
    windows match the pipeline's reference-data selection.
    Missing Hb (including the config's zero placeholder) uses the reference
    Hb of 14, so its multiplicative factor is one. 
    """
    va, ppm = float(alveolar_volume), float(excitation_ppm)
    rbc = np.asarray(rbc_mean, dtype=float)
    if hemoglobin is None or (
        isinstance(hemoglobin, str)
        and hemoglobin.strip().lower() in {"", "na", "n/a", "none", "nan"}
    ):
        hb = constants.HbCorrection.HB_REF
    else:
        hb = float(hemoglobin)
        if hb == 0 or math.isnan(hb):
            hb = constants.HbCorrection.HB_REF
    if not all(math.isfinite(value) for value in (va, hb, ppm)) or not np.all(np.isfinite(rbc)):
        raise ValueError("Vc inputs must be finite numbers")
    if va < 0 or np.any(rbc < 0) or hb <= 0:
        raise ValueError("Vc requires nonnegative VA/RBC and positive Hb when supplied")
    if 206 <= ppm <= 210:
        rbc = rbc * constants.VC_RBC_208_TO_218
    elif not 216 <= ppm <= 220:
        raise ValueError("Vc requires a 208 or 218 ppm excitation")

    vc = (
        constants.VC_COEFFICIENT
        * va
        * (constants.HbCorrection.HB_REF / hb)
        * (rbc / constants.RBC_REF)
    )
    if not np.all(np.isfinite(vc)):
        raise ValueError("Vc result is not finite")
    return float(vc) if np.ndim(vc) == 0 else vc


def capillary_blood_volume_reference(age: float, sex: str, height: float) -> float:
    """Return demographic Vc reference in mL; age is years and height is cm.
     Invalid or nonpositive references cannot serve as a denominator and raise ValueError.
    """
    age, height = float(age), float(height)
    if not all(math.isfinite(value) and value > 0 for value in (age, height)):
        raise ValueError("Vc reference requires positive finite age and height")
    if not isinstance(sex, str):
        raise ValueError("Vc reference requires sex M or F")
    sex = sex.strip().upper()
    if sex in {"M", "MALE"}:
        intercept, height_coefficient, age_squared_coefficient = constants.VcReference.MALE
    elif sex in {"F", "FEMALE"}:
        intercept, height_coefficient, age_squared_coefficient = constants.VcReference.FEMALE
    else:
        raise ValueError("Vc reference requires sex M or F")
    vc_ref = intercept + height_coefficient * height - age_squared_coefficient * age**2
    if not math.isfinite(vc_ref) or vc_ref <= 0:
        raise ValueError("Demographic Vc reference is nonpositive or not finite")
    return vc_ref


def relative_capillary_blood_volume(
    vc: float | np.ndarray, vc_ref: float
) -> float | np.ndarray:
    """Return scalar or array vc/vc_ref; 1.0 is 100% predicted.

    The demographic reference is scalar. Array shape is preserved.
    """
    vc, vc_ref = np.asarray(vc, dtype=float), float(vc_ref)
    if not np.all(np.isfinite(vc)) or not math.isfinite(vc_ref) or np.any(vc < 0) or vc_ref <= 0:
        raise ValueError("Relative Vc requires nonnegative Vc and positive finite reference")
    vc_rel = vc / vc_ref
    if not np.all(np.isfinite(vc_rel)):
        raise ValueError("Relative Vc result is not finite")
    return float(vc_rel) if np.ndim(vc_rel) == 0 else vc_rel


def alveolar_volume(image: np.ndarray, mask: np.ndarray, fov: float) -> float:
    """Get the alveolar volume of the image.

    Reference: https://journals.physiology.org/doi/epdf/10.1152/japplphysiol.00702.2020
    Args:
        image: np.ndarray. The binned ventilation image.
        mask: np.ndarray. thoracic cavity mask.
        fov: float. field of view in cm.
    Returns:
        Alveolar volume in L.
    """
    kv = constants.K_V
    vv = inflation_volume(mask, fov) * (
        1.0 - bin_percentage(image, np.asarray([1]), mask) / 100
    )
    va = kv * vv
    return va


def kco(
    image_membrane: np.ndarray,
    image_rbc: np.ndarray,
    mask: np.ndarray,
    frequency: float,
    membrane_mean: float = constants.MEM_REF * 100,
    rbc_mean: float = constants.RBC_REF * 100,
) -> float:
    """Get the KCO of the image.

    Reference: https://journals.physiology.org/doi/epdf/10.1152/japplphysiol.00702.2020
    Args:
        image_membrane: np.ndarray. The membrane image.
        img_rbc: np.ndarray. The RBC image.
        mask: np.ndarray. mask of non-VDP region.
        membrane_mean: float. The mean membrane in healthy subjects.
        rbc_mean: float. The mean RBC in healthy subjects.
        K_M: membrane coefficient
        K_R: rbc coefficient
    """
    if 206 <= frequency <= 210:
        mem = mean(image_membrane, mask) * 0.918
        rbc = mean(image_rbc, mask) * 1.031
    else:
        mem = mean(image_membrane, mask)
        rbc = mean(image_rbc, mask)

    membrane_rel = mem / membrane_mean  # relative mean membrane
    rbc_rel = rbc / rbc_mean  # relative mean RBC
    membrane_rel = 1.0 / membrane_rel if membrane_rel > 1 else membrane_rel
    kco_v = 1 / (
        1 / (constants.K_M * membrane_rel) + 1 / (constants.K_R * rbc_rel)
    )
    return kco_v


def rdp_ba(
    image_rbc_binned: np.ndarray,
    mask: np.ndarray,
) -> float:
    """
    Compute the RBC defect bias from apical (top) to basilar (bottom) regions across both lungs.

    This metric (ΔRDP_BA) is designed to quantify how RBC defects are distributed spatially
    from the top to the bottom of the lungs using binarized RBC images (bin 1 or 2 indicates RBC defect).
    It focuses only on the middle 40%-80% of valid axial slices to avoid extreme slices with noisy segmentation.

    Args:
        image_rbc_binned (np.ndarray): 3D array (height x width x slices) where voxel values are binned RBC signal.
                                       Bin 1 and 2 represent RBC defects.
        mask (np.ndarray): 3D binary mask (same shape as image_rbc_binned) defining the lung region of interest.

    Returns:
        float: ΔRDP_BA value — a scalar representing the RBC defect bias towards the basilar region.
               Positive values indicate higher RBC defect in the lower lung; negative indicates upper bias.
    """
    data_images = image_rbc_binned

    # number of split
    ns = 3

    total_mean = []
    valid_slices = []  # Store indices where mask is non-zero
    lung_area = []  # store lung‐mask area for each valid slice

    for ij in range(mask.shape[2]):
        mask_current = ndimage.rotate(mask[:, :, ij], 0)
        a = np.sum(mask_current)
        if a > 0:
            valid_slices.append(ij)
            lung_area.append(a)

    if valid_slices:
        lung_area = np.array(lung_area)
        cumsum = np.cumsum(lung_area)
        total = cumsum[-1]
        lower_idx = np.searchsorted(cumsum, 0.25 * total)
        upper_idx = np.searchsorted(cumsum, 0.85 * total)
        selected_slices = valid_slices[lower_idx:upper_idx]
    else:
        selected_slices = []

    for ij in selected_slices:
        bar2gas_current = ndimage.rotate(image_rbc_binned[:, :, ij], 0)
        mask_current = ndimage.rotate(mask[:, :, ij], 0)

        mask_current = mask_current.astype(np.uint8)

        output = cv2.connectedComponentsWithStats(mask_current, 4)

        num_labels = output[0]
        labels_im = output[1]
        stats = output[2]
        centroid = output[3]

        if num_labels <= 2:
            continue

        area = stats[:, 4]
        # Delete the background label.
        area = area[1:]

        # Choose the label with largest and second largest except background
        index_label = (
            np.array(heapq.nlargest(2, range(len(area)), key=area.__getitem__)) + 1
        )

        # Find which is left or right
        index_1 = index_label[0]
        index_2 = index_label[1]
        if centroid[index_1, 0] < centroid[index_2, 0]:
            left_label = index_1
            right_label = index_2
        else:
            left_label = index_2
            right_label = index_1

        top_left = stats[left_label, 1]
        height_left = stats[left_label, 3]

        top_right = stats[right_label, 1]
        height_right = stats[right_label, 3]

        [m, n] = mask_current.shape
        # Initialize sum_all and num_all correctly
        sum_all = np.zeros(ns * 2)
        num_all = np.zeros(ns * 2)

        # Create ns equally spaced intervals for splitting
        split_indices_left = np.linspace(
            top_left, top_left + height_left, ns + 1, dtype=int
        )
        split_indices_right = np.linspace(
            top_right, top_right + height_right, ns + 1, dtype=int
        )

        for i in range(m):
            for j in range(n):
                if labels_im[i, j] == left_label:
                    for nlf in range(ns):
                        lower_l_left, upper_l_left = (
                            split_indices_left[nlf],
                            split_indices_left[nlf + 1],
                        )
                        if lower_l_left <= i < upper_l_left:
                            if data_images[i, j, ij] in [1, 2]:
                                num_all[nlf] += data_images[i, j, ij]
                            sum_all[nlf] += data_images[i, j, ij]

                elif labels_im[i, j] == right_label:
                    for nlf in range(ns):
                        lower_l_right, upper_l_right = (
                            split_indices_right[nlf],
                            split_indices_right[nlf + 1],
                        )
                        if lower_l_right <= i < upper_l_right:
                            if data_images[i, j, ij] in [1, 2]:
                                num_all[nlf + ns] += data_images[i, j, ij]
                            sum_all[nlf + ns] += data_images[i, j, ij]

        mean = []
        for nlf in range(ns * 2):
            if sum_all[nlf] != 0:
                mean.append(num_all[nlf] / sum_all[nlf])
            else:
                mean.append(np.nan)

        total_mean.append(mean)
    total_mean=np.array(total_mean)
    total_mean=np.nanmean(total_mean,axis=0)
    if np.any(np.isnan(total_mean)):
        return 0
    bottom = total_mean[2]+total_mean[5]
    top = total_mean[0]+total_mean[1]+total_mean[3]+total_mean[4]
    b_t = (bottom - top/2) / 2 * 100
    return b_t


def relative_vc_map(
    age: int,
    sex: str,
    height: float,
    rbc_img: np.ndarray,
    rbc_ref: float,
    alveolar_volume: float,
    hemoglobin: float,
):
    """Get a map of the voxel-wise relative capillary blood volume.

    Args:
        age (int): age of the subject in years.
        sex (str): F if female, M if male
        height (float): height of subject in cm
        rbc_img: np.ndarray. RBC image normalized to gas image
        rbc_ref (float): reference mean for rbc/gas image.
        alveolar_volume (float): measured subject alveolar volume in L.
        hemoglobin (float): subject hemoglobin concentration in g/dL.
    """

    alveolar_volume_ref = GLI_volume(
        age,
        sex,
        height,
        volume_type="va",
    )
    VA = np.divide(alveolar_volume, alveolar_volume_ref)
    if hemoglobin > 0.0:
        HB = np.divide(hemoglobin, constants.HbCorrection.HB_REF)
    else:
        HB = 1.0
    RBC = np.divide(rbc_img, rbc_ref)

    return VA * HB * RBC


def rbcm_ref(age: int, sex: str) -> float:
    sex_num = 0
    if sex == "M":
        sex_num = 1 
    rbcm = 0.6476 - 0.00443 * age + 0.1202 * sex_num
    return rbcm
