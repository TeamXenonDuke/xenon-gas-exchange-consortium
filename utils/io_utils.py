"""Import and export util functions."""

import os
import sys

sys.path.append("..")
import csv
import glob
import shutil
from typing import Any, Dict, List, Optional, Tuple
import ants
import ismrmrd
import mapvbvd
import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import scipy.io as sio
import logging
import ml_collections
from ml_collections import config_dict

from utils import constants, img_utils, mrd_utils, twix_utils


def import_np(path: str) -> np.ndarray:
    """Import npy file to np.ndarray.

    Args:
        path: str file path of npy file
    Returns:
        np.ndarray loaded from npy file
    """
    return np.load(path)


def import_nii(path: str) -> np.ndarray:
    """Import image as np.ndarray.

    Args:
        path: str file path of nifti file
    Returns:
        np.ndarray loaded from nifti file
    """
    return nib.load(path).get_fdata()


def import_mat(path: str) -> Dict[str, Any]:
    """Import  matlab file as dictionary.

    Args:
        path: str file path of matlab file
    Returns:
        dictionary loaded from matlab file
    """
    return sio.loadmat(path)


def import_matstruct_to_dict(struct: np.ndarray) -> Dict[str, Any]:
    """Import matlab  as dictionary.

    Args:
        path: str file path of matlab file
    Returns:
        dictionary loaded from matlab file
    """
    out_dict = {}

    for field in struct.dtype.names:
        value = struct[field].flatten()[0]
        if isinstance(value[0], str):
            # strings
            out_dict[field] = str(value[0])
        elif len(value) == 1:
            # numbers
            out_dict[field] = value[0][0]
        else:
            # arrays
            out_dict[field] = np.asarray(value)
    return out_dict


def get_dyn_twix_files(path: str) -> str:
    """Get list of dynamic spectroscopy twix files.

    Args:
        path: str directory path of twix files
    Returns:
        str file path of twix file
    """
    try:
        return (
            glob.glob(os.path.join(path, "**cali**.dat"))
            + glob.glob(os.path.join(path, "**dynamic**.dat"))
            + glob.glob(os.path.join(path, "**Dynamic**.dat"))
            + glob.glob(os.path.join(path, "**dyn**.dat"))
        )[0]
    except:
        raise ValueError("Can't find twix file in path.")


def get_dis_twix_files(path: str) -> str:
    """Get list of gas exchange twix files.

    Args:
        path: str directory path of twix files
    Returns:
        str file path of twix file
    """
    try:
        return (
            glob.glob(os.path.join(path, "**dixon***.dat"))
            + glob.glob(os.path.join(path, "**Dixon***.dat"))
        )[0]
    except:
        raise ValueError("Can't find twix file in path.")


def get_ute_twix_files(path: str) -> str:
    """Get list of UTE twix files.

    Args:
        path: str directory path of twix files
    Returns:
        str file path of twix file
    """
    try:
        return (
            glob.glob(os.path.join(path, "**1H***.dat"))
            + glob.glob(os.path.join(path, "**BHUTE***.dat"))
            + glob.glob(os.path.join(path, "**ute***.dat"))
            + glob.glob(os.path.join(path, "**h_radial***.dat"))
        )[0]
    except:
        raise ValueError("Can't find twix file in path.")


def get_dyn_mrd_files(path: str) -> str:
    """Get list of dynamic spectroscopy MRD files.

    Args:
        path: str directory path of MRD files
    Returns:
        str file path of MRD file
    """
    try:
        return (
            glob.glob(os.path.join(path, "**Calibration***.h5"))
            + glob.glob(os.path.join(path, "**calibration***.h5"))
            + glob.glob(os.path.join(path, "**Calibration***.mrd"))
            + glob.glob(os.path.join(path, "**calibration***.mrd"))
        )[0]
    except:
        raise ValueError("Can't find MRD file in path.")


def get_dis_mrd_files(path: str) -> str:
    """Get list of gas exchange MRD files.

    Args:
        path: str directory path of MRD files
    Returns:
        str file path of MRD file
    """
    try:
        return (
            glob.glob(os.path.join(path, "**dixon***.h5"))
            + glob.glob(os.path.join(path, "**dixon***.mrd"))
        )[0]
    except:
        raise ValueError("Can't find MRD file in path.")


def get_ute_mrd_files(path: str) -> str:
    """Get list of proton MRD files.

    Args:
        path (str): directory path of MRD files
    Returns:
        str file path of MRD file
    """
    try:
        return (
            glob.glob(os.path.join(path, "**proton***.h5"))
            + glob.glob(os.path.join(path, "**proton***.mrd"))
        )[0]
    except:
        raise ValueError("Can't find MRD file in path.")


def get_mat_file(path: str) -> str:
    """Get list of mat file of reconstructed images.

    Args:
        path: str directory path of mat file.
    Returns:
        str file path of mat file
    """
    try:
        return (glob.glob(os.path.join(path, "**.mat")))[0]
    except:
        raise ValueError("Can't find mat file in path.")


def read_dyn_twix(path: str) -> Dict[str, Any]:
    """Read dynamic spectroscopy twix file.

    Args:
        path: str file path of twix file
    Returns: dictionary containing data and metadata extracted from the twix file.
    This includes:
        1. scan date in MM-DD-YYY format.
        2. dwell time in seconds.
        3. TR in seconds.
        4. Center frequency in MHz.
        5. excitation frequency in ppm.
        6. dissolved phase FIDs in format (n_points, n_projections).
    """
    try:
        twix_obj = mapvbvd.mapVBVD(path)
    except:
        raise ValueError("Invalid twix file.")
    twix_obj.image.squeeze = True
    twix_obj.image.flagIgnoreSeg = True
    twix_obj.image.flagRemoveOS = False

    # Get scan information
    sample_time = twix_utils.get_sample_time(twix_obj=twix_obj)
    fids_dis = twix_utils.get_dyn_fids(twix_obj)
    xe_center_frequency = twix_utils.get_center_freq(twix_obj=twix_obj)
    xe_dissolved_offset_frequency = twix_utils.get_excitation_freq(twix_obj=twix_obj)
    scan_date = twix_utils.get_scan_date(twix_obj=twix_obj)
    tr = twix_utils.get_TR(twix_obj=twix_obj)

    return {
        constants.IOFields.SAMPLE_TIME.value: sample_time,
        constants.IOFields.FIDS_DIS.value: fids_dis,
        constants.IOFields.XE_CENTER_FREQUENCY.value: xe_center_frequency,
        constants.IOFields.XE_DISSOLVED_OFFSET_FREQUENCY.value: xe_dissolved_offset_frequency,
        constants.IOFields.SCAN_DATE.value: scan_date,
        constants.IOFields.TR.value: tr,
    }


def read_dis_twix(
    path: str, config: Optional[ml_collections.ConfigDict] = None
) -> Dict[str, Any]:
    """Read 1-point dixon disssolved phase imaging twix file.

    Args:
        path: str file path of twix file
    Returns: dictionary containing data and metadata extracted from the twix file.
    This includes:
        - Age: Patient age as a float.
        - Sex: Patient sex as a string ("M" or "F").
        - Height: Patient height in centimeters as a float.
        - dwell time in seconds.
        - flip angle applied to dissolved phase in degrees.
        - flip angle applied to gas phase in degrees.
        - dissolved phase FIDs in format (n_projections, n_points).
        - gas phase FIDs in format (n_projections, n_points).
        - field of view in cm.
        - center frequency in MHz.
        - excitation frequency in ppm.
        - gradient delay (x, y, z) in microseconds.
        - number of frames (projections) used to calculate trajectory.
        - number of projections to skip at the beginning of the scan.
        - number of projections to skip at the end of the scan.
        - orientation of the scan.
        - protocol name
        - ramp time in microseconds.
        - scan date in YYYY-MM-DD format.
        - software version
        - TE90 in seconds.
        - TR in seconds.
    """
    try:
        twix_obj = mapvbvd.mapVBVD(path)
    except:
        raise ValueError("Invalid twix file.")
    twix_obj.image.squeeze = True
    twix_obj.image.flagIgnoreSeg = True
    twix_obj.image.flagRemoveOS = False

    data_dict = twix_utils.get_gx_data(twix_obj=twix_obj)
    filename = os.path.basename(path)

    if (
        config is None
        or config.del_x is constants.NONE
        or config.del_y is constants.NONE
        or config.del_z is constants.NONE
    ):  # type: ignore
        logging.error("Gradient delay is not properly set in the config file")

    if (
        config is not None
        and hasattr(config.recon, "ramp_time")
        and config.recon.ramp_time is not constants.NONE
    ):
        ramp_time = config.recon.ramp_time
    else:
        ramp_time = twix_utils.get_ramp_time(twix_obj)

    return {
        constants.IOFields.AGE.value: twix_utils.get_patient_age(twix_obj),
        constants.IOFields.SEX.value: twix_utils.get_patient_sex(twix_obj),
        constants.IOFields.HEIGHT.value: twix_utils.get_patient_height(twix_obj),
        constants.IOFields.WEIGHT.value: twix_utils.get_patient_weight(twix_obj),
        constants.IOFields.SAMPLE_TIME.value: twix_utils.get_sample_time(twix_obj),
        constants.IOFields.FA_DIS.value: twix_utils.get_flipangle_dissolved(twix_obj),
        constants.IOFields.FA_GAS.value: twix_utils.get_flipangle_gas(twix_obj),
        constants.IOFields.FIELD_STRENGTH.value: twix_utils.get_field_strength(twix_obj),
        constants.IOFields.FIDS.value: data_dict[constants.IOFields.FIDS.value],
        constants.IOFields.FIDS_DIS.value: data_dict[constants.IOFields.FIDS_DIS.value],
        constants.IOFields.FIDS_GAS.value: data_dict[constants.IOFields.FIDS_GAS.value],
        constants.IOFields.FOV.value: twix_utils.get_FOV(twix_obj),
        constants.IOFields.XE_CENTER_FREQUENCY.value: twix_utils.get_center_freq(twix_obj),
        constants.IOFields.XE_DISSOLVED_OFFSET_FREQUENCY.value: twix_utils.get_excitation_freq(
            twix_obj
        ),
        constants.IOFields.GRAD_DELAY_X.value: config.del_x,
        constants.IOFields.GRAD_DELAY_Y.value: config.del_y,
        constants.IOFields.GRAD_DELAY_Z.value: config.del_z,
        constants.IOFields.INSTITUTION.value: twix_utils.get_institution_name(twix_obj),
        constants.IOFields.SYSTEM_VENDOR.value: twix_utils.get_system_vendor(twix_obj),
        constants.IOFields.N_FRAMES.value: data_dict[constants.IOFields.N_FRAMES.value],
        constants.IOFields.N_SKIP_END.value: data_dict[constants.IOFields.N_SKIP_END.value],
        constants.IOFields.N_SKIP_START.value: data_dict[constants.IOFields.N_SKIP_START.value],
        constants.IOFields.ORIENTATION.value: twix_utils.get_orientation(twix_obj),
        constants.IOFields.PROTOCOL_NAME.value: twix_utils.get_protocol_name(twix_obj),
        constants.IOFields.RAMP_TIME.value: ramp_time,
        constants.IOFields.REMOVEOS.value: twix_utils.get_flag_removeOS(twix_obj),
        constants.IOFields.SCAN_DATE.value: twix_utils.get_scan_date(twix_obj),
        constants.IOFields.SOFTWARE_VERSION.value: twix_utils.get_software_version(twix_obj),
        constants.IOFields.TE90.value: twix_utils.get_TE90(twix_obj),
        constants.IOFields.TR.value: twix_utils.get_TR_dissolved(twix_obj),
        constants.IOFields.BANDWIDTH.value: twix_utils.get_bandwidth(
            twix_obj, data_dict, filename
        ),
        constants.IOFields.PREP_PULSES.value: "false",
    }


def read_ute_twix(
    path: str, config: Optional[ml_collections.ConfigDict] = None
) -> Dict[str, Any]:
    """Read proton ute imaging twix file.

    Args:
        path: str file path of twix file
    Returns: dictionary containing data and metadata extracted from the twix file.
    This includes:
        - dwell time in seconds
        - UTE FIDs
        - Institution at which data was acquired
        - System vendor on which data was acquired
        - Ramp time in microseconds
        - Gradient delays (x, y, z) in microseconds
        - number of projections to skip at the beginning of the scan
        - number of projections to skip at the end of the scan
        - number of frames used to calculate trajectory
        - orientation of the scan
    """
    try:
        twix_obj = mapvbvd.mapVBVD(path)
    except:
        raise ValueError("Invalid twix file.")
    try:
        twix_obj.image.squeeze = True
    except:
        # this is old data, need to get the 2nd element
        twix_obj = twix_obj[1]
    try:
        twix_obj.image.squeeze = True
        twix_obj.image.flagIgnoreSeg = True
        twix_obj.image.flagRemoveOS = False
    except:
        raise ValueError("Cannot get data from twix object.")
    data_dict = twix_utils.get_ute_data(twix_obj=twix_obj)

    if (
        config is None
        or config.del_x is constants.NONE
        or config.del_y is constants.NONE
        or config.del_z is constants.NONE
    ):  # type: ignore
        logging.error("Gradient delay is not properly set in the config file")

    return {
        constants.IOFields.SAMPLE_TIME.value: twix_utils.get_sample_time(twix_obj),
        constants.IOFields.FIDS.value: data_dict[constants.IOFields.FIDS.value],
        constants.IOFields.INSTITUTION.value: twix_utils.get_institution_name(twix_obj),
        constants.IOFields.SYSTEM_VENDOR.value: twix_utils.get_system_vendor(twix_obj),
        constants.IOFields.RAMP_TIME.value: twix_utils.get_ramp_time(twix_obj),
        constants.IOFields.GRAD_DELAY_X.value: config.del_x,
        constants.IOFields.GRAD_DELAY_Y.value: config.del_y,
        constants.IOFields.GRAD_DELAY_Z.value: config.del_z,
        constants.IOFields.N_SKIP_END.value: data_dict[constants.IOFields.N_SKIP_END.value],
        constants.IOFields.N_SKIP_START.value: data_dict[constants.IOFields.N_SKIP_START.value],
        constants.IOFields.N_FRAMES.value: data_dict[constants.IOFields.N_FRAMES.value],
        constants.IOFields.ORIENTATION.value: twix_utils.get_orientation(twix_obj),
    }


def read_dyn_mrd(path: str) -> Dict[str, Any]:
    """Read dynamic spectroscopy MRD file.

    Args:
        path: str file path of MRD file
    Returns: dictionary containing data and metadata extracted from the MRD file.
    This includes:
        1. scan date in MM-DD-YYY format.
        2. dwell time in seconds.
        3. TR in seconds.
        4. Center frequency in MHz.
        5. excitation frequency in ppm.
        6. dissolved phase FIDs in format (n_points, n_projections).
    """
    try:
        dataset = ismrmrd.Dataset(path, "dataset", create_if_needed=False)
        header = ismrmrd.xsd.CreateFromDocument(dataset.read_xml_header())
    except:
        raise ValueError("Invalid mrd file.")
    # Get scan information
    sample_time = mrd_utils.get_sample_time(dataset=dataset)
    fids_dis = mrd_utils.get_dyn_fids(dataset=dataset)
    xe_center_frequency = mrd_utils.get_center_freq(header=header)
    xe_dissolved_offset_frequency = mrd_utils.get_excitation_freq(header=header)
    scan_date = mrd_utils.get_scan_date(header=header)
    tr = mrd_utils.get_TR(header=header)

    return {
        constants.IOFields.SAMPLE_TIME.value: sample_time,
        constants.IOFields.FIDS_DIS.value: fids_dis,
        constants.IOFields.XE_CENTER_FREQUENCY.value: xe_center_frequency,
        constants.IOFields.XE_DISSOLVED_OFFSET_FREQUENCY.value: xe_dissolved_offset_frequency,
        constants.IOFields.SCAN_DATE.value: scan_date,
        constants.IOFields.TR.value: tr,
    }


def read_dis_mrd(path: str) -> Dict[str, Any]:
    """Read 1-point dixon disssolved phase imaging mrd file.

    Args:
        path: str file path of mrd file
    Returns: dictionary containing data and metadata extracted from the mrd file.
    This includes:
        - Age: Patient age as a float.
        - Sex: Patient sex as a string ("M" or "F").
        - Height: Patient height in centimeters as a float.
        - dwell time in seconds.
        - flip angle applied to dissolved phase in degrees.
        - flip angle applied to gas phase in degrees.
        - dissolved phase FIDs in format (n_projections, n_points).
        - gas phase FIDs in format (n_projections, n_points).
        - field of view in cm.
        - center frequency in MHz.
        - excitation frequency in ppm.
        - gradient delay (x, y, z) in microseconds.
        - number of frames (projections) used to calculate trajectory.
        - number of projections to skip at the beginning of the scan.
        - number of projections to skip at the end of the scan.
        - orientation of the scan.
        - protocol name
        - ramp time in microseconds.
        - scan date in YYYY-MM-DD format.
        - software version
        - TE90 in seconds.
        - TR in seconds.
    """
    try:
        dataset = ismrmrd.Dataset(path, "dataset", create_if_needed=False)
        header = ismrmrd.xsd.CreateFromDocument(dataset.read_xml_header())
    except:
        raise ValueError("Invalid mrd file.")

    data_dict = mrd_utils.get_gx_data(dataset)
    return {
        constants.IOFields.AGE.value: mrd_utils.get_patient_age(header),
        constants.IOFields.SEX.value: mrd_utils.get_patient_sex(header),
        constants.IOFields.HEIGHT.value: mrd_utils.get_patient_height(header),
        constants.IOFields.WEIGHT.value: mrd_utils.get_patient_weight(header),
        constants.IOFields.BANDWIDTH.value: np.nan,
        constants.IOFields.SAMPLE_TIME.value: mrd_utils.get_sample_time_gas_exchange(dataset),
        constants.IOFields.FA_DIS.value: mrd_utils.get_flipangle_dissolved(header),
        constants.IOFields.FA_GAS.value: mrd_utils.get_flipangle_gas(header),
        constants.IOFields.FIDS.value: data_dict[constants.IOFields.FIDS.value],
        constants.IOFields.FIDS_DIS.value: data_dict[constants.IOFields.FIDS_DIS.value],
        constants.IOFields.FIDS_GAS.value: data_dict[constants.IOFields.FIDS_GAS.value],
        constants.IOFields.FIELD_STRENGTH.value: mrd_utils.get_field_strength(header),
        constants.IOFields.FOV.value: mrd_utils.get_FOV(header),
        constants.IOFields.XE_CENTER_FREQUENCY.value: mrd_utils.get_center_freq(header),
        constants.IOFields.XE_DISSOLVED_OFFSET_FREQUENCY.value: mrd_utils.get_excitation_freq(
            header
        ),
        constants.IOFields.GRAD_DELAY_X.value: np.nan,
        constants.IOFields.GRAD_DELAY_Y.value: np.nan,
        constants.IOFields.GRAD_DELAY_Z.value: np.nan,
        constants.IOFields.INSTITUTION.value: mrd_utils.get_institution_name(header),
        constants.IOFields.SYSTEM_VENDOR.value: mrd_utils.get_system_vendor(header),
        constants.IOFields.ORIENTATION.value: mrd_utils.get_orientation(header),
        constants.IOFields.PROTOCOL_NAME.value: mrd_utils.get_protocol_name(header),
        constants.IOFields.RAMP_TIME.value: mrd_utils.get_ramp_time(header),
        constants.IOFields.REMOVEOS.value: False,
        constants.IOFields.SCAN_DATE.value: mrd_utils.get_scan_date(header),
        constants.IOFields.SOFTWARE_VERSION.value: "NA",
        constants.IOFields.TE90.value: mrd_utils.get_TE90(header),
        constants.IOFields.TR.value: mrd_utils.get_TR_dissolved(header),
        constants.IOFields.TRAJ.value: data_dict[constants.IOFields.TRAJ.value],
        constants.IOFields.PREP_PULSES.value: mrd_utils.get_prep_pulses(header),
    }


def read_ute_mrd(path: str) -> Dict[str, Any]:
    """Read proton MRD file.

    Args:
        path (str): file path of mrd file
    Returns: dictionary containing data and metadata extracted from the mrd file.
    This includes:
        TODO
    """
    try:
        dataset = ismrmrd.Dataset(path, "dataset", create_if_needed=False)
        header = ismrmrd.xsd.CreateFromDocument(dataset.read_xml_header())
    except:
        raise ValueError("Invalid mrd file.")

    data_dict = mrd_utils.get_ute_data(dataset)
    return {
        constants.IOFields.SAMPLE_TIME.value: mrd_utils.get_sample_time(dataset),
        constants.IOFields.FIDS.value: data_dict[constants.IOFields.FIDS.value],
        constants.IOFields.ORIENTATION.value: mrd_utils.get_orientation(header),
        constants.IOFields.SYSTEM_VENDOR.value: mrd_utils.get_system_vendor(header),
        constants.IOFields.RAMP_TIME.value: mrd_utils.get_ramp_time(header),
        constants.IOFields.GRAD_DELAY_X.value: np.nan,
        constants.IOFields.GRAD_DELAY_Y.value: np.nan,
        constants.IOFields.GRAD_DELAY_Z.value: np.nan,
        constants.IOFields.TRAJ.value: data_dict[constants.IOFields.TRAJ.value],
    }


def read_dicom(path: str, shape_gas: Tuple[int, int, int], fov_gas: float) -> np.ndarray:
    """Read in DICOM proton image and resample it onto the gas image grid.

    Args:
        path (str): path to DICOM proton image
        shape_gas (tuple[int, int, int]): size of Dixon gas image
        fov_gas (float): field of view of the gas image in cm

    Returns:
        np.ndarray: numpy array from DICOM image resampled.
    """
    slices = [pydicom.dcmread(os.path.join(path, f)) for f in os.listdir(path) if not f.startswith(".")]

    # get orientation
    row_dir = np.array(slices[0].ImageOrientationPatient[:3], dtype=float)
    col_dir = np.array(slices[0].ImageOrientationPatient[3:], dtype=float)
    normal = np.cross(row_dir, col_dir)
    
    # order slices by position along the slice direction (InstanceNumber order varies by scanner)
    slices.sort(key=lambda ds: np.dot(normal, np.array(ds.ImagePositionPatient, dtype=float)))
    image = np.stack([ds.pixel_array for ds in slices], axis=-1).astype("float64")
    
    first = np.array(slices[0].ImagePositionPatient, dtype=float)
    spacing_proton = np.array([float(slices[0].PixelSpacing[0]), float(slices[0].PixelSpacing[1]),
                               np.dot(normal, np.array(slices[1].ImagePositionPatient, dtype=float) - first)])
    direction_proton = np.column_stack([col_dir, row_dir, normal])
    proton = ants.from_numpy(image, origin=tuple(first), spacing=tuple(spacing_proton), direction=direction_proton)
    
    # gas grid in the pipeline's orientation, centred on the proton image
    direction_gas = np.column_stack([[0, 0, -1], [1, 0, 0], [0, 1, 0]]).astype(float)
    spacing_gas = 10 * fov_gas / shape_gas[0]  # fov_gas is in cm
    center = first + direction_proton @ ((np.array(image.shape) - 1) * spacing_proton / 2)
    origin_gas = center - direction_gas @ ((np.array(shape_gas) - 1) * spacing_gas / 2)
    gas_grid = ants.from_numpy(np.zeros(shape_gas), origin=tuple(origin_gas),
                               spacing=(spacing_gas,) * 3, direction=direction_gas)
    
    return ants.resample_image_to_target(proton, gas_grid, interp_type="linear").numpy().astype("float64")


def export_nii(image: np.ndarray, path: str, fov: Optional[float] = None):
    """Export image as nifti file.

    Args:
        image: np.ndarray 3D image to be exported
        path: str file path of nifti file
        fov: float field of view in cm
    """
    nii_imge = nib.Nifti1Image(image, np.eye(4))
    if fov:
        nii_imge.header["pixdim"][1:4] = [
            fov / np.shape(image)[0] / 10,
            fov / np.shape(image)[0] / 10,
            fov / np.shape(image)[0] / 10,
        ]
    nib.save(nii_imge, path)


def export_nii_4d(image, path, fov=None):
    """Export 4d image image as nifti file.

    Args:
        image: np.ndarray 4D image to be exported of shape (x,y,z,3)
        path: str file path of nifti file
        fov: float field of view in cm
    """
    # Scale values and clip to ensure they stay in the [0, 255] range
    color = np.copy(image) * 255
    color = np.clip(color, 0, 255).astype("uint8")

    # some fancy and tricky re-arrange
    color = np.transpose(color, [2, 3, 0, 1])
    cline = np.reshape(color, (1, np.size(color)))
    color = np.reshape(cline, np.shape(image), order="A")
    color = np.transpose(color, [2, 1, 0, 3])
    # stake the RGB channels
    shape_3d = image.shape[0:3]
    rgb_dtype = np.dtype([("R", "u1"), ("G", "u1"), ("B", "u1")])
    nii_data = (
        color.copy().view(dtype=rgb_dtype).reshape(shape_3d)
    )  # copy used to force fresh internal structure

    # write voxel dimensions to nifti header if available
    nii_imge = nib.Nifti1Image(nii_data, np.eye(4))
    if fov:
        nii_imge.header["pixdim"][1:4] = [
            fov / np.shape(image)[0] / 10,
            fov / np.shape(image)[0] / 10,
            fov / np.shape(image)[0] / 10,
        ]
    nib.save(nii_imge, path)


def export_subject_mat(subject: object, path: str):
    """Export select subject instance variables to mat file.

    Args:
        subject: subject instance
        path: str file path of mat file
    """
    sio.savemat(path, vars(subject), long_field_names=True)


def export_np(arr: np.ndarray, path: str):
    """Export numpy array to npy file.

    Args:
        arr: np.ndarray array to be exported
        path: str file path of npy file
    """
    np.save(path, arr)


def export_subject_csv(dict_stats: Dict[str, Any], path: str, overwrite=False):
    """Export statistics to running csv file.

    Uses the csv.DictWriter class to write a csv file. First, checks if the csv
    file exists and the header has been written. If not, writes the header. Then,
    writes to a new file or new row of data in existing file.

    Args:
        dict_stats (dict): dictionary containing statistics to be exported
        path (str): file path of csv file
        overwrite (bool): if True, overwrite existing csv file
    """
    header = dict_stats.keys()
    if overwrite or (not os.path.exists(path)):
        with open(path, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=header)
            writer.writeheader()
            writer.writerow(dict_stats)
    else:
        with open(path, "a", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=header)
            writer.writerow(dict_stats)


def export_config_to_json(config: config_dict, path: str) -> None:
    """
    Save a dictionary to a JSON file.

    Args:
    - data (ml_collections.ConfigDict): The config dictionary to save.
    - path (str): The name of the file to save the dictionary to.

    Returns:
    - None
    """
    with open(path, "w") as f:
        f.write(config.to_json_best_effort(indent=4))


def move_files(source_paths: list, destination_path: str) -> None:
    """Move files to a new directory.

    If target directory does not exist, it is created.
    Args:
        source_paths (list): list of paths of files to move
        destination_path (str): path to move files to
    """
    # if target directory doesn't exist, create it
    if not os.path.exists(destination_path):
        os.makedirs(destination_path)
    # move files to target directory
    for path in source_paths:
        fname = os.path.basename(path)
        if os.path.isfile(path):
            shutil.move(path, os.path.join(destination_path, fname))


def check_real_number(input_data):
    input_data = np.asarray(input_data).squeeze()  # allow scalar or 1-element array
    return input_data.shape == () and np.isreal(input_data) and np.isfinite(input_data)
