"""Make reports."""

import os
import sys
from typing import Any, Dict
import numbers

import numpy as np
from weasyprint import HTML
from pathlib import Path
import PyPDF2
from git.repo import Repo

sys.path.append("..")
from utils import constants


def get_git_branch() -> str:
    """Get the current git branch.

    Returns:
        str: current git branch and short commit hash,
             if not in git repo, return "unknown"
    """
    try:
        repo = Repo("./")
        commit_hash_short = repo.head.commit.hexsha[:7]
        branch = repo.active_branch.name
        return f"{branch}@{commit_hash_short}"
    except Exception:
        return "unknown"


def format_dict(dict_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Format dictionary for report.

    Rounds values to specified decimal places. If unspecified, rounds to 2 places.
    Args:
        dict_stats (Dict[str, Any]): dictionary of statistics
    Returns:
        Dict[str, Any]: formatted dictionary
    """
    # list of variables to round to 0 decimal places
    list_round_0 = [
        constants.StatsIOFields.VENT_DEFECT_PCT.value,
        constants.StatsIOFields.VENT_LOW_PCT.value,
        constants.StatsIOFields.VENT_HIGH_PCT.value,
        constants.StatsIOFields.RBC_DEFECT_PCT.value,
        constants.StatsIOFields.RBC_LOW_PCT.value,
        constants.StatsIOFields.RBC_HIGH_PCT.value,
        constants.StatsIOFields.MEMBRANE_DEFECT_PCT.value,
        constants.StatsIOFields.MEMBRANE_LOW_PCT.value,
        constants.StatsIOFields.MEMBRANE_HIGH_PCT.value,
    ]
    # list of variables to round to 1 decimal places
    list_round_1 = [
        constants.StatsIOFields.MEMBRANE_SNR.value,
        constants.StatsIOFields.RBC_SNR.value,
        constants.StatsIOFields.VENT_SNR.value,
        constants.StatsIOFields.OSC_DEFECT_PCT.value,
        constants.StatsIOFields.OSC_LOW_PCT.value,
        constants.StatsIOFields.OSC_DEFECTLOW_PCT.value,
        constants.StatsIOFields.OSC_HIGH_PCT.value,
        constants.StatsIOFields.OSC_MEAN.value,
        constants.StatsIOFields.OSC_NEGATIVE_PCT.value,
        constants.StatsIOFields.RBC_HIGH_SNR.value,
        constants.StatsIOFields.RBC_LOW_SNR.value,
        constants.StatsIOFields.DISSOLVED_SNR.value,
        constants.StatsIOFields.OSC_DEFECT_PCT_CORR.value,
        constants.StatsIOFields.OSC_LOW_PCT_CORR.value,
        constants.StatsIOFields.OSC_DEFECTLOW_PCT_CORR.value,
        constants.StatsIOFields.OSC_HIGH_PCT_CORR.value,
        constants.StatsIOFields.OSC_MEAN_CORR.value,
        constants.StatsIOFields.OSC_NEGATIVE_PCT_CORR.value,
    ]
    # list of variables to round to 3 decimal places
    list_round_3 = [constants.StatsIOFields.RBC_M_RATIO.value]
    # list of variables to output to multiply by 100 for readabiltiy
    list_mult_100 = [
        constants.StatsIOFields.RBC_MEAN.value,
        constants.StatsIOFields.MEMBRANE_MEAN.value,
        constants.StatsIOFields.RBC_MEDIAN.value,
        constants.StatsIOFields.MEMBRANE_MEDIAN.value,
        constants.StatsIOFields.RBC_STDDEV.value,
        constants.StatsIOFields.MEMBRANE_STDDEV.value,
    ]

    for key in dict_stats.keys():
        if isinstance(dict_stats[key], float) and key in list_round_0:
            dict_stats[key] = int(np.round(dict_stats[key], 0))
        elif isinstance(dict_stats[key], float) and key in list_round_1:
            dict_stats[key] = np.round(dict_stats[key], 1)
        elif isinstance(dict_stats[key], float) and key in list_round_3:
            dict_stats[key] = np.round(dict_stats[key], 3)
        elif isinstance(dict_stats[key], float) and key in list_mult_100:
            dict_stats[key] = np.round(dict_stats[key] * 100, 2)
        elif isinstance(dict_stats[key], float) and (
            key not in list_round_3
            or key not in list_round_0
            or key not in list_mult_100
        ):
            dict_stats[key] = np.round(dict_stats[key], 2)

    return dict_stats


def clinical(dict_stats: Dict[str, Any], path: str):
    """Make clinical report with colormap images.

    First converts dictionary to html format. Then saves to path.
    Args:
        dict_stats (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    dict_stats = format_dict(dict_stats)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(current_path, os.pardir, "assets", "html", "clinical.html")
    )
    path_html = os.path.join("tmp", "clinical.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**dict_stats)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write html report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    HTML(string=html_content, base_url=str(project_root)).write_pdf(
        target=path,
        dpi=300,
    )


def grayscale(dict_stats: Dict[str, Any], path: str):
    """Make clinical report with grayscale images.

    First converts dictionary to html format. Then saves to path.
    Args:
        dict_stats (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    dict_stats = format_dict(dict_stats)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(current_path, os.pardir, "assets", "html", "grayscale.html")
    )
    path_html = os.path.join("tmp", "grayscale.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**dict_stats)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write html report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    HTML(string=html_content, base_url=str(project_root)).write_pdf(
        target=path,
        dpi=300,
    )


def grayscale_cor(dict_stats: Dict[str, Any], path: str):
    """Make clinical report with corrected grayscale images.

    First converts dictionary to html format. Then saves to path.
    Args:
        dict_stats (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    dict_stats = format_dict(dict_stats)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(current_path, os.pardir, "assets", "html", "grayscale_cor.html")
    )
    path_html = os.path.join("tmp", "grayscale_cor.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**dict_stats)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write html report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    HTML(string=html_content, base_url=str(project_root)).write_pdf(
        target=path,
        dpi=300,
    )


def intro(dict_info: Dict[str, Any], path: str):
    """Make info report.

    First converts dictionary to html format. Then saves to path.
    Args:
        dict_info (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    dict_info = format_dict(dict_info)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(current_path, os.pardir, "assets", "html", "intro.html")
    )
    path_html = os.path.join("tmp", "intro.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**dict_info)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write html to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    HTML(string=html_content, base_url=str(project_root)).write_pdf(
        target=path,
        dpi=300,
    )


def qa(dict_stats: Dict[str, Any], path: str):
    """Make quality assurance report.

    First converts dictionary to html format. Then saves to path.
    Args:
        dict_info (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    dict_stats = format_dict(dict_stats)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(current_path, os.pardir, "assets", "html", "qa.html")
    )
    path_html = os.path.join("tmp", "qa.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**dict_stats)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write html report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    HTML(string=html_content, base_url=str(project_root)).write_pdf(
        target=path,
        dpi=300,
    )


def _cv_display(cv: Any) -> str:
    """Format an oscillation CV for the report; N/A when missing or not meaningful."""
    try:
        cv = float(cv)
    except (TypeError, ValueError):
        return "N/A"
    return "N/A" if np.isnan(cv) else f"{cv:.2f}"


def clinical_osc_imaging(dict_stats: dict[str, Any], path: str):
    """Make clinical report.

    First converts dictionary to html format. Then saves to path.
    Args:
        stats_dict (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    stats_dict = format_dict(dict_stats)
    stats_dict["osc_cv_display"] = _cv_display(
        dict_stats.get(constants.StatsIOFields.OSC_CV.value)
    )
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(
            current_path, os.pardir, "assets", "html", "clinical_osc_imaging.html"
        )
    )
    path_html = os.path.join("tmp", "clinical_osc_imaging.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**stats_dict)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write clinical report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    HTML(string=html_content, base_url=str(project_root)).write_pdf(
        target=path,
        dpi=300,
    )


def clinical_osc_imaging_correction(dict_stats: dict[str, Any], path: str):
    """Make clinical report.

    First converts dictionary to html format. Then saves to path.
    Args:
        stats_dict (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    stats_dict = format_dict(dict_stats)
    # one-line label for the header (kept out of the metrics table so the page fits)
    sigma = dict_stats.get(constants.StatsIOFields.VC_NS_SIGMA.value)
    stats_dict["vc_correction_label"] = (
        f"V<sub>c</sub> correction: neighborhood shift (&sigma; = {sigma:g} vox)"
    )
    stats_dict["osc_cv_corr_display"] = _cv_display(
        dict_stats.get(constants.StatsIOFields.OSC_CV_CORR.value)
    )
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(
            current_path, os.pardir, "assets", "html", "clinical_osc_imaging_corr.html"
        )
    )
    path_html = os.path.join("tmp", "clinical_osc_imaging_corr.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**stats_dict)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write clinical report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    HTML(string=html_content, base_url=str(project_root)).write_pdf(
        target=path,
        dpi=300,
    )


def combine_pdfs(pdf_list: list, path: str):
    """Combine PDFs into one.

    Args:
        pdf_list (list): list of file paths for PDFs to combine
        path (str): output path to save combined PDF to
    """

    # initialize PdfWriter object
    pdf_writer = PyPDF2.PdfWriter()

    # loop over each PDF and add it to combined PDF
    for pdf in pdf_list:
        pdf_reader = PyPDF2.PdfReader(pdf)
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            pdf_writer.add_page(page)

    # save combined PDF
    with open(path, "wb") as output_file:
        pdf_writer.write(output_file)
