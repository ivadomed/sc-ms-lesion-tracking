"""
Track spinal cord MS lesions between a baseline and a follow-up scan of the same subject.

Two methods are available (see the paper and the README for details):
    - iou (strategy 5, default): lesion overlap after registering the follow-up scan to the baseline scan
    - xgb (strategy 2): XGBoost model using lesion features in the spinal cord coordinate system.
      The trained model is downloaded from the GitHub release on first use.

Spinal cord segmentations, lesion segmentations and vertebral levels are computed with SCT
unless the segmentations are provided by the user.

Usage:
    python track_lesions.py -i1 baseline.nii.gz -i2 followup.nii.gz -o output_folder [-m iou|xgb]

Inputs:
    -i1 : path to the baseline image
    -i2 : path to the follow-up image
    -o : path to the output folder
    -m : tracking method, 'iou' or 'xgb' (default: iou)
    -lesion1, -lesion2 : (optional) lesion segmentations of the baseline and follow-up images
    -sc1, -sc2 : (optional) spinal cord segmentations of the baseline and follow-up images
    --gpu : use the GPU for SCT deep learning models
    --tta : use test-time augmentation for the SCT lesion segmentation

Outputs (in the output folder):
    - lesion_mapping.json : baseline lesion ID -> list of matched follow-up lesion IDs
      (IDs refer to the labeled lesion masks in the intermediate folder)
    - baseline_lesion-tracked.nii.gz, followup_lesion-tracked.nii.gz : lesion masks where matched lesions share the same ID
    - lesion_summary.csv : status (persistent, new, disappeared) and volume of each tracked lesion
    - qc/ : SCT QC report (open qc/index.html)
    - intermediate/ : intermediate files (segmentations, vertebral levels, registration ...)

Author: Pierre-Louis Benveniste
"""
import os
import sys
import json
import argparse
import subprocess
import zipfile
import pickle
import urllib.request
from datetime import date
import numpy as np
import pandas as pd
import nibabel as nib
from loguru import logger

root_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, root_path)
from utils import segment_sc, segment_lesions, get_centerline, get_levels, keep_common_levels_only, label_lesion_seg
from tracking.track_lesion_reg_iou import map_lesions_registered_with_IoU
from tracking.track_lesion_unreg import label_centerline, analyze_lesions, compute_lesion_location
from tracking.track_lesion_xgb_train_on_all import distance_cylindrical

MODELS_URL = "https://github.com/ivadomed/sc-ms-lesion-tracking/releases/download/r20260610/trained_models.zip"
XGB_MODELS = {
    'pred_seg': 'output_xgb_train_on_all_pred_seg/lesion_mapping_XGB_model_train_on_all.pkl',
    'manual_seg': 'output_xgb_train_on_all_manual_seg/lesion_mapping_XGB_model_train_on_all.pkl',
}
CACHE_FOLDER = os.path.join(os.path.expanduser('~'), '.cache', 'sc-ms-lesion-tracking', 'r20260610')


def parse_args():
    parser = argparse.ArgumentParser(description='Track spinal cord MS lesions between a baseline and a follow-up scan.')
    parser.add_argument('-i1', '--input-image1', type=str, required=True, help='Path to the baseline image')
    parser.add_argument('-i2', '--input-image2', type=str, required=True, help='Path to the follow-up image')
    parser.add_argument('-o', '--output-folder', type=str, required=True, help='Path to the output folder')
    parser.add_argument('-m', '--method', type=str, default='iou', choices=['iou', 'xgb'], help='Tracking method: iou (strategy 5) or xgb (strategy 2). Default: iou')
    parser.add_argument('-lesion1', type=str, default=None, help='Lesion segmentation of the baseline image (computed with SCT if not provided)')
    parser.add_argument('-lesion2', type=str, default=None, help='Lesion segmentation of the follow-up image (computed with SCT if not provided)')
    parser.add_argument('-sc1', type=str, default=None, help='Spinal cord segmentation of the baseline image (computed with SCT if not provided)')
    parser.add_argument('-sc2', type=str, default=None, help='Spinal cord segmentation of the follow-up image (computed with SCT if not provided)')
    parser.add_argument('--gpu', action='store_true', help='Use the GPU for SCT deep learning models')
    parser.add_argument('--tta', action='store_true', help='Use test-time augmentation for the SCT lesion segmentation')
    args = parser.parse_args()
    if (args.lesion1 is None) != (args.lesion2 is None):
        parser.error('-lesion1 and -lesion2 must be provided together')
    if (args.sc1 is None) != (args.sc2 is None):
        parser.error('-sc1 and -sc2 must be provided together')
    return args


def run(cmd):
    """Run a shell command (given as a list) and raise an error if it fails."""
    logger.info(' '.join(cmd))
    subprocess.run(cmd, check=True)


def copy_as_nii_gz(input_file, output_file, binarize=False):
    """Copy a NIfTI file (.nii or .nii.gz) to a .nii.gz file, optionally binarizing it."""
    img = nib.load(input_file)
    if binarize:
        img = nib.Nifti1Image((img.get_fdata() > 0.5).astype(np.uint8), img.affine, img.header)
        img.set_data_dtype(np.uint8)
    nib.save(img, output_file)


def get_xgb_model(model_name):
    """Download (if needed) and load the trained XGBoost model from the GitHub release."""
    model_path = os.path.join(CACHE_FOLDER, XGB_MODELS[model_name])
    if not os.path.exists(model_path):
        os.makedirs(CACHE_FOLDER, exist_ok=True)
        zip_path = os.path.join(CACHE_FOLDER, 'trained_models.zip')
        logger.info(f"Downloading the trained models from {MODELS_URL}")
        urllib.request.urlretrieve(MODELS_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            for member in XGB_MODELS.values():
                z.extract(member, CACHE_FOLDER)
        os.remove(zip_path)
    logger.info(f"Loading XGBoost model {model_path}")
    with open(model_path, 'rb') as f:
        return pickle.load(f)


def track_lesions_xgb(lesion_analysis_1, lesion_analysis_2, model):
    """
    Match lesions between timepoints with the XGBoost model.
    The lesion pairs are built in the same way as in tracking/track_lesion_xgb_train_on_all.py.

    Inputs:
        lesion_analysis_1, lesion_analysis_2 : lesion analysis (with location) of each timepoint
        model : trained XGBClassifier
    Outputs:
        lesion_mapping : dict, baseline lesion ID -> list of matched follow-up lesion IDs
    """
    lesion_mapping = {int(lesion_id): [] for lesion_id in lesion_analysis_1}
    if len(lesion_analysis_1) == 0 or len(lesion_analysis_2) == 0:
        return lesion_mapping

    def lesion_features(lesion_id, info):
        return {'lesion_id': int(lesion_id), 'z': info['centerline_z'], 'r': info['radius_mm'], 'theta': info['theta'],
                'volume': info['volume_mm3'], 'diameter_RL': info['diameter_RL_mm'], 'diameter_AP': info['diameter_AP_mm'],
                'diameter_SI': info['diameter_SI_mm']}

    lesion_pairs = []
    for id1, info1 in lesion_analysis_1.items():
        lesion1 = lesion_features(id1, info1)
        for id2, info2 in lesion_analysis_2.items():
            lesion2 = lesion_features(id2, info2)
            pair_features = {}
            for col in lesion1:
                pair_features[f'{col}1'] = lesion1[col]
                pair_features[f'{col}2'] = lesion2[col]
            pair_features['dz'] = lesion1['z'] - lesion2['z']
            pair_features['dr'] = lesion1['r'] - lesion2['r']
            pair_features['dtheta'] = lesion1['theta'] - lesion2['theta']
            pair_features['dvol'] = abs(lesion1['volume'] - lesion2['volume'])
            pair_features['dist'] = distance_cylindrical({'r': lesion1['r'], 'theta': lesion1['theta'], 'z': lesion1['z']},
                                                         {'r': lesion2['r'], 'theta': lesion2['theta'], 'z': lesion2['z']})
            lesion_pairs.append(pair_features)
    df_pairs = pd.DataFrame(lesion_pairs)

    predictions = model.predict(df_pairs[list(model.feature_names_in_)])
    for (_, pair), prediction in zip(df_pairs.iterrows(), predictions):
        if prediction == 1:
            lesion_mapping[int(pair['lesion_id1'])].append(int(pair['lesion_id2']))
    return lesion_mapping


def group_lesions(lesion_ids_1, lesion_ids_2, lesion_mapping):
    """
    Group matched lesions: lesions connected through the mapping (including merges and splits) form one group.

    Outputs:
        groups : list of (baseline lesion IDs, follow-up lesion IDs), one element per group
    """
    parent = {}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for lesion_id in lesion_ids_1:
        parent[('1', lesion_id)] = ('1', lesion_id)
    for lesion_id in lesion_ids_2:
        parent[('2', lesion_id)] = ('2', lesion_id)
    for id1, ids2 in lesion_mapping.items():
        for id2 in ids2:
            parent[find(('1', int(id1)))] = find(('2', int(id2)))

    groups = {}
    for node in parent:
        groups.setdefault(find(node), []).append(node)
    # Order the groups by their smallest baseline lesion ID, then by their smallest follow-up lesion ID (new lesions)
    groups = [(sorted(i for t, i in g if t == '1'), sorted(i for t, i in g if t == '2')) for g in groups.values()]
    groups.sort(key=lambda g: (len(g[0]) == 0, min(g[0] or g[1])))
    return groups


def save_tracked_mask(labeled_lesion_seg, groups, timepoint_index, output_file):
    """Save the lesion mask where each lesion takes the ID of its group."""
    img = nib.load(labeled_lesion_seg)
    data = img.get_fdata()
    tracked = np.zeros(data.shape, dtype=np.uint16)
    for group_id, group in enumerate(groups, start=1):
        for lesion_id in group[timepoint_index]:
            tracked[data == lesion_id] = group_id
    tracked_img = nib.Nifti1Image(tracked, img.affine, img.header)
    tracked_img.set_data_dtype(np.uint16)
    nib.save(tracked_img, output_file)


def build_summary(groups, lesion_analysis_1, lesion_analysis_2):
    """Build the per-lesion summary table."""
    rows = []
    for group_id, (ids1, ids2) in enumerate(groups, start=1):
        volume_1 = sum(lesion_analysis_1[str(i)]['volume_mm3'] for i in ids1)
        volume_2 = sum(lesion_analysis_2[str(i)]['volume_mm3'] for i in ids2)
        if ids1 and ids2:
            status = 'persistent'
        elif ids2:
            status = 'new'
        else:
            status = 'disappeared'
        rows.append({
            'tracked_lesion_id': group_id,
            'status': status,
            'baseline_lesion_ids': ' '.join(map(str, ids1)),
            'followup_lesion_ids': ' '.join(map(str, ids2)),
            'volume_baseline_mm3': round(float(volume_1), 2),
            'volume_followup_mm3': round(float(volume_2), 2),
            'volume_change_mm3': round(float(volume_2 - volume_1), 2),
        })
    return pd.DataFrame(rows, columns=['tracked_lesion_id', 'status', 'baseline_lesion_ids', 'followup_lesion_ids',
                                       'volume_baseline_mm3', 'volume_followup_mm3', 'volume_change_mm3'])


def track_lesions(input_image1, input_image2, output_folder, method='iou', lesion_seg1=None, lesion_seg2=None,
                  sc_seg1=None, sc_seg2=None, use_gpu=False, test_time_aug=False):
    """
    Track lesions between a baseline and a follow-up image. See the module docstring for details.

    Outputs:
        lesion_mapping : dict, baseline lesion ID -> list of matched follow-up lesion IDs
    """
    output_folder = os.path.abspath(output_folder)
    work_folder = os.path.join(output_folder, 'intermediate')
    qc_folder = os.path.join(output_folder, 'qc')
    os.makedirs(work_folder, exist_ok=True)
    os.makedirs(qc_folder, exist_ok=True)
    logger.add(os.path.join(output_folder, f'logger_{str(date.today())}.log'))
    logger.info(f"Tracking lesions with method '{method}' between {input_image1} and {input_image2}")

    # The images are copied with fixed names (baseline/followup) so that both timepoints can share the same file name
    # The file naming follows tracking/run_sct_methods.py
    files = {}
    for tp, image, lesion_seg, sc_seg in [('baseline', input_image1, lesion_seg1, sc_seg1), ('followup', input_image2, lesion_seg2, sc_seg2)]:
        f = {name: os.path.join(work_folder, f'{tp}{suffix}.nii.gz') for name, suffix in [
            ('image', ''), ('sc', '_sc-seg'), ('levels', '_levels'), ('levels_common', '_levels-common'),
            ('centerline', '_centerline'), ('labeled_centerline', '_labeled-centerline'),
            ('lesion', '_lesion-seg'), ('lesion_labeled', '_lesion-seg-labeled')]}
        copy_as_nii_gz(image, f['image'])

        # Spinal cord segmentation
        if sc_seg is not None:
            copy_as_nii_gz(sc_seg, f['sc'], binarize=True)
        else:
            segment_sc(f['image'], f['sc'], use_gpu=use_gpu)
        run(['sct_qc', '-i', f['image'], '-s', f['sc'], '-p', 'sct_deepseg_sc', '-qc', qc_folder, '-qc-subject', tp])

        # Lesion segmentation
        if lesion_seg is not None:
            copy_as_nii_gz(lesion_seg, f['lesion'], binarize=True)
            run(['sct_qc', '-i', f['image'], '-s', f['sc'], '-d', f['lesion'], '-p', 'sct_deepseg_lesion',
                 '-plane', 'sagittal', '-qc', qc_folder, '-qc-subject', tp])
        else:
            segment_lesions(f['image'], f['sc'], qc_folder, f['lesion'], test_time_aug=test_time_aug, use_gpu=use_gpu)
        label_lesion_seg(f['lesion'], f['lesion_labeled'])

        # Vertebral levels
        get_levels(f['image'], f['levels'], use_gpu=use_gpu)
        files[tp] = f
    f1, f2 = files['baseline'], files['followup']

    if method == 'iou':
        # Register the follow-up image to the baseline image (same parameters as tracking/run_sct_methods.py)
        registered_image = os.path.join(work_folder, 'followup_registered_to_baseline.nii.gz')
        warp = os.path.join(work_folder, 'followup_warp_to_baseline.nii.gz')
        inv_warp = os.path.join(work_folder, 'followup_inv_warp_to_baseline.nii.gz')
        lesion_reg = os.path.join(work_folder, 'followup_lesion-seg-reg.nii.gz')
        lesion_reg_labeled = os.path.join(work_folder, 'followup_lesion-seg-reg-labeled.nii.gz')
        keep_common_levels_only(f1['levels'], f2['levels'], f1['levels_common'], f2['levels_common'])
        run(['sct_register_multimodal', '-i', f2['image'], '-d', f1['image'],
             '-param', 'step=0,type=label,dof=Tx_Ty_Tz:step=1,type=im,algo=dl',
             '-ilabel', f2['levels_common'], '-dlabel', f1['levels_common'], '-dseg', f1['sc'],
             '-o', registered_image, '-owarp', warp, '-owarpinv', inv_warp, '-qc', qc_folder, '-qc-subject', 'registration'])
        run(['sct_apply_transfo', '-i', f2['lesion'], '-d', f1['image'], '-w', warp, '-o', lesion_reg, '-x', 'nn'])
        label_lesion_seg(lesion_reg, lesion_reg_labeled)
        lesion_mapping = map_lesions_registered_with_IoU(f1['image'], f2['image'], work_folder, work_folder)
        lesion_mapping = {int(k): [int(v) for v in vs] for k, vs in lesion_mapping.items()}
    else:
        # Compute the lesion features in the spinal cord coordinate system (same as tracking/generate_csv_for_ML.py)
        for f in (f1, f2):
            get_centerline(f['sc'], f['centerline'])
            label_centerline(f['centerline'], f['levels'], f['labeled_centerline'])
        lesion_analysis = []
        for f in (f1, f2):
            analysis = analyze_lesions(f['lesion_labeled'])
            analysis = compute_lesion_location(analysis, f['lesion_labeled'], f['sc'], f['labeled_centerline'], f['levels'])
            lesion_analysis.append(analysis)
        # The model trained on manual lesion segmentations is used when lesion segmentations are provided
        model_name = 'manual_seg' if lesion_seg1 is not None else 'pred_seg'
        model = get_xgb_model(model_name)
        lesion_mapping = track_lesions_xgb(lesion_analysis[0], lesion_analysis[1], model)
    logger.info(f"Lesion mapping: {lesion_mapping}")

    # Save the lesion mapping
    with open(os.path.join(output_folder, 'lesion_mapping.json'), 'w') as f:
        json.dump(lesion_mapping, f, indent=4)

    # Save the tracked lesion masks and the summary
    lesion_analysis_1 = analyze_lesions(f1['lesion_labeled'])
    lesion_analysis_2 = analyze_lesions(f2['lesion_labeled'])
    groups = group_lesions([int(i) for i in lesion_analysis_1], [int(i) for i in lesion_analysis_2], lesion_mapping)
    tracked_1 = os.path.join(output_folder, 'baseline_lesion-tracked.nii.gz')
    tracked_2 = os.path.join(output_folder, 'followup_lesion-tracked.nii.gz')
    save_tracked_mask(f1['lesion_labeled'], groups, 0, tracked_1)
    save_tracked_mask(f2['lesion_labeled'], groups, 1, tracked_2)
    summary = build_summary(groups, lesion_analysis_1, lesion_analysis_2)
    summary.to_csv(os.path.join(output_folder, 'lesion_summary.csv'), index=False)
    logger.info(f"Lesion summary:\n{summary.to_string(index=False)}")
    logger.info(f"Results saved in {output_folder}. QC report: {os.path.join(qc_folder, 'index.html')}")

    return lesion_mapping


if __name__ == '__main__':
    args = parse_args()
    track_lesions(args.input_image1, args.input_image2, args.output_folder, method=args.method,
                  lesion_seg1=args.lesion1, lesion_seg2=args.lesion2, sc_seg1=args.sc1, sc_seg2=args.sc2,
                  use_gpu=args.gpu, test_time_aug=args.tta)
