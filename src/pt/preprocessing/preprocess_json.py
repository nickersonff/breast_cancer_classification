from pathlib import Path
from typing import Any
from os.path import exists, isdir, isfile, join
import glob
import os
import json
from src.pt.preprocessing.preprocess_dicom import dicom_preprocess
from typing import Dict
import logging

def load_datalist(filename, data_list_key="train", base_dir=""):
    with open(filename, "r") as f:
        data = json.load(f)

    data_list = data[data_list_key]
    for d in data_list:
        d["image"] = os.path.join(base_dir, d["image"])

    return data_list

def path_exists(caminho_da_pasta=""):

    if os.path.exists(caminho_da_pasta) and os.path.isdir(caminho_da_pasta):
        if os.listdir(caminho_da_pasta):
            return True
        else:
            return False
    else:
        return False

def clean_path(diretorio):
    path = diretorio
    if os.path.exists(path) and os.path.isdir(path):
        dir = os.listdir(path)
        for file in dir:
            os.remove(os.path.join(path, file))

def preprocess_json(out_path, norm="", filter="", size=224, datalist='', config: Dict = None):

    #clean_path(out_path) # if want delete all files inside the path
    
    with open(datalist) as file:
        c = json.load(file)

    ehLiga = False

    if datalist.__contains__('LIGA'):
        image_file_path = []
        image_file_path.extend([{"image": l['image'], "dicom": l['dicom']} for l in c['train']])
        image_file_path.extend([{"image": l['image'], "dicom": l['dicom']} for l in c['test']])
        ehLiga = True
    else: 
        image_file_path = []
        image_file_path.extend([l['image'] for l in c['train']])
        image_file_path.extend([l['image'] for l in c['test']])
    
    logging.info(f'Images found: {len(image_file_path)}')

    list_img = []
    for i in image_file_path:
        if ehLiga:
            dicom_root = config['io_dirs'].get('dicom_root_LIGA') 
            dir_name = i['image'].replace('.npy', '')
            img_file = [i['dicom']]
            save_prefix = os.path.join(out_path, dir_name)
        elif i.startswith('Calc') or i.startswith('Mass'):
            dicom_root =  config['io_dirs'].get('dicom_root_DDSM')
            dir_name = i.replace('.npy', '')
            img_file = glob.glob(os.path.join(dicom_root, dir_name, "**", "*.dcm"), recursive=True)
            save_prefix = os.path.join(out_path, dir_name)
        else:
            dicom_root =  config['io_dirs'].get('dicom_root_VINDR')
            id = i.split("_")[0]
            img = i.split("_")[1].replace('.npy', '')
            img_file = glob.glob(os.path.join(dicom_root, id, img + "*.dicom"), recursive=True)
            save_prefix = os.path.join(out_path, id + "_" + img)

        _success, _dc_tags = dicom_preprocess(img_file[0], save_prefix, norm=norm, filter=filter, size=size)
    
        if os.path.isfile(save_prefix + ".npy"):
            _success = True
            list_img.append(save_prefix)
        else:
            _success = False
    
    logging.info(f'Images transformed: {len(list_img)}')


def preprocess_db(out_path, norm="", filter="", size=224, datalist=None, config: Dict = None):

    #clean_path(out_path) # if want delete all files inside the path
    
    list_img = []
    for i in datalist:
        if i['dataset'] == 'liga':
            dir_name = i['npy'].replace('.npy', '')
            img_file = i['dicom']
            save_prefix = os.path.join(out_path, dir_name)
        elif i['dataset'] == 'cbis-ddsm':
            dir_name = i['npy'].replace('.npy', '')
            img_file = i['dicom']
            save_prefix = os.path.join(out_path, dir_name)
        elif i['dataset'] == 'vindr':
            dir_name = i['npy'].replace('.npy', '')
            img_file = i['dicom']
            save_prefix = os.path.join(out_path, dir_name)

        _success, _dc_tags = dicom_preprocess(img_file, save_prefix, norm=norm, filter=filter, size=size)
    
        if os.path.isfile(save_prefix + ".npy"):
            _success = True
            list_img.append(save_prefix)
        else:
            _success = False
    
    logging.info(f'Images transformed: {len(list_img)}')


def preprocess_multiview_db(
    out_path: str,
    datalist: list[dict[str, Any]],
    norm: str = "",
    filter: str = "",
    size: int = 224,
) -> list[dict[str, Any]]:
    """Preprocess complete CC/MLO pairs and return paired manifest records."""
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    missing = 0
    for item in datalist:
        view = str(item.get("view", "")).upper()
        if view not in {"CC", "MLO"}:
            continue
        if not isfile(str(item.get("dicom", ""))):
            missing += 1
            continue
        key = (str(item["patient_id"]), str(item.get("laterality", "")))
        grouped.setdefault(key, {})[view] = item

    paired: list[dict[str, Any]] = []
    failed_pairs = 0
    for (patient_id, laterality), views in grouped.items():
        if "CC" not in views or "MLO" not in views:
            continue
        output: dict[str, Any] = {
            "patient_id": patient_id,
            "laterality": laterality,
            "label": int(views["CC"]["label"]),
        }
        generated: list[str] = []
        try:
            for view in ("CC", "MLO"):
                item = views[view]
                stem = Path(str(item["npy"])).stem
                save_prefix = join(out_path, stem)
                dicom_preprocess(
                    str(item["dicom"]),
                    save_prefix,
                    norm=norm,
                    filter=filter,
                    size=size,
                )
                generated.append(save_prefix + ".npy")
                output[f"image_{view.lower()}"] = f"{stem}.npy"
        except (OSError, ValueError) as error:
            failed_pairs += 1
            print(
                f"[WARNING] Skipping invalid multi-view pair "
                f"{patient_id}/{laterality}: {error}"
            )
            for generated_file in generated:
                if isfile(generated_file):
                    os.remove(generated_file)
            continue
        paired.append(output)

    if missing:
        print(f"Skipped {missing} VinDr record(s) with missing DICOM files")
    if failed_pairs:
        print(f"Skipped {failed_pairs} multi-view pair(s) with invalid DICOM data")
    print(f"Multi-view pairs transformed: {len(paired)}")
    return paired