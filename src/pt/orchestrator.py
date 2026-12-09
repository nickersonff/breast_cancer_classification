import logging
import random
from json import dump
from logging import info
from os import makedirs
from os.path import basename, join
from typing import Any, Dict
from sklearn.model_selection import StratifiedGroupKFold
from matplotlib.pyplot import boxplot, close, figure, savefig, title, xticks, ylabel
import numpy as np
from pt.learners.local_mammo_learner import MammoLearner
from pt.preprocessing.preprocess_json import (
    preprocess_db,
    preprocess_json,
    preprocess_multiview_db,
)
from pt.utils.constants import Constants
from pt.utils.parser import CBISDDSMParser, VinDrParser, CBISDDSMParser2Views, VinDrParser2Views
from collections import Counter
from torch.utils.data import DataLoader
import torchvision.transforms.v2 as T
import torch
from src.pt.utils.dataset_torch import BreastDataset, BreastDataset2Views

PROJECT_ROOT: str = Constants.get_absolute_project_path()
_run_sequence: int = 0
transform_train = None
transform_valid = None

def _run_single_train(
    dataset_root: str,
    datalist_prefix: str,
    config: dict[str, Any],
    batch: int = 64,
    cnn: str = "resnet",
) -> tuple[float | None, float | None, float | None, float | None]:
    info(f"Testing MammoLearner...model: {cnn} / batch: {batch}")
    learner = MammoLearner(
        conf=config,
        datalist=datalist_prefix,
        aggregation_epochs=int(config["hyperparameters"].get("aggregation_epochs", 60)),
        lr=float(config["hyperparameters"].get("lr", 0.001)),
        batch_size=batch,
        architecture=cnn
    )
    info("test initialize...")
    learner.initialize()
    info("test train...")
    learner.train()
    learner.save_model("final-model.safetensors")
    #metrics = learner.local_valid(
    #    valid_loader=learner.valid_loader, is_final=True, fold=fold
    #)
    learner.writer.close()
    #return metrics

def build_transforms():

    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    transform_train = T.Compose(
    [
        # Espera uma imagem já carregada em tensor no formato (C, H, W)
        T.ToDtype(torch.float32, scale=False),
        # RandRotated(range_x=pi/12, prob=0.5)
        T.RandomApply(
            [T.RandomRotation(degrees=(-15, 15))], p=0.5
        ),  # pi/12 rads = 15 graus
        # RandFlipd(spatial_axis=0, prob=0.5) -> Vertical Flip
        T.RandomVerticalFlip(p=0.5),
        # RandFlipd(spatial_axis=1, prob=0.5) -> Horizontal Flip
        T.RandomHorizontalFlip(p=0.5),
        # RandZoomd(min_zoom=0.9, max_zoom=1.1, prob=0.5)
        T.RandomApply(
            [
                T.RandomAffine(
                    degrees=0, scale=(0.9, 1.1)
                )  # Zoom mantendo o tamanho
            ],
            p=0.5,
        ),
        # RandGaussianSmoothd(sigma_x/y/z=(0.5, 1.15), prob=0.15)
        T.RandomApply(
            [
                T.GaussianBlur(
                    kernel_size=(5, 5), sigma=(0.5, 1.15)
                ) 
            ],
            p=0.15,
        ),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    )

    # 2. Transformações de Validação
    transform_valid = T.Compose(
        [
            T.ToDtype(torch.float32, scale=False),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

def init_datalist_parser(config: dict[str, Any]) -> list[dict[str, Any]]:
    databases = config.get("dataset_config", {}).get("databases", [])
    multiview = config["dataset_config"].get("usemultiview", False)
    #if multiview:
    parsers: dict[str, type] = {"vindr": VinDrParser2Views, "cbis-ddsm": CBISDDSMParser2Views}
    #else:
    #    parsers: dict[str, type] = {"vindr": VinDrParser, "cbis-ddsm": CBISDDSMParser}

    datalist: list[dict[str, Any]] = []
    for database in databases:
        name = database["name"]
        if name not in parsers:
            raise ValueError(
                f"Dataset '{name}' não suportado. Escolha entre: {list(parsers)}"
            )
        datalist.extend(parsers[name](metadata_file=database["metadata_file"]).parse())
    return datalist


def run_train(train_loader, val_loader, batch=64, cnn='resnet', config: Dict = None):
    info(f'Testing MammoLearner...model: {cnn} / batch: {batch}')
    learner = MammoLearner(
        train_loader=train_loader,
        val_loader=val_loader,
        aggregation_epochs=config['hyperparameters'].get('aggregation_epochs', 60),
        lr=config['hyperparameters'].get('lr', 0.001),
        batch_size=batch,
        architecture=cnn,
        conf=config
    )
    info("test initialize...")
    learner.initialize()

    info("test train...")
    multiview = config["dataset_config"].get("usemultiview", False)
    if multiview:
        learner.train_multiview()
    else:
        learner.train()

    learner.save_model('final-model.pt')


def run_kfold(datalist, batch=64, cnn='resnet', config: Dict = None):
    #Faz o split com o stratified group k fold 
    indices = np.arange(len(datalist)).reshape(-1, 1)
    labels = np.array([item['label'] for item in datalist])
    label_counts = Counter(labels)
    logging.info(f"DATASET - Contagem de Rótulos: {dict(label_counts)}")

    # Extrai o ID do paciente de cada dicionário para formar os grupos
    groups = np.array([item['patient_id'] for item in datalist])

    # 3. Configura o GroupKFold (garante que o mesmo patient_id não se repita entre treino e validação)
    n_splits = config['hyperparameters'].get('n_folds', 5)
    gkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    build_transforms()  # Inicializa as transformações de treino e validação

    # 4. Loop de Validação Cruzada
    # Note que passamos 'groups' no método .split()
    for fold, (train_idx, val_idx) in enumerate(gkf.split(indices, labels, groups)):
        logging.info(f"\n--- Início do Fold {fold + 1}/{n_splits} ---")
        logging.info(f"Treino: {len(train_idx)} amostras, Validação: {len(val_idx)} amostras")
        fold_train_data = [datalist[i] for i in train_idx]
        fold_val_data = [datalist[i] for i in val_idx]
        train_labels = [item['label'] for item in fold_train_data]
        val_labels = [item['label'] for item in fold_val_data]

        multiview = config["dataset_config"].get("usemultiview", False)

        train_dataset = BreastDataset2Views(fold_train_data, train_labels, 
                                            transform=transform_train) if multiview else BreastDataset(fold_train_data,
                                           train_labels, 
                                           transform=transform_train)
        
        valid_dataset = BreastDataset2Views(fold_val_data, val_labels, 
                                            transform=transform_valid) if multiview else BreastDataset(fold_val_data,
                                           val_labels, 
                                           transform=transform_valid)

        num_workers = config['dataloaders'].get('num_workers', 4)

        train_loader = DataLoader(train_dataset, 
                                batch_size=batch, 
                                shuffle=True, 
                                num_workers=num_workers)
        valid_loader = DataLoader(valid_dataset, 
                                batch_size=batch, 
                                shuffle=False, 
                                num_workers=num_workers)

        run_train(train_loader, valid_loader, cnn=cnn, batch=batch, config=config)

def preprocessing(
    config: dict[str, Any],
    debug_datalist: str = "/home/nfferreira/data/dataset_site-1.json",
) -> list[dict[str, Any]]:
    out_path = join(PROJECT_ROOT, config["io_dirs"].get("preprocess_prefix", ""))
    cnn = str(config["hyperparameters"].get("architecture", "resnet"))
    pipeline_specs = [
        ("raw_224", "", "", 224, 64),
        ("min-max_1024", "min-max", "", 1024, 16),
        ("z-score_1024", "z-score", "", 1024, 16),
        ("min-max_clahe_1024", "min-max", "CLAHE", 1024, 16),
        ("min-max_gaussian_1024", "min-max", "GAUSSIAN", 1024, 16),
        ("min-max_bilateral_1024", "min-max", "BILATERAL", 1024, 16),
        ("min-max_wiener_1024", "min-max", "WIENER", 1024, 16),
        ("min-max_median_1024", "min-max", "MEDIAN", 1024, 16),
        ("min-max_clahe-bilateral_1024", "min-max", "CLAHE+BILATERAL", 1024, 16),
        ("min-max_clahe-gaussian_1024", "min-max", "CLAHE+GAUSSIAN", 1024, 16),
        ("min-max_clahe-wiener_1024", "min-max", "CLAHE+WIENER", 1024, 16),
        ("min-max_clahe-median_1024", "min-max", "CLAHE+MEDIAN", 1024, 16),
        ("raw_384", "", "", 384, 32),
        ("raw_512", "", "", 512, 32),
        ("raw_1024", "", "", 1024, 16),
        ("raw_2048", "", "", 2048, 4),
    ]
    results: list[dict[str, Any]] = []
    for pipeline, norm, filter_name, size, batch in pipeline_specs:
        preprocess_json(
            out_path=out_path,
            norm=norm,
            filter=filter_name,
            size=size,
            datalist=debug_datalist,
            config=config,
        )
        metrics = run_train(
            out_path,
            debug_datalist,
            config,
            batch=batch,
            cnn=cnn,
        )
        results.append(
            {
                "pipeline": pipeline,
                "accuracy": metrics[0],
                "kappa": metrics[1],
                "roc_auc": metrics[2],
                "f1": metrics[3],
            }
        )
    return results


def save_fold_metrics(
    fold_metrics: list[dict[str, float | int | None]],
    config: dict[str, Any],
) -> None:
    results_dir = config["io_dirs"].get("results_dir")
    if not results_dir or not fold_metrics:
        return

    makedirs(results_dir, exist_ok=True)
    with open(join(results_dir, "fold_metrics.json"), "w") as metrics_file:
        dump(fold_metrics, metrics_file, indent=2)

    metric_labels = {
        "accuracy": "Accuracy",
        "kappa": "Kappa",
        "roc_auc": "ROC AUC",
        "f1": "F1-score",
    }
    for metric_name, metric_label in metric_labels.items():
        values = [
            float(metrics[metric_name])
            for metrics in fold_metrics
            if metrics[metric_name] is not None
        ]
        if not values:
            continue
        figure(figsize=(6, 5))
        boxplot(values, showmeans=True)
        xticks([1], [metric_label])
        ylabel("Score")
        title(f"{metric_label} across folds")
        savefig(
            join(results_dir, f"folds_{metric_name}_boxplot.png"),
            bbox_inches="tight",
        )
        close()


def pipelines(
    config: dict[str, Any],
    debug_datalist: str = "/home/nfferreira/data/dataset_site-1.json",
    cnn: str = "resnet",
) -> None:
    if str(config["hyperparameters"].get("architecture", "")).lower() in {
        "mv_swin_t",
        "mvswin",
    } and config["io_dirs"].get("dicom_root_VINDR"):
        architecture_pipeline(config)
        return

    norms = ["min-max", "z-score"]
    filters = [
        "CLAHE",
        "BILATERAL",
        "WIENER",
        "GAUSSIAN",
        "MEDIAN",
        "CLAHE+BILATERAL",
        "CLAHE+WIENER",
        "CLAHE+GAUSSIAN",
        "CLAHE+MEDIAN",
    ]
    sizes = [224, 384, 512, 1024, 2048]
    requested = int(config["hyperparameters"].get("num_pipelines", 25))
    if requested > len(norms) * len(filters) * len(sizes):
        raise ValueError("num_pipelines exceeds the number of unique combinations")

    random.seed(42)
    combinations: list[tuple[int, int, int]] = []
    while len(combinations) < requested:
        combination = (
            random.randrange(len(norms)),
            random.randrange(len(filters)),
            random.randrange(len(sizes)),
        )
        if combination not in combinations:
            combinations.append(combination)

    out_path = join(PROJECT_ROOT, config["io_dirs"].get("preprocess_prefix", ""))
    for norm_index, filter_index, size_index in combinations:
        preprocess_json(
            out_path=out_path,
            norm=norms[norm_index],
            filter=filters[filter_index],
            size=sizes[size_index],
            datalist=debug_datalist,
            config=config,
        )
        run_train(
            out_path,
            debug_datalist,
            config,
            batch=int(config["hyperparameters"].get("batch_size", 32)),
            cnn=cnn,
        )


def architecture_pipeline(config: Dict= None):
    cnn = config['hyperparameters'].get('architecture')
    debug_dataset_root = join(PROJECT_ROOT, config['io_dirs'].get('preprocess_prefix'))

    #PEGA A LISTA DE DATASETS PARA TESTAR
    debug_datalist = init_datalist_parser(config=config)
    """
    Z-SCORE NORMALIZATION PIPELINE - CLAHE - 1024 X 1024
    """
    info(f'**** Pipeline: Z-SCORE NORMALIZATION PIPELINE - CLAHE - 1024 X 1024 ****')
    if config['hyperparameters'].get('preprocess', False):
        preprocess_db(out_path=debug_dataset_root, 
                      size=1024, 
                      #norm="z-score", 
                      filter="CLAHE", 
                      datalist=debug_datalist, 
                      config=config)
        
    run_kfold(debug_datalist, 
              batch=config['hyperparameters'].get('batch_size', 16), 
              cnn=cnn, 
              config=config)
