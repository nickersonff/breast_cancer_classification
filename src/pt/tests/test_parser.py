from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from src.pt.utils.constants import Constants
from src.pt.orchestrator import init_datalist_parser
import numpy as np
from logging import INFO, FileHandler, Logger, StreamHandler, basicConfig, getLogger
from sys import exit, stdout
import logging
import pandas as pd

def tester():    
    config = Constants.get_config()
    datalist = init_datalist_parser(config=config)

    #Faz o split com o stratified group k fold 
    indices = np.arange(len(datalist))
    labels = np.array([item['label'] for item in datalist])
    # Extrai o ID do paciente de cada dicionário para formar os grupos
    groups = np.array([item['patient_id'] for item in datalist])

    # 3. Configura o GroupKFold (garante que o mesmo patient_id não se repita entre treino e validação)
    n_splits = 5
    gkf = StratifiedGroupKFold(n_splits=n_splits)

    # 4. Loop de Validação Cruzada
    # Note que passamos 'groups' no método .split()
    for fold, (train_idx, val_idx) in enumerate(gkf.split(indices, labels, groups)):
        print(f"\n--- Início do Fold {fold + 1}/{n_splits} ---")
        # Cria as sub-listas de dicionários para este fold
        fold_train_data = [datalist[i] for i in train_idx]
        fold_val_data = [datalist[i] for i in val_idx]

        logging.info(f"Fold {fold + 1}: {len(fold_train_data)} amostras de treino, {len(fold_val_data)} amostras de validação.")

        df = pd.DataFrame(fold_train_data)

        logging.info(df)  # Exibe o primeiro item da lista de validação para inspeção

        train_npy_paths = [item['npy'] for item in fold_train_data]
        train_patient_ids = np.unique([item['patient_id'] for item in fold_train_data])
        train_labels = [item['label'] for item in fold_train_data]
        val_npy_paths = [item['npy'] for item in fold_val_data]
        val_patient_ids = np.unique([item['patient_id'] for item in fold_val_data])
        val_labels = [item['label'] for item in fold_val_data]

        # Encontra os IDs que estão presentes em ambos os arrays
        common_patients = np.intersect1d(train_patient_ids, val_patient_ids)
        # Verifica se existe pelo menos um elemento em comum
        if len(common_patients) > 0:
            print(f"⚠️ Atenção! Existem {len(common_patients)} pacientes em comum entre treino e validação:")
            print(common_patients)
        else:
            print("✅ Tudo certo! Não há vazamento de pacientes (nenhum ID se repete entre treino e validação).")


if __name__ == "__main__":
    basicConfig(
        level=INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[StreamHandler(stdout)],
    )
    logger: Logger = getLogger(__name__)
    tester()